"""
appearance_dedup.py
───────────────────
Appearance-based deduplication for unique customer counting.
Uses face embeddings to prevent counting the same person twice
even when their YOLO track ID changes.
"""

import numpy as np
from deepface import DeepFace

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

FACE_MODEL    = "Facenet"
FACE_DETECTOR = "opencv"
FACE_CONF_MIN = 0.85
FACE_MIN_PX   = 40

CUSTOMER_DEDUP_THRESHOLD  = 0.35   # cosine distance — same person if below
STAFF_MATCH_THRESHOLD     = 0.40   # cosine distance for staff gallery match
STAFF_CONFIRM_MATCHES     = 2      # positive matches before confirming staff
EMBEDDING_GALLERY_SIZE    = 4      # embeddings kept per counted customer
DEDUP_EMBEDDING_INTERVAL  = 20     # frames between embedding extractions


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-10
    return float(1.0 - (np.dot(a, b) / denom))


def extract_best_face(person_crop: np.ndarray) -> np.ndarray | None:
    """Extract the most confident, largest face from a person crop."""
    try:
        faces = DeepFace.extract_faces(
            img_path=person_crop,
            detector_backend=FACE_DETECTOR,
            enforce_detection=False,
        )
        best_face, best_area = None, 0
        for f in faces:
            conf = f.get("confidence", 0) or 0
            face = f.get("face", None)
            if face is None or conf < FACE_CONF_MIN:
                continue
            h, w = face.shape[:2]
            if min(h, w) < FACE_MIN_PX:
                continue
            area = h * w
            if area > best_area:
                best_area = area
                best_face = face
        return best_face
    except Exception:
        return None


def get_face_embedding(face: np.ndarray) -> np.ndarray | None:
    """Extract Facenet embedding from a face crop."""
    try:
        reps = DeepFace.represent(
            img_path=face,
            model_name=FACE_MODEL,
            enforce_detection=False,
            detector_backend=FACE_DETECTOR,
        )
        if reps and "embedding" in reps[0]:
            return np.asarray(reps[0]["embedding"], dtype=np.float32)
        return None
    except Exception:
        return None


class StaffGallery:
    """
    Manages pre-loaded staff face embeddings from owner-provided photos.
    """

    def __init__(self):
        self.embeddings: list[np.ndarray] = []
        self.loaded = False

    def load_from_directory(self, directory: str):
        """Load staff face embeddings from a directory of images."""
        import os
        import cv2

        self.embeddings = []
        if not os.path.isdir(directory):
            return

        for name in sorted(os.listdir(directory)):
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            path = os.path.join(directory, name)
            try:
                img = cv2.imread(path)
                if img is None:
                    continue
                # Try face extraction first
                emb = None
                face = extract_best_face(img)
                if face is not None:
                    emb = get_face_embedding(face)
                # Fallback: try whole image as face (tight crops)
                if emb is None:
                    emb = get_face_embedding(img)
                if emb is not None:
                    self.embeddings.append(emb)
            except Exception:
                continue

        self.loaded = True

    def is_staff(self, face: np.ndarray) -> bool:
        """Check if a face matches any staff in the gallery."""
        if not self.embeddings:
            return False
        emb = get_face_embedding(face)
        if emb is None:
            return False
        dists = [cosine_distance(emb, g) for g in self.embeddings]
        return min(dists) <= STAFF_MATCH_THRESHOLD if dists else False

    def count(self) -> int:
        return len(self.embeddings)


class AppearanceDedup:
    """
    Maintains face embeddings for counted customers.
    Prevents double-counting when track IDs change.
    """

    def __init__(self):
        # customer_label -> list of embeddings
        self.customer_embeddings: dict[str, list[np.ndarray]] = {}
        # track_id -> list of embeddings collected so far
        self.track_embeddings: dict[str, list[np.ndarray]] = {}
        # track_id -> frame index of last extraction
        self.last_extract_frame: dict[str, int] = {}
        # track_id -> customer label (if assigned)
        self.track_to_customer: dict[str, str] = {}
        self._next_label = 1

    def try_extract_embedding(self, track_id: str, crop: np.ndarray,
                               frame_idx: int) -> bool:
        """
        Periodically extract a face embedding for a track.
        Returns True if an embedding was successfully extracted.
        """
        last = self.last_extract_frame.get(track_id, -999)
        if frame_idx - last < DEDUP_EMBEDDING_INTERVAL:
            return False
        self.last_extract_frame[track_id] = frame_idx

        face = extract_best_face(crop)
        if face is None:
            return False
        emb = get_face_embedding(face)
        if emb is None:
            return False

        if track_id not in self.track_embeddings:
            self.track_embeddings[track_id] = []
        embs = self.track_embeddings[track_id]
        if len(embs) < EMBEDDING_GALLERY_SIZE:
            embs.append(emb)
        else:
            embs[frame_idx % EMBEDDING_GALLERY_SIZE] = emb
        return True

    def get_track_embedding(self, track_id: str) -> np.ndarray | None:
        """Return average embedding for a track."""
        embs = self.track_embeddings.get(track_id, [])
        if not embs:
            return None
        return np.mean(embs, axis=0).astype(np.float32)

    def find_matching_customer(self, track_id: str) -> str | None:
        """
        Check if this track matches any already-counted customer.
        Returns customer label if matched, else None.
        """
        query_emb = self.get_track_embedding(track_id)
        if query_emb is None:
            return None

        best_label, best_dist = None, float("inf")
        for label, embs in self.customer_embeddings.items():
            for ref_emb in embs:
                d = cosine_distance(query_emb, ref_emb)
                if d < best_dist:
                    best_dist = d
                    best_label = label
        if best_dist <= CUSTOMER_DEDUP_THRESHOLD:
            return best_label
        return None

    def register_customer(self, track_id: str) -> tuple[str, bool]:
        """
        Register a track as a counted customer.
        Returns (label, is_new) — is_new=False means it merged with existing.
        """
        match = self.find_matching_customer(track_id)
        if match is not None:
            # Merge into existing customer
            self.track_to_customer[track_id] = match
            embs = self.track_embeddings.get(track_id, [])
            existing = self.customer_embeddings.get(match, [])
            for e in embs:
                if len(existing) < EMBEDDING_GALLERY_SIZE:
                    existing.append(e)
            self.customer_embeddings[match] = existing
            return match, False

        # New customer
        label = f"C{self._next_label}"
        self._next_label += 1
        self.track_to_customer[track_id] = label
        self.customer_embeddings[label] = list(
            self.track_embeddings.get(track_id, [])[:EMBEDDING_GALLERY_SIZE]
        )
        return label, True

    def get_customer_label(self, track_id: str) -> str | None:
        return self.track_to_customer.get(track_id)

    def cleanup_track(self, track_id: str):
        """Free memory for a track (keep the customer label mapping)."""
        self.track_embeddings.pop(track_id, None)
        self.last_extract_frame.pop(track_id, None)
