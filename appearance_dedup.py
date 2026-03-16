"""
appearance_dedup.py (v2)
────────────────────────
Appearance-based deduplication for unique customer counting.

KEY CHANGE from v1:
  v1 used face embeddings for BOTH tracking dedup AND staff matching.
     With overhead cameras, face extraction fails ~80% of the time,
     so most customers had NO embedding → dedup was blind.

  v2 uses full-body embeddings (from ReIDTracker) for customer dedup.
     Face embeddings are kept ONLY for staff gallery matching,
     where you have frontal photos to compare against.

This means:
  - Customer dedup works from any angle (overhead, side, back)
  - Staff matching still uses face (comparing against owner's photos)
  - Two separate embedding spaces, each used where it works best
"""

import numpy as np
from deepface import DeepFace

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

# Face settings (staff matching only)
FACE_MODEL    = "Facenet"
FACE_DETECTOR = "opencv"
FACE_CONF_MIN = 0.85
FACE_MIN_PX   = 40
STAFF_MATCH_THRESHOLD     = 0.40
STAFF_CONFIRM_MATCHES     = 2

# Body embedding settings (customer dedup)
CUSTOMER_DEDUP_THRESHOLD  = 0.30   # cosine distance — same person if below
EMBEDDING_GALLERY_SIZE    = 6      # body embeddings kept per customer
DEDUP_EMBEDDING_INTERVAL  = 20     # (kept for compatibility, actual extraction
                                   #  is driven by ReIDTracker interval)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-10
    return float(1.0 - (np.dot(a, b) / denom))


# ─────────────────────────────────────────────
# FACE UTILS (staff matching only)
# ─────────────────────────────────────────────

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
    Unchanged from v1 — face matching is appropriate here because
    staff photos are frontal/posed shots.
    """

    def __init__(self):
        self.embeddings: list[np.ndarray] = []
        self.loaded = False

    def load_from_directory(self, directory: str):
        import os, cv2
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
                emb = None
                face = extract_best_face(img)
                if face is not None:
                    emb = get_face_embedding(face)
                if emb is None:
                    emb = get_face_embedding(img)
                if emb is not None:
                    self.embeddings.append(emb)
            except Exception:
                continue
        self.loaded = True

    def is_staff(self, face: np.ndarray) -> bool:
        if not self.embeddings:
            return False
        emb = get_face_embedding(face)
        if emb is None:
            return False
        dists = [cosine_distance(emb, g) for g in self.embeddings]
        return min(dists) <= STAFF_MATCH_THRESHOLD if dists else False

    def count(self) -> int:
        return len(self.embeddings)


# ─────────────────────────────────────────────
# APPEARANCE DEDUP (now body-embedding based)
# ─────────────────────────────────────────────

class AppearanceDedup:
    """
    Prevents double-counting using full-body appearance embeddings.

    v2 changes:
      - Uses body embeddings from ReIDTracker (not face)
      - Body embeddings work from overhead angles
      - ~95%+ extraction success rate vs ~20% for face in overhead view
    """

    def __init__(self):
        # customer_label -> list of body embeddings
        self.customer_embeddings: dict[str, list[np.ndarray]] = {}
        # track_id -> list of body embeddings collected
        self.track_embeddings: dict[str, list[np.ndarray]] = {}
        # track_id -> customer label (if assigned)
        self.track_to_customer: dict[str, str] = {}
        self._next_label = 1

    def update_track_embedding(self, track_id: str, embedding: np.ndarray):
        """
        Add a body embedding for a track.
        Called from app.py using embeddings from ReIDTracker.
        """
        if track_id not in self.track_embeddings:
            self.track_embeddings[track_id] = []
        embs = self.track_embeddings[track_id]
        if len(embs) < EMBEDDING_GALLERY_SIZE:
            embs.append(embedding)
        else:
            # Replace oldest
            embs.pop(0)
            embs.append(embedding)

    def sync_from_tracker(self, track_id: str, reid_tracker) -> bool:
        """
        Pull latest body embeddings from the ReIDTracker for a track.
        Returns True if embeddings were found.
        """
        try:
            int_id = int(track_id)
        except ValueError:
            return False

        embs = reid_tracker.get_body_embeddings_list(int_id)
        if not embs:
            return False

        self.track_embeddings[track_id] = list(embs[-EMBEDDING_GALLERY_SIZE:])
        return True

    def get_track_embedding(self, track_id: str) -> np.ndarray | None:
        """Return average body embedding for a track."""
        embs = self.track_embeddings.get(track_id, [])
        if not embs:
            return None
        avg = np.mean(embs, axis=0).astype(np.float32)
        norm = np.linalg.norm(avg)
        return avg / norm if norm > 0 else avg

    def find_matching_customer(self, track_id: str) -> str | None:
        """
        Check if this track's body appearance matches any counted customer.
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
        Returns (label, is_new).
        """
        match = self.find_matching_customer(track_id)
        if match is not None:
            self.track_to_customer[track_id] = match
            # Merge embeddings into existing customer gallery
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
        self.track_embeddings.pop(track_id, None)

    # ── Legacy compatibility ──
    # These are kept so app.py's staff face-matching code still works
    # without changes. The face extraction path in app.py calls these
    # for staff detection only.

    def try_extract_embedding(self, track_id: str, crop: np.ndarray,
                               frame_idx: int) -> bool:
        """
        Legacy method — in v2 this is a no-op for body embeddings
        (handled by sync_from_tracker instead).
        Kept for backward compatibility with app.py's call pattern.
        Returns False to signal "no face embedding extracted".
        """
        # Body embeddings are now synced from ReIDTracker separately.
        # This method previously extracted face embeddings for dedup,
        # but that's no longer needed. Return False so callers don't
        # think a face was found.
        return False