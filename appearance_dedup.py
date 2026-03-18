"""
appearance_dedup.py (v3)
────────────────────────
Staff recognition via body embeddings + customer dedup.

No behavioral classification. The logic is simple:
  - Staff = anyone whose body matches the staff body gallery
  - Customer = everyone else (after dedup check)

Staff are annotated at runtime (manual click or VLM) and their
body embeddings are saved. All future tracks are checked against
the staff gallery first, then the customer gallery for dedup.
"""

import numpy as np


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

CUSTOMER_DEDUP_THRESHOLD  = 0.30   # cosine distance — same customer if below
STAFF_BODY_THRESHOLD      = 0.18   # cosine distance — very tight to prevent false staff matches
EMBEDDING_GALLERY_SIZE    = 8      # body embeddings kept per person
MIN_EMBEDDINGS_TO_MATCH   = 2      # need at least this many before matching
DEDUP_TIME_WINDOW_SEC     = 1200   # 20 min — only dedup against recent customers


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-10
    return float(1.0 - (np.dot(a, b) / denom))


# ─────────────────────────────────────────────
# STAFF BODY GALLERY
# ─────────────────────────────────────────────

class StaffBodyGallery:
    """
    Stores body embeddings for known staff members.

    When you mark a track as staff (click, sidebar, or VLM), their body
    embeddings are saved here. All future tracks are checked against
    this gallery — if a match is found, they're auto-classified as staff.

    Works from any camera angle. No face photos needed.
    """

    def __init__(self):
        # staff_label -> list of body embeddings
        self.staff_embeddings: dict[str, list[np.ndarray]] = {}
        self._next_label = 1

    def add_staff(self, label: str = None,
                  embeddings: list[np.ndarray] = None) -> str:
        """Register a new staff member with their body embeddings."""
        if label is None:
            label = f"S{self._next_label}"
            self._next_label += 1
        if embeddings:
            self.staff_embeddings[label] = list(
                embeddings[:EMBEDDING_GALLERY_SIZE]
            )
        else:
            self.staff_embeddings[label] = []
        return label

    def add_embeddings(self, label: str, embeddings: list[np.ndarray]):
        """Add more embeddings to an existing staff member."""
        if label not in self.staff_embeddings:
            self.staff_embeddings[label] = []
        existing = self.staff_embeddings[label]
        for emb in embeddings:
            if len(existing) < EMBEDDING_GALLERY_SIZE:
                existing.append(emb)
            else:
                existing.pop(0)
                existing.append(emb)

    def check(self, embedding: np.ndarray) -> tuple[bool, str | None]:
        """
        Check if a body embedding matches any known staff member.
        Returns (is_match, staff_label).
        """
        if not self.staff_embeddings or embedding is None:
            return False, None

        best_label, best_dist = None, float("inf")
        for label, embs in self.staff_embeddings.items():
            for ref_emb in embs:
                d = cosine_distance(embedding, ref_emb)
                if d < best_dist:
                    best_dist = d
                    best_label = label

        if best_dist <= STAFF_BODY_THRESHOLD:
            return True, best_label
        return False, None

    def count(self) -> int:
        return len(self.staff_embeddings)


# ─────────────────────────────────────────────
# CUSTOMER DEDUP
# ─────────────────────────────────────────────

class AppearanceDedup:
    """
    Prevents double-counting customers using full-body embeddings.
    Time-windowed: only dedup against customers seen in the last 20 min.
    """

    def __init__(self, fps: float = 30.0):
        self.fps = fps
        self.customer_embeddings: dict[str, list[np.ndarray]] = {}
        self.customer_last_seen: dict[str, int] = {}  # label -> last frame seen
        self.track_embeddings: dict[str, list[np.ndarray]] = {}
        self.track_to_customer: dict[str, str] = {}
        self._next_label = 1

    def sync_from_tracker(self, track_id: str, reid_tracker) -> bool:
        """Pull latest body embeddings from ReIDTracker."""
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
        if len(embs) < MIN_EMBEDDINGS_TO_MATCH:
            return None
        avg = np.mean(embs, axis=0).astype(np.float32)
        norm = np.linalg.norm(avg)
        return avg / norm if norm > 0 else avg

    def find_matching_customer(self, track_id: str,
                                current_frame: int = 0) -> str | None:
        """
        Check if this track matches any recently-seen customer.
        Only compares against customers seen within DEDUP_TIME_WINDOW_SEC.
        """
        query_emb = self.get_track_embedding(track_id)
        if query_emb is None:
            return None

        window_frames = int(DEDUP_TIME_WINDOW_SEC * self.fps)
        best_label, best_dist = None, float("inf")

        for label, embs in self.customer_embeddings.items():
            # Time-window check: skip customers not seen recently
            if current_frame > 0:
                last_seen = self.customer_last_seen.get(label, 0)
                if current_frame - last_seen > window_frames:
                    continue

            for ref_emb in embs:
                d = cosine_distance(query_emb, ref_emb)
                if d < best_dist:
                    best_dist = d
                    best_label = label

        if best_dist <= CUSTOMER_DEDUP_THRESHOLD:
            return best_label
        return None

    def register_customer(self, track_id: str,
                           current_frame: int = 0) -> tuple[str, bool]:
        """Register a track as a counted customer. Returns (label, is_new)."""
        match = self.find_matching_customer(track_id, current_frame)
        if match is not None:
            self.track_to_customer[track_id] = match
            embs = self.track_embeddings.get(track_id, [])
            existing = self.customer_embeddings.get(match, [])
            for e in embs:
                if len(existing) < EMBEDDING_GALLERY_SIZE:
                    existing.append(e)
            self.customer_embeddings[match] = existing
            self.customer_last_seen[match] = current_frame
            return match, False

        label = f"C{self._next_label}"
        self._next_label += 1
        self.track_to_customer[track_id] = label
        self.customer_embeddings[label] = list(
            self.track_embeddings.get(track_id, [])[:EMBEDDING_GALLERY_SIZE]
        )
        self.customer_last_seen[label] = current_frame
        return label, True

    def update_last_seen(self, track_id: str, frame_idx: int):
        """Update last-seen time for a customer (call each frame they're visible)."""
        label = self.track_to_customer.get(track_id)
        if label:
            self.customer_last_seen[label] = frame_idx

    def get_customer_label(self, track_id: str) -> str | None:
        return self.track_to_customer.get(track_id)

    def cleanup_track(self, track_id: str):
        self.track_embeddings.pop(track_id, None)