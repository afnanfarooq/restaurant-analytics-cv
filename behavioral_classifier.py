"""
behavioral_classifier.py
─────────────────────────
Zero-config staff / customer classifier.
Camera-angle agnostic — NO bbox aspect ratio / posture detection.

Signals:
  A. Face match (override) — owner-provided staff photos
  B. Movement displacement — staff move a lot, customers don't
  C. Movement entropy — staff visit many areas, customers stay put
  D. Positional stability — customers settle quickly, staff never do
  E. Persistence — staff visible for entire video while moving
"""

import numpy as np
from dataclasses import dataclass, field


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

GRID_COLS = 10
GRID_ROWS = 8

# Scoring weights (out of 100)
WEIGHT_DISPLACEMENT  = 30
WEIGHT_ENTROPY       = 30
WEIGHT_STABILITY     = 20
WEIGHT_PERSISTENCE   = 20

# Classification thresholds
STAFF_THRESHOLD      = 45
CUSTOMER_THRESHOLD   = 20

# Timing
MIN_FRAMES_TO_CLASSIFY = 150   # ~5 sec at 30fps
LEARNING_PHASE_FRAMES  = 3600  # ~2 min at 30fps
CENSUS_PHASE_FRAMES    = 900   # ~30 sec

# Stability
STABILITY_WINDOW     = 90     # frames to check
STABILITY_RADIUS_PX  = 40     # max spread to count as "settled"

# Displacement defaults (auto-calibrated during learning)
HIGH_DISPLACEMENT_PER_FRAME   = 3.0
MEDIUM_DISPLACEMENT_PER_FRAME = 1.0

# Entropy defaults
HIGH_ENTROPY   = 0.10
MEDIUM_ENTROPY = 0.05

# Persistence
LONG_PRESENCE_RATIO = 0.40


@dataclass
class TrackProfile:
    track_id: str
    first_seen: int = 0
    last_seen: int = 0
    total_frames: int = 0
    centroid_history: list = field(default_factory=list)
    grid_cells_visited: set = field(default_factory=set)
    total_displacement: float = 0.0
    recent_displacements: list = field(default_factory=list)
    settled_frame: int = -1
    is_settled: bool = False
    staff_score: float = 0.0
    classification: str = "UNKNOWN"
    is_face_matched_staff: bool = False
    face_match_count: int = 0
    smoothed_box: np.ndarray = None
    is_counted: bool = False
    customer_label: str = ""

    def avg_displacement_per_frame(self) -> float:
        if self.total_frames <= 1:
            return 0.0
        return self.total_displacement / (self.total_frames - 1)

    def recent_avg_displacement(self, window: int = 90) -> float:
        recent = self.recent_displacements[-window:]
        return sum(recent) / len(recent) if recent else 0.0

    def entropy(self) -> float:
        return len(self.grid_cells_visited) / (GRID_COLS * GRID_ROWS)

    def persistence_ratio(self, current_frame: int) -> float:
        return self.total_frames / current_frame if current_frame > 0 else 0.0

    def avg_position(self) -> tuple:
        if not self.centroid_history:
            return (0, 0)
        xs = [p[0] for p in self.centroid_history]
        ys = [p[1] for p in self.centroid_history]
        return (sum(xs) / len(xs), sum(ys) / len(ys))


class BehavioralClassifier:

    def __init__(self, frame_w: int, frame_h: int, fps: float = 30.0):
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.fps = fps
        self.profiles: dict[str, TrackProfile] = {}
        self.cell_w = frame_w / GRID_COLS
        self.cell_h = frame_h / GRID_ROWS
        self._calibrated = False
        self._displacement_high = HIGH_DISPLACEMENT_PER_FRAME
        self._displacement_med = MEDIUM_DISPLACEMENT_PER_FRAME
        self._entropy_high = HIGH_ENTROPY
        self._entropy_med = MEDIUM_ENTROPY

    def get_or_create_profile(self, track_id: str, frame_idx: int) -> TrackProfile:
        if track_id not in self.profiles:
            self.profiles[track_id] = TrackProfile(
                track_id=track_id, first_seen=frame_idx)
        return self.profiles[track_id]

    def update(self, track_id: str, bbox: np.ndarray, frame_idx: int):
        profile = self.get_or_create_profile(track_id, frame_idx)
        profile.last_seen = frame_idx
        profile.total_frames += 1

        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # Displacement
        if profile.centroid_history:
            prev_cx, prev_cy = profile.centroid_history[-1][:2]
            dist = ((cx - prev_cx)**2 + (cy - prev_cy)**2) ** 0.5
            profile.total_displacement += dist
            profile.recent_displacements.append(dist)
            if len(profile.recent_displacements) > 300:
                profile.recent_displacements = profile.recent_displacements[-300:]

        # Position history
        profile.centroid_history.append((cx, cy, frame_idx))
        if len(profile.centroid_history) > 500:
            profile.centroid_history = profile.centroid_history[-500:]

        # Grid entropy
        col = min(int(cx / self.cell_w), GRID_COLS - 1)
        row = min(int(cy / self.cell_h), GRID_ROWS - 1)
        profile.grid_cells_visited.add((col, row))

        # Stability detection
        if len(profile.centroid_history) >= STABILITY_WINDOW:
            recent = profile.centroid_history[-STABILITY_WINDOW:]
            xs = [p[0] for p in recent]
            ys = [p[1] for p in recent]
            spread = max(max(xs) - min(xs), max(ys) - min(ys))
            if spread <= STABILITY_RADIUS_PX:
                if not profile.is_settled:
                    profile.settled_frame = frame_idx
                    profile.is_settled = True
            else:
                profile.is_settled = False
                profile.settled_frame = -1

        # Smoothed box
        new_box = np.array([x1, y1, x2, y2], dtype=np.float32)
        if profile.smoothed_box is None:
            profile.smoothed_box = new_box
        else:
            profile.smoothed_box = 0.7 * profile.smoothed_box + 0.3 * new_box

    def auto_calibrate(self, frame_idx: int):
        if self._calibrated:
            return
        displacements = []
        entropies = []
        for p in self.profiles.values():
            if p.total_frames >= 60:
                displacements.append(p.avg_displacement_per_frame())
                entropies.append(p.entropy())
        if len(displacements) < 3:
            return

        displacements.sort()
        entropies.sort()
        p50_d = displacements[len(displacements) // 2]
        p75_d = displacements[int(len(displacements) * 0.75)]
        p50_e = entropies[len(entropies) // 2]
        p75_e = entropies[int(len(entropies) * 0.75)]

        if p75_d > 0:
            self._displacement_high = max(p75_d, 0.5)
            self._displacement_med = max(p50_d, 0.2)
        if p75_e > 0:
            self._entropy_high = max(p75_e, 0.03)
            self._entropy_med = max(p50_e, 0.02)
        self._calibrated = True

    def compute_score(self, track_id: str, frame_idx: int) -> float:
        profile = self.profiles.get(track_id)
        if profile is None:
            return 0.0

        score = 0.0
        dh = self._displacement_high
        dm = self._displacement_med
        eh = self._entropy_high
        em = self._entropy_med

        # Signal B: Displacement
        avg_d = profile.avg_displacement_per_frame()
        rec_d = profile.recent_avg_displacement(90)
        if avg_d >= dh and rec_d >= dm:
            score += WEIGHT_DISPLACEMENT
        elif avg_d >= dh or rec_d >= dh:
            score += WEIGHT_DISPLACEMENT * 0.7
        elif avg_d >= dm and rec_d >= dm:
            score += WEIGHT_DISPLACEMENT * 0.4
        elif avg_d >= dm:
            score += WEIGHT_DISPLACEMENT * 0.15

        # Signal C: Entropy
        ent = profile.entropy()
        if ent >= eh:
            score += WEIGHT_ENTROPY
        elif ent >= em:
            score += WEIGHT_ENTROPY * 0.5
        elif ent >= em * 0.5:
            score += WEIGHT_ENTROPY * 0.15

        # Signal D: Stability
        if profile.is_settled:
            pass  # settled = customer-like, 0 points
        elif profile.total_frames > MIN_FRAMES_TO_CLASSIFY:
            if profile.settled_frame == -1:
                score += WEIGHT_STABILITY  # never settled = staff
            else:
                score += WEIGHT_STABILITY * 0.5  # settled then moved

        # Signal E: Persistence
        pers = profile.persistence_ratio(frame_idx)
        if pers >= LONG_PRESENCE_RATIO and not profile.is_settled:
            score += WEIGHT_PERSISTENCE
        elif pers >= LONG_PRESENCE_RATIO * 0.6 and not profile.is_settled:
            score += WEIGHT_PERSISTENCE * 0.5
        elif pers >= LONG_PRESENCE_RATIO and profile.is_settled:
            score += WEIGHT_PERSISTENCE * 0.1

        return score

    def classify(self, track_id: str, frame_idx: int) -> str:
        profile = self.profiles.get(track_id)
        if profile is None:
            return "UNKNOWN"
        if profile.is_face_matched_staff:
            profile.classification = "STAFF"
            return "STAFF"
        if profile.total_frames < MIN_FRAMES_TO_CLASSIFY:
            profile.classification = "PENDING"
            return "PENDING"
        if not self._calibrated and frame_idx >= LEARNING_PHASE_FRAMES:
            self.auto_calibrate(frame_idx)

        score = self.compute_score(track_id, frame_idx)
        profile.staff_score = score

        if score >= STAFF_THRESHOLD:
            profile.classification = "STAFF"
        elif score <= CUSTOMER_THRESHOLD:
            profile.classification = "CUSTOMER"
        else:
            profile.classification = "PENDING"
        return profile.classification

    def mark_staff_by_face(self, track_id: str):
        profile = self.profiles.get(track_id)
        if profile:
            profile.is_face_matched_staff = True
            profile.classification = "STAFF"
            profile.face_match_count += 1

    def get_phase(self, frame_idx: int) -> str:
        if frame_idx <= LEARNING_PHASE_FRAMES:
            return "LEARNING"
        elif frame_idx <= LEARNING_PHASE_FRAMES + CENSUS_PHASE_FRAMES:
            return "CENSUS"
        return "MONITORING"

    def get_all_active(self, frame_idx: int, ttl: int = 90) -> list[str]:
        return [tid for tid, p in self.profiles.items()
                if frame_idx - p.last_seen <= ttl]

    def cleanup_stale(self, frame_idx: int, ttl: int = 120):
        stale = [tid for tid, p in self.profiles.items()
                 if frame_idx - p.last_seen > ttl
                 and not p.is_counted and not p.is_face_matched_staff]
        for tid in stale:
            del self.profiles[tid]

    def get_stats(self, frame_idx: int) -> dict:
        active = self.get_all_active(frame_idx)
        staff = [t for t in active if self.profiles[t].classification == "STAFF"]
        customers = [t for t in active if self.profiles[t].classification == "CUSTOMER"]
        pending = [t for t in active if self.profiles[t].classification == "PENDING"]
        return {
            "active_tracks": len(active),
            "staff_count": len(staff),
            "customer_count": len(customers),
            "pending_count": len(pending),
            "phase": self.get_phase(frame_idx),
            "calibrated": self._calibrated,
            "disp_high": round(self._displacement_high, 2),
            "disp_med": round(self._displacement_med, 2),
            "ent_high": round(self._entropy_high, 4),
            "ent_med": round(self._entropy_med, 4),
        }