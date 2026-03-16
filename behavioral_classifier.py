"""
behavioral_classifier.py (v2)
──────────────────────────────
Zero-config staff / customer classifier.
Camera-angle agnostic — NO bbox aspect ratio / posture detection.

Signals:
  A. Face match (override) — owner-provided staff photos
  B. Movement displacement — staff move a lot, customers don't
  C. Movement entropy — staff visit many areas, customers stay put
  D. Positional stability — customers settle quickly, staff never do
  E. Persistence — staff visible continuously while moving
  F. Station affinity (NEW) — staff return to fixed stations (POS, kitchen)
  G. Movement phase (NEW) — moved then settled = customer, not staff

Changes from v1:
  - Station detection during learning phase (fixes: staff at POS → customer)
  - "Settled after movement" asymmetric signal (fixes: walking customer → staff)
  - Shorter learning phase (45s vs 2min)
  - Temporal decay on staff score (fixes: score never decreases)
  - Fixed persistence ratio (uses time since first seen, not global frame)
  - Recalibration support (thresholds update as more data arrives)
"""

import numpy as np
from dataclasses import dataclass, field
from collections import Counter


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

GRID_COLS = 10
GRID_ROWS = 8

# Scoring weights (out of 100)
WEIGHT_DISPLACEMENT  = 25
WEIGHT_ENTROPY       = 20
WEIGHT_STABILITY     = 15
WEIGHT_PERSISTENCE   = 10
WEIGHT_STATION       = 15   # NEW: returning to fixed positions
WEIGHT_PHASE         = 15   # NEW: movement-then-settle pattern

# Classification thresholds
STAFF_THRESHOLD      = 45
CUSTOMER_THRESHOLD   = 20

# Timing
MIN_FRAMES_TO_CLASSIFY = 120   # ~4 sec at 30fps (was 150)
LEARNING_PHASE_FRAMES  = 1350  # ~45 sec at 30fps (was 3600 / 2 min)
CENSUS_PHASE_FRAMES    = 600   # ~20 sec (was 900)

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

# Station detection (NEW)
STATION_RADIUS_PX       = 60    # how close to a station to count as "at station"
STATION_MIN_VISITS      = 3     # visits to qualify as a station user
STATION_MIN_MOVERS      = 2     # movers that use a spot for it to become a station

# Temporal decay (NEW)
SCORE_DECAY_ALPHA       = 0.85  # EMA blend: new = alpha * old + (1-alpha) * fresh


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
    _ema_score: float = 0.0         # NEW: smoothed score with decay
    classification: str = "UNKNOWN"
    is_face_matched_staff: bool = False
    face_match_count: int = 0
    smoothed_box: np.ndarray = None
    is_counted: bool = False
    customer_label: str = ""

    # NEW: movement phase tracking
    had_high_movement: bool = False       # ever had high displacement?
    settled_after_movement: bool = False   # moved a lot then settled?
    station_visit_count: int = 0          # times returned to a known station
    _dwell_at_positions: list = field(default_factory=list)  # (cx, cy, duration)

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
        # v2: ratio relative to time since first seen, not global frame count
        span = current_frame - self.first_seen
        if span <= 0:
            return 0.0
        return self.total_frames / span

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
        self._calibration_count = 0   # NEW: track recalibrations
        self._displacement_high = HIGH_DISPLACEMENT_PER_FRAME
        self._displacement_med = MEDIUM_DISPLACEMENT_PER_FRAME
        self._entropy_high = HIGH_ENTROPY
        self._entropy_med = MEDIUM_ENTROPY

        # NEW: station detection
        self._stations: list[tuple[float, float]] = []  # (cx, cy) of detected stations
        self._station_candidates: Counter = Counter()    # grid_cell -> visit count by movers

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
                    # NEW: detect "moved then settled" pattern
                    if profile.had_high_movement:
                        profile.settled_after_movement = True
            else:
                profile.is_settled = False
                profile.settled_frame = -1
                profile.settled_after_movement = False

        # NEW: track if this person has ever had high movement
        if (profile.total_frames > 30
                and profile.avg_displacement_per_frame() > self._displacement_med):
            profile.had_high_movement = True

        # NEW: station affinity — check if near a known station
        if self._stations:
            for sx, sy in self._stations:
                dist = ((cx - sx)**2 + (cy - sy)**2) ** 0.5
                if dist <= STATION_RADIUS_PX:
                    profile.station_visit_count += 1
                    break

        # NEW: during learning, record where high-movers pause
        # (contributes to station discovery)
        if (profile.had_high_movement
                and profile.is_settled
                and frame_idx <= LEARNING_PHASE_FRAMES):
            cell = (col, row)
            self._station_candidates[cell] += 1

        # Smoothed box
        new_box = np.array([x1, y1, x2, y2], dtype=np.float32)
        if profile.smoothed_box is None:
            profile.smoothed_box = new_box
        else:
            profile.smoothed_box = 0.7 * profile.smoothed_box + 0.3 * new_box

    def _detect_stations(self):
        """
        Identify station positions: grid cells where multiple
        high-movement people have paused.
        (Kitchen door, POS, host stand, bar, etc.)
        """
        self._stations = []
        for cell, count in self._station_candidates.items():
            if count >= STATION_MIN_MOVERS:
                # Convert grid cell back to pixel center
                cx = (cell[0] + 0.5) * self.cell_w
                cy = (cell[1] + 0.5) * self.cell_h
                self._stations.append((cx, cy))

    def auto_calibrate(self, frame_idx: int):
        """Auto-calibrate thresholds from observed data."""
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
        self._calibration_count += 1

        # Detect stations at first calibration
        if self._calibration_count == 1:
            self._detect_stations()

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

        # Signal E: Persistence (fixed — uses span since first seen)
        pers = profile.persistence_ratio(frame_idx)
        if pers >= LONG_PRESENCE_RATIO and not profile.is_settled:
            score += WEIGHT_PERSISTENCE
        elif pers >= LONG_PRESENCE_RATIO * 0.6 and not profile.is_settled:
            score += WEIGHT_PERSISTENCE * 0.5
        elif pers >= LONG_PRESENCE_RATIO and profile.is_settled:
            score += WEIGHT_PERSISTENCE * 0.1

        # Signal F (NEW): Station affinity
        # Staff return to stations (POS, kitchen). Customers don't.
        if self._stations and profile.station_visit_count >= STATION_MIN_VISITS:
            score += WEIGHT_STATION
        elif self._stations and profile.station_visit_count >= 1:
            score += WEIGHT_STATION * 0.3

        # Signal G (NEW): Movement phase — moved then settled = customer
        # This is a NEGATIVE signal (reduces staff score)
        if profile.settled_after_movement and profile.is_settled:
            # Person walked in, moved around, then sat down → customer
            # Subtract points to counteract the displacement/entropy they accumulated
            score -= WEIGHT_PHASE
        elif (profile.had_high_movement
              and profile.is_settled
              and profile.total_frames > MIN_FRAMES_TO_CLASSIFY * 2):
            # Been settled for a long time after initial movement
            score -= WEIGHT_PHASE * 0.6

        return max(0.0, score)  # floor at 0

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

        # Calibrate at end of learning phase
        if not self._calibrated and frame_idx >= LEARNING_PHASE_FRAMES:
            self.auto_calibrate(frame_idx)

        # NEW: recalibrate periodically (every 5 min) for long videos
        recalib_interval = int(self.fps * 300)  # 5 minutes
        if (self._calibrated
                and frame_idx > LEARNING_PHASE_FRAMES + recalib_interval
                and frame_idx % recalib_interval < 2):
            self.auto_calibrate(frame_idx)

        fresh_score = self.compute_score(track_id, frame_idx)

        # NEW: temporal decay — blend fresh score with previous
        # This prevents a customer who walked in from being permanently
        # stuck at a high score after they've been sitting for 5 minutes
        if profile._ema_score == 0.0:
            profile._ema_score = fresh_score
        else:
            profile._ema_score = (
                SCORE_DECAY_ALPHA * profile._ema_score
                + (1 - SCORE_DECAY_ALPHA) * fresh_score
            )

        profile.staff_score = profile._ema_score

        if profile._ema_score >= STAFF_THRESHOLD:
            profile.classification = "STAFF"
        elif profile._ema_score <= CUSTOMER_THRESHOLD:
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
            "calibrations": self._calibration_count,
            "stations": len(self._stations),
            "disp_high": round(self._displacement_high, 2),
            "disp_med": round(self._displacement_med, 2),
            "ent_high": round(self._entropy_high, 4),
            "ent_med": round(self._entropy_med, 4),
        }