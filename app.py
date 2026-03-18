"""
app.py (v6 — fixed video display + output writing)
────────────────────────────────────────
Smart Restaurant Customer Counter

Phase 1: Calibration — click to draw tripwire on first frame
Phase 2: Census (~30s) — count people already inside, identify staff
Phase 3: Tripwire Counting — count door crossings, exclude staff

Total visitors = initial census customers + tripwire entries

FIXES from v5:
  - Frame display throttled to every ~0.5s (not every 2 frames) → actually renders
  - Display frame downscaled before sending to browser → much less I/O
  - Sidebar updates throttled to every ~1s
  - Video writer uses append-safe pattern (doesn't overwrite on rerun)
  - Added time.sleep yield so Streamlit event loop can flush
  - CSV log opened in append mode on resume
"""

import streamlit as st
import cv2
import numpy as np
import csv
import os
import time
import traceback
import warnings
from pathlib import Path
from ultralytics import YOLO
from streamlit_image_coordinates import streamlit_image_coordinates

from appearance_dedup import AppearanceDedup, StaffBodyGallery
from reid_tracker import ReIDTracker
from vlm_annotator import VLMAnnotator, VLM_MODEL
from behavioral_classifier import BehavioralClassifier

# Suppress PyTorch FP16 inplace warnings
warnings.filterwarnings("ignore", message=".*Inplace update to inference tensor.*")
warnings.filterwarnings("ignore", message=".*inference tensor outside InferenceMode.*")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
VIDEO_PATH       = "/root/steakaway videos/Raya St_ch2_20260228185934_20260228195934.mp4"
MODEL_PATH       = "yolov8n.pt"
STAFF_PHOTOS_DIR = "staff_photos"

# Detection
YOLO_CONF          = 0.30
YOLO_INPUT_SIZE    = 960
MIN_BOX_AREA       = 500
MAX_BOX_AREA_RATIO = 0.25
MIN_ASPECT_RATIO   = 0.8
MAX_ASPECT_RATIO   = 5.0
TRACK_TTL          = 120

# Census
CENSUS_DURATION_SEC  = 30
CENSUS_MIN_FRAMES    = 30

# Tripwire
CROSSING_COOLDOWN    = 45
CROSSING_MIN_FRAMES  = 10

# Output
OUTPUT_DIR         = "output"
OUTPUT_VIDEO_PATH  = os.path.join(OUTPUT_DIR, "annotated_output.mp4")
OUTPUT_CSV_LOG     = os.path.join(OUTPUT_DIR, "crossing_log.csv")
OUTPUT_CSV_SUMMARY = os.path.join(OUTPUT_DIR, "summary.csv")

# ── Display throttling (THE KEY FIX) ──
DISPLAY_INTERVAL_SEC   = 0.4    # Show a frame in Streamlit at most every 0.4s
SIDEBAR_INTERVAL_SEC   = 1.0    # Update sidebar counters every 1s
DISPLAY_MAX_WIDTH      = 800    # Downscale displayed frame to this width

# ── VLM Headcount validation ──
HEADCOUNT_INTERVAL_SEC = 60     # VLM headcount every 60s during COUNTING phase
HEADCOUNT_DISCREPANCY  = 2      # Flag if VLM count differs by this much


# ─────────────────────────────────────────────
# TRIPWIRE GEOMETRY
# ─────────────────────────────────────────────

class Tripwire:
    def __init__(self, pt1: tuple, pt2: tuple, inside_point: tuple):
        self.pt1 = np.array(pt1, dtype=np.float32)
        self.pt2 = np.array(pt2, dtype=np.float32)
        self.inside_sign = self._side(np.array(inside_point, dtype=np.float32))

    def _side(self, point: np.ndarray) -> float:
        d = (self.pt2[0] - self.pt1[0]) * (point[1] - self.pt1[1]) \
          - (self.pt2[1] - self.pt1[1]) * (point[0] - self.pt1[0])
        return 1.0 if d >= 0 else -1.0

    def get_side(self, point: tuple) -> str:
        s = self._side(np.array(point, dtype=np.float32))
        return "inside" if s == self.inside_sign else "outside"

    def check_crossing(self, prev_pos: tuple, curr_pos: tuple) -> str | None:
        prev_s = self._side(np.array(prev_pos, dtype=np.float32))
        curr_s = self._side(np.array(curr_pos, dtype=np.float32))
        if prev_s == curr_s:
            return None
        return "entry" if curr_s == self.inside_sign else "exit"

    def draw(self, frame: np.ndarray):
        p1 = (int(self.pt1[0]), int(self.pt1[1]))
        p2 = (int(self.pt2[0]), int(self.pt2[1]))
        cv2.line(frame, p1, p2, (0, 0, 255), 2)
        mid = ((p1[0]+p2[0])//2, (p1[1]+p2[1])//2)
        cv2.putText(frame, "TRIPWIRE", (mid[0]-40, mid[1]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)


# ─────────────────────────────────────────────
# TRACK STATE
# ─────────────────────────────────────────────

class TrackState:
    __slots__ = [
        "track_id", "first_seen", "last_seen", "total_frames",
        "role", "staff_label",
        "smoothed_box", "vlm_classified",
        "behavioral_score", "classified_by",
        "centroid_history",
        "last_crossing_frame",
        "has_entered", "has_exited",
        "counted_in_census",
        "current_side",
    ]

    def __init__(self, track_id: str, frame_idx: int):
        self.track_id = track_id
        self.first_seen = frame_idx
        self.last_seen = frame_idx
        self.total_frames = 0
        self.role = "CUSTOMER"
        self.staff_label = None
        self.smoothed_box = None
        self.vlm_classified = False
        self.behavioral_score = 0.0
        self.classified_by = None
        self.centroid_history = []
        self.last_crossing_frame = -9999
        self.has_entered = False
        self.has_exited = False
        self.counted_in_census = False
        self.current_side = None

    def update(self, box: np.ndarray, frame_idx: int):
        self.last_seen = frame_idx
        self.total_frames += 1
        new_box = np.array(box, dtype=np.float32)
        cx = (new_box[0] + new_box[2]) / 2
        cy = (new_box[1] + new_box[3]) / 2
        self.centroid_history.append((cx, cy))
        if len(self.centroid_history) > 60:
            self.centroid_history = self.centroid_history[-60:]
        if self.smoothed_box is None:
            self.smoothed_box = new_box
        else:
            self.smoothed_box = 0.7 * self.smoothed_box + 0.3 * new_box

    @property
    def centroid(self):
        return self.centroid_history[-1] if self.centroid_history else None

    @property
    def prev_centroid(self):
        return self.centroid_history[-2] if len(self.centroid_history) >= 2 else None


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading YOLO model…")
def load_model(path: str):
    if not Path(path).exists():
        raise FileNotFoundError(f"Model not found: {path}")
    return YOLO(path)


def get_color(role: str) -> tuple:
    return {"STAFF": (0, 0, 255), "CUSTOMER": (0, 255, 0),
            "PENDING": (0, 165, 255)}.get(role, (128, 128, 128))


def is_valid_person_box(box, frame_h: int, frame_w: int) -> bool:
    x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
    w, h = max(0, x2-x1), max(0, y2-y1)
    area = w * h
    if area < MIN_BOX_AREA:
        return False
    if frame_h * frame_w > 0 and area / (frame_h * frame_w) > MAX_BOX_AREA_RATIO:
        return False
    if w > 0:
        ar = h / w
        if ar < MIN_ASPECT_RATIO or ar > MAX_ASPECT_RATIO:
            return False
    return True


def draw_box(frame, box, label: str, color: tuple):
    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    cv2.rectangle(frame, (x1, max(y1-th-10, 0)),
                  (x1+tw+6, max(y1-2, 0)), color, -1)
    cv2.putText(frame, label, (x1+3, max(y1-5, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)


def draw_status_bar(frame, live_inside, total_visitors, entries, exits,
                    staff_count, vlm_calls, frame_idx, fps, frame_h, phase):
    frame_w = frame.shape[1]
    mins, secs = int(frame_idx/fps//60), int(frame_idx/fps%60)

    overlay = frame.copy()
    cv2.rectangle(overlay, (frame_w-280, 8), (frame_w-10, 85), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    cv2.putText(frame, f"{live_inside}", (frame_w-260, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 3)
    cv2.putText(frame, "Inside Now", (frame_w-175, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    cv2.putText(frame, f"Total: {total_visitors}", (frame_w-175, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    cv2.putText(frame, f"In:{entries} Out:{exits}", (frame_w-175, 78),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

    bar = (f"Staff: {staff_count} | VLM: {vlm_calls} | "
           f"{phase} | {mins:02d}:{secs:02d}")
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, frame_h-32), (frame_w, frame_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay2, 0.6, frame, 0.4, 0, frame)
    cv2.putText(frame, bar, (10, frame_h-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)


def fmt_time(fi, fps):
    s = fi / fps
    return f"{int(s//60):02d}:{int(s%60):02d}"


def log_event(fi, fps, msg):
    entry = f"`{fmt_time(fi, fps)}` — {msg}"
    st.session_state.event_log.append(entry)
    print(f"[EVENT] {entry}")


def undo_staff_counts(ts, str_id):
    if ts.counted_in_census:
        st.session_state.census_count = max(0, st.session_state.census_count - 1)
        ts.counted_in_census = False
    if ts.has_entered and str_id in st.session_state.crossed_ids:
        st.session_state.entry_count = max(0, st.session_state.entry_count - 1)
    st.session_state.total_visitors = (
        st.session_state.census_count + st.session_state.entry_count)


def downscale_for_display(frame_rgb, max_w=DISPLAY_MAX_WIDTH):
    """Shrink frame before sending to browser — saves huge I/O."""
    h, w = frame_rgb.shape[:2]
    if w <= max_w:
        return frame_rgb
    scale = max_w / w
    return cv2.resize(frame_rgb, (max_w, int(h * scale)),
                      interpolation=cv2.INTER_AREA)


# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────

def init_state():
    defaults = {
        "reid_tracker": None, "dedup": None,
        "staff_gallery": StaffBodyGallery(),
        "vlm": None, "classifier": None,
        "tracks": {},
        "tripwire": None,
        "click_points": [],
        "confirmed": False,
        "census_count": 0, "entry_count": 0, "exit_count": 0,
        "total_visitors": 0, "crossed_ids": set(),
        "staff_ids": set(), "staff_count": 0,
        "phase": "CALIBRATION",
        "census_end_frame": 0, "last_frame_idx": 0,
        "running": False, "error_msg": None,
        "vlm_log": [], "event_log": [],
        "frames_written": 0,           # Track how many frames written to video
        "headcount_log": [],           # VLM headcount validation results
        "last_headcount_frame": 0,     # Last frame headcount was run
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ─────────────────────────────────────────────
# UI — Layout all placeholders FIRST before any logic
# ─────────────────────────────────────────────

st.title("Smart Restaurant Counter")
st.caption("Tripwire entry counting · Initial census · Staff excluded")

# Main content area — reserve placeholders immediately
main_area = st.container()
frame_placeholder = main_area.empty()
info_bar = main_area.empty()

with st.sidebar:
    st.header("Controls")
    col1, col2, col3 = st.columns(3)
    start_btn = col1.button("▶ Start", use_container_width=True)
    stop_btn  = col2.button("⏹ Stop", use_container_width=True)
    reset_btn = col3.button("🔄 Reset", use_container_width=True)

    st.divider()
    counter_placeholder = st.empty()
    detail_placeholder = st.empty()

    st.divider()
    st.header("Phase")
    phase_placeholder = st.empty()
    phase_placeholder.info(f"**{st.session_state.phase}**")

    st.divider()
    st.header("Staff")
    staff_placeholder = st.empty()

    st.divider()
    st.header("Manual Staff Override")
    override_id = st.text_input("Track ID:")
    if st.button("→ Mark as Staff", use_container_width=True) and override_id.strip():
        sid = override_id.strip()
        td = st.session_state.tracks
        rt = st.session_state.reid_tracker
        if sid in td and rt is not None:
            t = td[sid]
            try:
                embs = rt.get_body_embeddings_list(int(sid))
            except (ValueError, AttributeError):
                embs = []
            if embs:
                label = st.session_state.staff_gallery.add_staff(embeddings=embs)
                t.role = "STAFF"
                t.staff_label = label
                t.classified_by = "manual"
                st.session_state.staff_ids.add(sid)
                undo_staff_counts(t, sid)
                st.success(f"ID {sid} → STAFF ({label})")
            else:
                st.warning(f"Track {sid} has no embeddings yet.")
        else:
            st.warning(f"Track {sid} not found.")

    st.divider()
    st.header("Active Tracks")
    tracks_placeholder = st.empty()

    st.divider()
    st.header("Event Log")
    event_log_placeholder = st.empty()

# ─────────────────────────────────────────────
# BUTTON LOGIC
# ─────────────────────────────────────────────

if start_btn:
    st.session_state.running = True
    st.session_state.error_msg = None
if stop_btn:
    st.session_state.running = False
if reset_btn:
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    init_state()
    st.rerun()

if st.session_state.error_msg:
    st.error(st.session_state.error_msg)

# ─────────────────────────────────────────────
# CALIBRATION PHASE — click to draw tripwire
# ─────────────────────────────────────────────

if st.session_state.phase == "CALIBRATION" and st.session_state.running:

    if not Path(VIDEO_PATH).exists():
        st.session_state.error_msg = f"Video not found: `{VIDEO_PATH}`"
        st.session_state.running = False
        st.stop()

    cap = cv2.VideoCapture(VIDEO_PATH)
    ret, first_frame = cap.read()
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    if not ret:
        st.session_state.error_msg = "Cannot read first frame."
        st.session_state.running = False
        st.stop()

    frame_h, frame_w = first_frame.shape[:2]
    pts = st.session_state.click_points
    num_pts = len(pts)

    # Draw existing points on preview
    preview = first_frame.copy()
    for i, (px, py) in enumerate(pts):
        if i < 2:
            cv2.circle(preview, (px, py), 8, (0, 255, 0), -1)
            cv2.putText(preview, f"P{i+1}", (px+12, py+5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.circle(preview, (px, py), 10, (255, 0, 0), -1)
            cv2.putText(preview, "INSIDE", (px+15, py+5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    if len(pts) >= 2:
        cv2.line(preview, (pts[0][0], pts[0][1]),
                 (pts[1][0], pts[1][1]), (0, 0, 255), 3)
        mid = ((pts[0][0]+pts[1][0])//2, (pts[0][1]+pts[1][1])//2)
        cv2.putText(preview, "TRIPWIRE", (mid[0]-50, mid[1]-15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    preview_rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)

    # Instructions
    if num_pts == 0:
        frame_placeholder.info("**Step 1:** Click the LEFT side of the doorway")
    elif num_pts == 1:
        frame_placeholder.info("**Step 2:** Click the RIGHT side of the doorway")
    elif num_pts == 2:
        frame_placeholder.info("**Step 3:** Click anywhere INSIDE the restaurant")
    else:
        frame_placeholder.success("**Tripwire ready!** Press Confirm below.")

    # Clickable image — use main area
    display_width = min(frame_w, 1200)
    scale = display_width / frame_w
    display_h = int(frame_h * scale)

    with main_area:
        coords = streamlit_image_coordinates(
            preview_rgb,
            height=display_h,
            width=display_width,
            key=f"calib_click_{num_pts}",
        )

    # Process click
    if coords is not None and num_pts < 3:
        real_x = int(coords["x"] / scale)
        real_y = int(coords["y"] / scale)
        if not pts or (abs(real_x - pts[-1][0]) > 5 or abs(real_y - pts[-1][1]) > 5):
            st.session_state.click_points.append((real_x, real_y))
            st.rerun()

    if pts:
        with main_area:
            st.caption(f"Points: {' → '.join([f'({p[0]}, {p[1]})' for p in pts])}")

    with main_area:
        col_a, col_b = st.columns(2)
        if len(pts) >= 3:
            if col_a.button("✅ Confirm & Start Counting", type="primary",
                             use_container_width=True):
                st.session_state.tripwire = Tripwire(
                    pt1=pts[0], pt2=pts[1], inside_point=pts[2])
                st.session_state.confirmed = True
                st.session_state.phase = "CENSUS"
                st.session_state.census_end_frame = int(CENSUS_DURATION_SEC * fps)
                st.rerun()
        if col_b.button("↩ Reset Points", use_container_width=True):
            st.session_state.click_points = []
            st.rerun()

# ─────────────────────────────────────────────
# COUNTING PHASES (CENSUS + TRIPWIRE)
# ─────────────────────────────────────────────

elif st.session_state.phase in ("CENSUS", "COUNTING") and st.session_state.running:

    if not Path(VIDEO_PATH).exists():
        st.session_state.error_msg = f"Video not found: `{VIDEO_PATH}`"
        st.session_state.running = False
        st.stop()

    try:
        model = load_model(MODEL_PATH)
    except Exception as e:
        st.session_state.error_msg = f"Failed to load model: {e}"
        st.session_state.running = False
        st.stop()

    if st.session_state.reid_tracker is None:
        st.session_state.reid_tracker = ReIDTracker()
    reid_tracker: ReIDTracker = st.session_state.reid_tracker

    if st.session_state.vlm is None:
        st.session_state.vlm = VLMAnnotator(staff_photos_dir=STAFF_PHOTOS_DIR)
    vlm: VLMAnnotator = st.session_state.vlm

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        st.session_state.error_msg = "Cannot open video."
        st.session_state.running = False
        st.stop()

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_w_init = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h_init = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if st.session_state.classifier is None:
        st.session_state.classifier = BehavioralClassifier(
            frame_w=frame_w_init, frame_h=frame_h_init, fps=fps)
    classifier: BehavioralClassifier = st.session_state.classifier

    if st.session_state.dedup is None:
        st.session_state.dedup = AppearanceDedup(fps=fps)
    dedup: AppearanceDedup = st.session_state.dedup

    tripwire: Tripwire = st.session_state.tripwire
    staff_gallery: StaffBodyGallery = st.session_state.staff_gallery

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── FIX: Video writer — use a UNIQUE temp file per chunk, concatenate later ──
    # On resume, write to a new chunk file so we never overwrite previous work.
    chunk_idx = st.session_state.get("video_chunk_idx", 0)
    chunk_path = os.path.join(OUTPUT_DIR, f"chunk_{chunk_idx:04d}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(
        chunk_path, fourcc, fps, (frame_w_init, frame_h_init))

    # ── FIX: CSV log — append mode on resume ──
    resume_frame = st.session_state.last_frame_idx
    is_resuming = resume_frame > 0
    csv_mode = "a" if is_resuming and os.path.exists(OUTPUT_CSV_LOG) else "w"
    csv_file = open(OUTPUT_CSV_LOG, csv_mode, newline="")
    csv_writer = csv.writer(csv_file)
    if csv_mode == "w":
        csv_writer.writerow([
            "frame", "timestamp_sec", "event", "track_id", "role",
            "classified_by", "behavioral_score",
        ])

    if resume_frame > total_frames - 100 or resume_frame < 0:
        resume_frame = 0
        st.session_state.last_frame_idx = 0
    if resume_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, resume_frame - 30))

    all_tracks = st.session_state.tracks

    yolo_scale = YOLO_INPUT_SIZE / max(frame_h_init, frame_w_init)
    if yolo_scale >= 1.0:
        yolo_scale = None

    census_end = st.session_state.census_end_frame

    # Force an initial render so the placeholder is visible
    frame_placeholder.info(f"Processing video… (resuming from frame {resume_frame})")

    # ── FIX: Wall-clock timers for display throttling ──
    last_display_time = 0.0
    last_sidebar_time = 0.0
    frames_in_chunk = 0

    try:
        frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        warming_up = resume_frame > 0

        while cap.isOpened() and st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                st.session_state.running = False
                break

            frame_idx += 1
            frame_h, frame_w = frame.shape[:2]
            if frame is None or frame.size == 0:
                continue

            # ── YOLO (FP16 + resized) ──
            try:
                if yolo_scale is not None:
                    small = cv2.resize(frame,
                        (int(frame_w * yolo_scale), int(frame_h * yolo_scale)))
                    results = model(small, classes=[0], verbose=False,
                                    conf=YOLO_CONF, half=True)
                    if results[0].boxes is not None and len(results[0].boxes) > 0:
                        results[0].boxes.data = results[0].boxes.data.clone()
                        results[0].boxes.data[:, :4] /= yolo_scale
                else:
                    results = model(frame, classes=[0], verbose=False,
                                    conf=YOLO_CONF, half=True)
                tracks = reid_tracker.update(results, frame, frame_idx)
            except Exception as e:
                print(f"[WARN] Frame {frame_idx}: {e}")
                continue

            if warming_up:
                if frame_idx >= resume_frame:
                    warming_up = False
                else:
                    continue

            st.session_state.last_frame_idx = frame_idx

            # ── Census → Counting transition ──
            if st.session_state.phase == "CENSUS" and frame_idx >= census_end:
                census_customers = 0
                for tid, ts in all_tracks.items():
                    if ts.role == "STAFF":
                        continue
                    if ts.current_side == "inside" and ts.total_frames >= CENSUS_MIN_FRAMES:
                        ts.counted_in_census = True
                        census_customers += 1
                st.session_state.census_count = census_customers
                st.session_state.total_visitors = census_customers
                st.session_state.phase = "COUNTING"
                log_event(frame_idx, fps,
                          f"**Census done:** {census_customers} customers inside, "
                          f"{len(st.session_state.staff_ids)} staff")
                phase_placeholder.success(f"**COUNTING** (census: {census_customers})")

            # ── Update tracks ──
            for track_id, box in tracks:
                str_id = str(track_id)
                if not is_valid_person_box(box, frame_h, frame_w):
                    continue
                if str_id not in all_tracks:
                    all_tracks[str_id] = TrackState(str_id, frame_idx)
                ts = all_tracks[str_id]
                ts.update(box, frame_idx)
                classifier.update(str_id, box, frame_idx)
                if ts.centroid:
                    ts.current_side = tripwire.get_side(ts.centroid)
                dedup.sync_from_tracker(str_id, reid_tracker)

            # ── Behavioral data collection (informational only — no staff decisions) ──
            for track_id, box in tracks:
                str_id = str(track_id)
                ts = all_tracks.get(str_id)
                if not ts:
                    continue
                classifier.classify(str_id, frame_idx)
                cp = classifier.profiles.get(str_id)
                if cp:
                    ts.behavioral_score = cp.staff_score

            # ── VLM — sole authority for STAFF classification ──
            # Everyone defaults to CUSTOMER. Only VLM (or manual override
            # or staff gallery re-ID) can promote to STAFF.
            unclassified_for_vlm = {}
            for track_id, box in tracks:
                str_id = str(track_id)
                ts = all_tracks.get(str_id)
                if (ts and ts.role != "STAFF"
                        and not ts.vlm_classified
                        and ts.total_frames >= 30):
                    unclassified_for_vlm[str_id] = ts.total_frames

            if vlm.should_call(frame_idx, unclassified_for_vlm) and unclassified_for_vlm:
                vlm_boxes = []
                for track_id, box in tracks:
                    str_id = str(track_id)
                    ts = all_tracks.get(str_id)
                    if ts:
                        db = ts.smoothed_box if ts.smoothed_box is not None else box
                        vlm_boxes.append((str_id, db))
                if vlm_boxes:
                    vlm_result = vlm.call(frame, vlm_boxes, frame_idx)
                    if vlm_result:
                        st.session_state.vlm_log.append((frame_idx, vlm_result))
                        for sid in vlm_result.get("staff", []):
                            if sid in all_tracks:
                                ts = all_tracks[sid]
                                ts.vlm_classified = True
                                if ts.role != "STAFF":
                                    try:
                                        embs = reid_tracker.get_body_embeddings_list(int(sid))
                                    except (ValueError, AttributeError):
                                        embs = []
                                    if embs:
                                        label = staff_gallery.add_staff(embeddings=embs)
                                    else:
                                        label = f"S{len(st.session_state.staff_ids)+1}"
                                    ts.role = "STAFF"
                                    ts.staff_label = label
                                    ts.classified_by = "vlm"
                                    st.session_state.staff_ids.add(sid)
                                    undo_staff_counts(ts, sid)
                                    log_event(frame_idx, fps,
                                              f"STAFF: ID {sid} ({label}) [VLM]")
                        for cid in vlm_result.get("customers", []):
                            if cid in all_tracks:
                                all_tracks[cid].vlm_classified = True
                                all_tracks[cid].classified_by = "vlm"

            # ── Tripwire crossing (COUNTING phase only) ──
            if st.session_state.phase == "COUNTING":
                for tid, ts in all_tracks.items():
                    if ts.role == "STAFF":
                        continue
                    if ts.total_frames < CROSSING_MIN_FRAMES:
                        continue
                    if frame_idx - ts.last_crossing_frame < CROSSING_COOLDOWN:
                        continue
                    if ts.prev_centroid is None or ts.centroid is None:
                        continue

                    crossing = tripwire.check_crossing(ts.prev_centroid, ts.centroid)
                    if crossing == "entry":
                        ts.has_entered = True
                        ts.last_crossing_frame = frame_idx
                        st.session_state.crossed_ids.add(tid)
                        st.session_state.entry_count += 1
                        st.session_state.total_visitors = (
                            st.session_state.census_count + st.session_state.entry_count)
                        log_event(frame_idx, fps,
                                  f"**→ ENTRY** ID {tid} "
                                  f"(total: {st.session_state.total_visitors})")
                        csv_writer.writerow([
                            frame_idx, round(frame_idx/fps, 2), "entry",
                            tid, ts.role, ts.classified_by or "",
                            round(ts.behavioral_score, 1)])
                    elif crossing == "exit":
                        ts.has_exited = True
                        ts.last_crossing_frame = frame_idx
                        st.session_state.exit_count += 1
                        log_event(frame_idx, fps, f"**← EXIT** ID {tid}")
                        csv_writer.writerow([
                            frame_idx, round(frame_idx/fps, 2), "exit",
                            tid, ts.role, ts.classified_by or "",
                            round(ts.behavioral_score, 1)])

            # ── Staff body gallery re-check ──
            if frame_idx % 30 == 0:
                for tid, ts in all_tracks.items():
                    if ts.role == "STAFF" or frame_idx - ts.last_seen > 30:
                        continue
                    try:
                        emb = reid_tracker.get_body_embedding(int(tid))
                    except (ValueError, AttributeError):
                        emb = None
                    if emb is not None:
                        is_match, slabel = staff_gallery.check(emb)
                        if is_match:
                            ts.role = "STAFF"
                            ts.staff_label = slabel
                            ts.classified_by = "gallery"
                            st.session_state.staff_ids.add(tid)

            # ── Compute live count (used by headcount + status bar) ──
            live_inside = max(0,
                st.session_state.census_count
                + st.session_state.entry_count
                - st.session_state.exit_count)

            # ── VLM headcount validation (COUNTING phase, every ~60s) ──
            if (st.session_state.phase == "COUNTING"
                    and vlm.is_available()
                    and vlm.calls_remaining > 10):
                headcount_interval = int(HEADCOUNT_INTERVAL_SEC * fps)
                frames_since = frame_idx - st.session_state.last_headcount_frame
                if frames_since >= headcount_interval:
                    # Build annotated frame with all visible boxes
                    hc_boxes = []
                    for track_id, box in tracks:
                        str_id = str(track_id)
                        ts = all_tracks.get(str_id)
                        if ts and ts.role != "STAFF":
                            db = ts.smoothed_box if ts.smoothed_box is not None else box
                            hc_boxes.append((str_id, db))
                    if hc_boxes:
                        hc_result = vlm.headcount(frame, hc_boxes, frame_idx)
                        if hc_result is not None:
                            st.session_state.last_headcount_frame = frame_idx
                            vlm_count = hc_result.get("customer_count", -1)
                            tracker_count = live_inside
                            diff = vlm_count - tracker_count

                            entry = {
                                "frame": frame_idx,
                                "vlm_count": vlm_count,
                                "tracker_count": tracker_count,
                                "diff": diff,
                            }
                            st.session_state.headcount_log.append(entry)

                            if abs(diff) >= HEADCOUNT_DISCREPANCY:
                                log_event(frame_idx, fps,
                                    f"⚠️ **HEADCOUNT MISMATCH** — "
                                    f"VLM sees {vlm_count} customers, "
                                    f"tracker says {tracker_count} "
                                    f"(diff: {diff:+d})")
                                # Auto-correct upward if VLM consistently
                                # sees more than the tracker
                                if diff > 0 and len(st.session_state.headcount_log) >= 2:
                                    prev = st.session_state.headcount_log[-2]
                                    if prev["diff"] > 0:
                                        adjustment = min(diff, prev["diff"])
                                        st.session_state.census_count += adjustment
                                        st.session_state.total_visitors = (
                                            st.session_state.census_count
                                            + st.session_state.entry_count)
                                        log_event(frame_idx, fps,
                                            f"📊 **AUTO-ADJUST** census +{adjustment} "
                                            f"(VLM confirmed undercounting twice)")
                            else:
                                log_event(frame_idx, fps,
                                    f"✅ Headcount OK — VLM: {vlm_count}, "
                                    f"tracker: {tracker_count}")

            # ── Draw on frame ──
            tripwire.draw(frame)
            for track_id, box in tracks:
                str_id = str(track_id)
                ts = all_tracks.get(str_id)
                if not ts or not is_valid_person_box(box, frame_h, frame_w):
                    continue
                if ts.role == "STAFF":
                    lbl = f"STAFF {ts.staff_label or ''} (ID:{str_id})"
                elif ts.counted_in_census:
                    lbl = f"CENSUS (ID:{str_id})"
                elif ts.has_entered:
                    lbl = f"ENTERED (ID:{str_id})"
                else:
                    lbl = f"ID:{str_id}"
                draw_box(frame, ts.smoothed_box if ts.smoothed_box is not None else box,
                         lbl, get_color(ts.role))

            # ── Status bar on frame ──
            draw_status_bar(frame, live_inside,
                            st.session_state.total_visitors,
                            st.session_state.entry_count,
                            st.session_state.exit_count,
                            len(st.session_state.staff_ids),
                            vlm.calls_made,
                            frame_idx, fps, frame_h,
                            st.session_state.phase)

            # ── ALWAYS write every frame to video (this is cheap) ──
            video_writer.write(frame)
            frames_in_chunk += 1

            # ── Cleanup stale tracks ──
            if frame_idx % 20 == 0:
                stale = [tid for tid, ts in all_tracks.items()
                         if frame_idx - ts.last_seen > TRACK_TTL
                         and ts.role != "STAFF"]
                for tid in stale:
                    del all_tracks[tid]

            # ──────────────────────────────────────────────
            # FIX: Throttled display — wall-clock based
            # ──────────────────────────────────────────────
            now = time.monotonic()

            # Update sidebar at ~1 Hz
            if now - last_sidebar_time >= SIDEBAR_INTERVAL_SEC:
                last_sidebar_time = now
                counter_placeholder.metric("Customers Inside", live_inside)
                detail_placeholder.markdown(
                    f"**Total visitors:** {st.session_state.total_visitors}  \n"
                    f"Census: {st.session_state.census_count} | "
                    f"Entries: {st.session_state.entry_count} | "
                    f"Exits: {st.session_state.exit_count}")

                active = [tid for tid, ts in all_tracks.items()
                          if frame_idx - ts.last_seen <= 30]
                staff_placeholder.markdown(
                    f"**Staff:** {len(st.session_state.staff_ids)}  \n"
                    f"**Gallery:** {staff_gallery.count()}  \n"
                    f"**VLM calls:** {vlm.calls_made}")
                tlines = []
                for tid in active[:15]:
                    ts = all_tracks[tid]
                    lbl = ts.staff_label or ""
                    src = f"[{ts.classified_by}]" if ts.classified_by else ""
                    side = f" ({ts.current_side})" if ts.current_side else ""
                    tlines.append(
                        f"**{tid}** — {ts.role} {lbl}{src}{side} | {ts.total_frames}f")
                if tlines:
                    tracks_placeholder.markdown("\n\n".join(tlines))
                recent = st.session_state.event_log[-20:]
                if recent:
                    event_log_placeholder.markdown("\n\n".join(reversed(recent)))

            # Display frame at ~2.5 fps to browser (every 0.4s)
            if now - last_display_time >= DISPLAY_INTERVAL_SEC:
                last_display_time = now
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                small_rgb = downscale_for_display(frame_rgb)
                frame_placeholder.image(small_rgb, channels="RGB",
                                        use_container_width=True)
                # Yield to Streamlit event loop so the image actually flushes
                time.sleep(0.01)

    except Exception:
        st.session_state.error_msg = (
            f"Error on frame {frame_idx}:\n```\n{traceback.format_exc()}\n```")
        st.session_state.running = False
    finally:
        cap.release()
        video_writer.release()
        csv_file.close()

        # Track chunk for later concatenation
        st.session_state.frames_written += frames_in_chunk
        st.session_state["video_chunk_idx"] = chunk_idx + 1
        print(f"[INFO] Chunk {chunk_idx} written: {frames_in_chunk} frames "
              f"(total across all chunks: {st.session_state.frames_written})")

        # ── Concatenate all chunks into final output ──
        try:
            chunk_files = sorted(
                [f for f in os.listdir(OUTPUT_DIR) if f.startswith("chunk_") and f.endswith(".mp4")])
            if chunk_files:
                final_writer = cv2.VideoWriter(
                    OUTPUT_VIDEO_PATH, fourcc, fps, (frame_w_init, frame_h_init))
                for cf in chunk_files:
                    cp = os.path.join(OUTPUT_DIR, cf)
                    reader = cv2.VideoCapture(cp)
                    while True:
                        ok, f = reader.read()
                        if not ok:
                            break
                        final_writer.write(f)
                    reader.release()
                final_writer.release()
                print(f"[INFO] Concatenated {len(chunk_files)} chunks → {OUTPUT_VIDEO_PATH}")
        except Exception as e:
            print(f"[WARN] Chunk concatenation failed: {e}")

        try:
            with open(OUTPUT_CSV_SUMMARY, "w", newline="") as sf:
                sw = csv.writer(sf)
                sw.writerow(["metric", "value"])
                sw.writerow(["census_customers", st.session_state.census_count])
                sw.writerow(["tripwire_entries", st.session_state.entry_count])
                sw.writerow(["tripwire_exits", st.session_state.exit_count])
                sw.writerow(["total_visitors", st.session_state.total_visitors])
                sw.writerow(["staff_identified", len(st.session_state.staff_ids)])
                sw.writerow(["vlm_calls", vlm.calls_made])
            info_bar.success(
                f"## Final Results\n\n"
                f"**Total customer visits: {st.session_state.total_visitors}**\n\n"
                f"Census (already inside): {st.session_state.census_count}\n\n"
                f"New entries: {st.session_state.entry_count}\n\n"
                f"Exits: {st.session_state.exit_count}\n\n"
                f"Staff excluded: {len(st.session_state.staff_ids)}\n\n"
                f"VLM calls: {vlm.calls_made}\n\n"
                f"Frames written: {st.session_state.frames_written}")
            counter_placeholder.metric(
                "Total Customer Visits", st.session_state.total_visitors)
        except Exception as e:
            st.warning(f"Could not write summary: {e}")
    if st.session_state.error_msg:
        st.error(st.session_state.error_msg)

elif not st.session_state.running:
    frame_placeholder.info("Press **▶ Start** to begin.")
    info_bar.markdown(f"""
    **How it works:**
    1. **Calibration** — click 3 points to draw the tripwire across the door
    2. **Census** ({CENSUS_DURATION_SEC}s) — count people already inside, identify staff
    3. **Counting** — count each door crossing, staff excluded

    **Staff detection:** behavioral classifier + VLM (sparse) + body gallery re-ID

    **Total visitors = census customers + tripwire entries**
    """)