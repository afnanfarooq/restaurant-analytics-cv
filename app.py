"""
app.py (v2)
───────────
Zero-Config Smart Restaurant Customer Counter
Drop into any restaurant. No zones. No lines. No setup.
Just provide staff photos and point it at a video feed.

v2 changes:
  - Body embeddings for tracking + dedup (via boxmot OSNet)
  - Face embeddings kept only for staff gallery matching
  - Syncs body embeddings from ReIDTracker into dedup module
  - Updated stats display (stations, calibrations)
"""

import streamlit as st
import cv2
import numpy as np
import csv
import os
import time
import traceback
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO

from behavioral_classifier import (
    BehavioralClassifier, TrackProfile,
    LEARNING_PHASE_FRAMES, CENSUS_PHASE_FRAMES,
    MIN_FRAMES_TO_CLASSIFY,
)
from appearance_dedup import (
    AppearanceDedup, StaffGallery,
    extract_best_face, get_face_embedding,
    STAFF_CONFIRM_MATCHES,
)
from reid_tracker import ReIDTracker

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
VIDEO_PATH       = "D:\\steakaway videos\\Raya St_ch2_20260228185934_20260228195934.mp4"
MODEL_PATH       = "yolo26m.pt"
STAFF_PHOTOS_DIR = "staff_photos"

MIN_CROP_PX      = 40
MIN_BOX_AREA     = 900
EDGE_MARGIN      = 0.08
TRACK_TTL        = 120
STAFF_CHECK_EARLY_INTERVAL = 5    # check face every 5 frames in learning phase
STAFF_CHECK_NORMAL_INTERVAL = 30  # check face every 30 frames after

# Output paths
OUTPUT_DIR         = "output"
OUTPUT_VIDEO_PATH  = os.path.join(OUTPUT_DIR, "annotated_output.mp4")
OUTPUT_CSV_LOG     = os.path.join(OUTPUT_DIR, "frame_log.csv")
OUTPUT_CSV_SUMMARY = os.path.join(OUTPUT_DIR, "summary.csv")


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading YOLO model…")
def load_model(path: str):
    if not Path(path).exists():
        raise FileNotFoundError(f"Model not found: {path}")
    return YOLO(path)


@st.cache_resource(show_spinner="Loading staff gallery…")
def load_staff_gallery(directory: str) -> StaffGallery:
    gallery = StaffGallery()
    gallery.load_from_directory(directory)
    return gallery


def safe_crop(frame: np.ndarray, box) -> np.ndarray | None:
    try:
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if (x2 - x1) < MIN_CROP_PX or (y2 - y1) < MIN_CROP_PX:
            return None
        crop = frame[y1:y2, x1:x2]
        return crop if crop.size > 0 else None
    except Exception:
        return None


def is_near_edge(box, frame_w: int, frame_h: int) -> bool:
    cx = (box[0] + box[2]) // 2
    cy = (box[1] + box[3]) // 2
    mx = int(frame_w * EDGE_MARGIN)
    my = int(frame_h * EDGE_MARGIN)
    return cx < mx or cx > frame_w - mx or cy < my or cy > frame_h - my


def get_color_for_class(classification: str, is_counted: bool) -> tuple:
    if classification == "STAFF":
        return (0, 0, 255)       # Red
    elif is_counted:
        return (0, 255, 0)       # Green
    elif classification == "CUSTOMER":
        return (0, 200, 0)       # Slightly darker green
    elif classification == "PENDING":
        return (0, 165, 255)     # Orange
    else:
        return (128, 128, 128)   # Gray — UNKNOWN / learning phase


def draw_phase_overlay(frame, phase: str, frame_idx: int,
                       customer_count: int, frame_h: int):
    """Draw phase indicator at bottom of frame."""
    if phase == "LEARNING":
        progress = frame_idx / LEARNING_PHASE_FRAMES
        text = f"LEARNING PHASE ({progress:.0%}) — observing behavior patterns"
        color = (0, 200, 255)  # Yellow-ish
        # Progress bar
        bar_w = int(frame.shape[1] * 0.4)
        bar_x = 10
        bar_y = frame_h - 40
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 16),
                      (50, 50, 50), -1)
        cv2.rectangle(frame, (bar_x, bar_y),
                      (bar_x + int(bar_w * progress), bar_y + 16),
                      color, -1)
    elif phase == "CENSUS":
        text = f"CENSUS — counting existing customers | Total: {customer_count}"
        color = (255, 200, 0)  # Cyan-ish
    else:
        text = f"MONITORING — counting new arrivals | Total: {customer_count}"
        color = (0, 255, 0)

    cv2.putText(frame, text, (10, frame_h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def draw_track_info(frame, box, label: str, color: tuple, score: float = None):
    """Draw bounding box and label for a tracked person."""
    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Label background
    label_text = label
    if score is not None and score > 0:
        label_text += f" [{score:.0f}]"
    (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    cv2.rectangle(frame, (x1, max(y1 - th - 10, 0)),
                  (x1 + tw + 6, max(y1 - 2, 0)), color, -1)
    cv2.putText(frame, label_text, (x1 + 3, max(y1 - 5, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)


# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────

def init_state():
    defaults = {
        "classifier":      None,
        "dedup":           AppearanceDedup(),
        "reid_tracker":    None,
        "customer_count":  0,
        "counted_ids":     set(),
        "staff_votes":     {},
        "last_frame_idx":  0,
        "running":         False,
        "error_msg":       None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ─────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────

st.title("Smart Restaurant Counter")
st.caption("Zero-config · Behavioral classification · Staff auto-exclusion")

with st.sidebar:
    st.header("Controls")
    col1, col2, col3 = st.columns(3)
    start_btn = col1.button("▶ Start", use_container_width=True)
    stop_btn  = col2.button("⏹ Stop", use_container_width=True)
    reset_btn = col3.button("🔄 Reset", use_container_width=True)

    st.divider()
    counter_placeholder = st.empty()
    counter_placeholder.metric("Unique Customers", st.session_state.customer_count)

    st.divider()
    st.header("System Status")
    status_placeholder = st.empty()

    st.divider()
    st.header("Active Tracks")
    tracks_placeholder = st.empty()

    st.divider()
    st.header("Manual Override")
    st.caption("If the system misclassifies someone, enter their track ID.")
    override_id = st.text_input("Track ID:")
    ocol1, ocol2 = st.columns(2)
    mark_staff = ocol1.button("→ Staff", use_container_width=True)
    mark_cust  = ocol2.button("→ Customer", use_container_width=True)

    if mark_staff and override_id.strip():
        sid = override_id.strip()
        classifier = st.session_state.classifier
        if classifier and sid in classifier.profiles:
            classifier.mark_staff_by_face(sid)
            # Undo customer count if needed
            if sid in st.session_state.counted_ids:
                st.session_state.counted_ids.discard(sid)
                st.session_state.customer_count = max(
                    0, st.session_state.customer_count - 1)
            st.success(f"ID {sid} → STAFF")
        else:
            st.warning(f"Track {sid} not found.")

    if mark_cust and override_id.strip():
        sid = override_id.strip()
        classifier = st.session_state.classifier
        if classifier and sid in classifier.profiles:
            p = classifier.profiles[sid]
            p.classification = "CUSTOMER"
            p.is_face_matched_staff = False
            st.success(f"ID {sid} → CUSTOMER")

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
# MAIN PROCESSING LOOP
# ─────────────────────────────────────────────

if st.session_state.running:

    # Validate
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

    # Initialize ReID tracker (persists across reruns via session state)
    if st.session_state.reid_tracker is None:
        st.session_state.reid_tracker = ReIDTracker()
    reid_tracker: ReIDTracker = st.session_state.reid_tracker

    # Load staff gallery
    staff_gallery = load_staff_gallery(STAFF_PHOTOS_DIR)

    # Open video
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        st.session_state.error_msg = f"Cannot open video: `{VIDEO_PATH}`"
        st.session_state.running = False
        st.stop()

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # ── Output setup: annotated video + CSV ──
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    frame_w_init = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h_init = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(
        OUTPUT_VIDEO_PATH, fourcc, fps, (frame_w_init, frame_h_init))

    csv_file = open(OUTPUT_CSV_LOG, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "frame", "timestamp_sec", "track_id", "classification",
        "staff_score", "avg_displacement", "recent_displacement",
        "entropy", "is_settled", "is_face_matched",
        "is_counted", "customer_label",
        "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
    ])

    # Resume support
    resume_frame = st.session_state.last_frame_idx
    WARMUP_FRAMES = 30
    if resume_frame > 0:
        seek_to = max(0, resume_frame - WARMUP_FRAMES)
        cap.set(cv2.CAP_PROP_POS_FRAMES, seek_to)

    frame_placeholder = st.empty()
    info_bar = st.empty()
    dedup: AppearanceDedup = st.session_state.dedup

    try:
        frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        warming_up = resume_frame > 0

        while cap.isOpened() and st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                info_bar.info("Video finished.")
                st.session_state.running = False
                break

            frame_idx += 1
            frame_h, frame_w = frame.shape[:2]

            # Initialize classifier on first frame
            if st.session_state.classifier is None:
                st.session_state.classifier = BehavioralClassifier(
                    frame_w, frame_h, fps)
            classifier: BehavioralClassifier = st.session_state.classifier

            # ── YOLO detection + Norfair ReID tracking ──
            try:
                # Detection only (no built-in tracking)
                results = model(frame, classes=[0], verbose=False)
                # Norfair tracks with ReID body embeddings
                tracks = reid_tracker.update(results, frame, frame_idx)
            except Exception as e:
                continue

            # Warm-up: run through silently
            if warming_up:
                if frame_idx >= resume_frame:
                    warming_up = False
                else:
                    continue

            st.session_state.last_frame_idx = frame_idx

            if not tracks:
                draw_phase_overlay(frame, classifier.get_phase(frame_idx),
                                   frame_idx, st.session_state.customer_count,
                                   frame_h)
                video_writer.write(frame)
                if frame_idx % 3 == 0:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame_placeholder.image(frame_rgb, channels="RGB",
                                            use_container_width=True)
                    time.sleep(0.01)
                continue

            phase = classifier.get_phase(frame_idx)

            # ── Process each tracked person ──
            for track_id, box in tracks:
                str_id = str(track_id)
                box_area = max(0, box[2]-box[0]) * max(0, box[3]-box[1])
                if box_area < MIN_BOX_AREA:
                    continue

                crop = safe_crop(frame, box)

                # Update behavioral profile
                classifier.update(str_id, box, frame_idx)
                profile = classifier.profiles[str_id]

                # ── Staff face matching ──
                # (Still uses face embeddings — appropriate because
                #  staff photos are frontal/posed shots)
                if (not profile.is_face_matched_staff
                    and crop is not None
                    and staff_gallery.count() > 0):

                    interval = (STAFF_CHECK_EARLY_INTERVAL
                                if phase == "LEARNING"
                                else STAFF_CHECK_NORMAL_INTERVAL)

                    if profile.total_frames % interval == 0:
                        face = extract_best_face(crop)
                        if face is not None and staff_gallery.is_staff(face):
                            votes = st.session_state.staff_votes.get(str_id, 0) + 1
                            st.session_state.staff_votes[str_id] = votes
                            if votes >= STAFF_CONFIRM_MATCHES:
                                classifier.mark_staff_by_face(str_id)
                                # Undo customer count if was counted
                                if str_id in st.session_state.counted_ids:
                                    st.session_state.counted_ids.discard(str_id)
                                    st.session_state.customer_count = max(
                                        0, st.session_state.customer_count - 1)

                # ── Sync body embeddings from tracker into dedup ──
                # v2: Uses full-body embeddings from ReIDTracker (works from any angle)
                # instead of face embeddings (which fail ~80% with overhead cameras)
                if (not profile.is_face_matched_staff
                    and profile.classification != "STAFF"):
                    dedup.sync_from_tracker(str_id, reid_tracker)

                # ── Classification + Counting ──
                classification = classifier.classify(str_id, frame_idx)

                if phase == "LEARNING":
                    # Don't count anyone yet — just observe
                    near_e = is_near_edge(box, frame_w, frame_h)
                    label = f"LEARN {str_id}"
                    if classification == "STAFF":
                        label = f"STAFF {str_id}"
                    color = get_color_for_class(classification,
                                                 is_counted=False)

                elif phase == "CENSUS":
                    # Count stable non-staff people already present
                    is_counted = str_id in st.session_state.counted_ids
                    if (not is_counted
                        and classification == "CUSTOMER"
                        and profile.total_frames >= MIN_FRAMES_TO_CLASSIFY):

                        # Appearance dedup check
                        match = dedup.find_matching_customer(str_id)
                        if match is not None:
                            dedup.track_to_customer[str_id] = match
                            st.session_state.counted_ids.add(str_id)
                            is_counted = True
                        else:
                            label_c, is_new = dedup.register_customer(str_id)
                            st.session_state.counted_ids.add(str_id)
                            if is_new:
                                st.session_state.customer_count += 1
                                counter_placeholder.metric(
                                    "Unique Customers",
                                    st.session_state.customer_count)
                            is_counted = True

                    cust_label = dedup.get_customer_label(str_id)
                    if classification == "STAFF":
                        label = f"STAFF {str_id}"
                    elif is_counted and cust_label:
                        label = f"{cust_label} (ID:{str_id})"
                    elif classification == "CUSTOMER":
                        label = f"CUST? {str_id}"
                    else:
                        label = f"CENSUS {str_id}"
                    color = get_color_for_class(classification, is_counted)

                else:
                    # MONITORING phase — count new arrivals
                    is_counted = str_id in st.session_state.counted_ids
                    if (not is_counted
                        and classification == "CUSTOMER"
                        and profile.total_frames >= MIN_FRAMES_TO_CLASSIFY):

                        match = dedup.find_matching_customer(str_id)
                        if match is not None:
                            dedup.track_to_customer[str_id] = match
                            st.session_state.counted_ids.add(str_id)
                            is_counted = True
                        else:
                            label_c, is_new = dedup.register_customer(str_id)
                            st.session_state.counted_ids.add(str_id)
                            if is_new:
                                st.session_state.customer_count += 1
                                counter_placeholder.metric(
                                    "Unique Customers",
                                    st.session_state.customer_count)
                            is_counted = True

                    cust_label = dedup.get_customer_label(str_id)
                    if classification == "STAFF":
                        label = f"STAFF {str_id}"
                    elif is_counted and cust_label:
                        label = f"{cust_label} (ID:{str_id})"
                    elif classification == "PENDING":
                        label = f"PENDING {str_id}"
                    else:
                        label = f"NEW {str_id}"
                    color = get_color_for_class(classification, is_counted)

                # ── Draw ──
                display_box = profile.smoothed_box if profile.smoothed_box is not None else box
                score = profile.staff_score if classification != "UNKNOWN" else None
                draw_track_info(frame, display_box, label, color, score)

                # ── CSV log per track per frame ──
                db = display_box
                csv_writer.writerow([
                    frame_idx,
                    round(frame_idx / fps, 2),
                    str_id,
                    classification,
                    round(profile.staff_score, 1),
                    round(profile.avg_displacement_per_frame(), 2),
                    round(profile.recent_avg_displacement(90), 2),
                    round(profile.entropy(), 4),
                    profile.is_settled,
                    profile.is_face_matched_staff,
                    profile.is_counted,
                    profile.customer_label or dedup.get_customer_label(str_id) or "",
                    int(db[0]), int(db[1]), int(db[2]), int(db[3]),
                ])

            # ── Phase overlay ──
            draw_phase_overlay(frame, phase, frame_idx,
                               st.session_state.customer_count, frame_h)

            # ── Write annotated frame to output video ──
            video_writer.write(frame)

            # ── Cleanup stale tracks ──
            if frame_idx % 20 == 0:
                classifier.cleanup_stale(frame_idx, TRACK_TTL)

            # ── Sidebar stats update ──
            if frame_idx % 15 == 0:
                stats = classifier.get_stats(frame_idx)
                cal = "Yes" if stats['calibrated'] else "No"
                status_placeholder.markdown(
                    f"**Phase:** {stats['phase']}  \n"
                    f"**Active tracks:** {stats['active_tracks']}  \n"
                    f"**Staff detected:** {stats['staff_count']}  \n"
                    f"**Pending:** {stats['pending_count']}  \n"
                    f"**Staff gallery:** {staff_gallery.count()} embeddings  \n"
                    f"**Dedup gallery:** {len(dedup.customer_embeddings)} customers  \n"
                    f"**Calibrated:** {cal}  \n"
                    f"**Calibrations:** {stats.get('calibrations', 0)}  \n"
                    f"**Stations found:** {stats.get('stations', 0)}  \n"
                    f"**Disp thresholds:** high={stats['disp_high']} med={stats['disp_med']}  \n"
                    f"**Frame:** {frame_idx}"
                )

                # Active tracks detail
                active = classifier.get_all_active(frame_idx, ttl=30)
                track_lines = []
                for tid in active[:10]:
                    p = classifier.profiles.get(tid)
                    if p:
                        disp = p.avg_displacement_per_frame()
                        rec_d = p.recent_avg_displacement(90)
                        ent = p.entropy()
                        settled = "Y" if p.is_settled else "N"
                        stn = getattr(p, 'station_visit_count', 0)
                        sam = "Y" if getattr(p, 'settled_after_movement', False) else "N"
                        track_lines.append(
                            f"**{tid}** — {p.classification} | "
                            f"disp:{disp:.1f} rec:{rec_d:.1f} "
                            f"ent:{ent:.3f} settled:{settled} "
                            f"stn:{stn} sam:{sam} "
                            f"score:{p.staff_score:.0f}"
                        )
                if track_lines:
                    tracks_placeholder.markdown("\n\n".join(track_lines))

            # ── Display (throttled to ~10 FPS for Streamlit) ──
            if frame_idx % 3 == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(frame_rgb, channels="RGB",
                                        use_container_width=True)
                time.sleep(0.01)

    except Exception:
        st.session_state.error_msg = (
            f"Error on frame {frame_idx}:\n"
            f"```\n{traceback.format_exc()}\n```")
        st.session_state.running = False
    finally:
        cap.release()
        video_writer.release()
        csv_file.close()

        # ── Write summary CSV ──
        try:
            classifier = st.session_state.classifier
            if classifier:
                with open(OUTPUT_CSV_SUMMARY, "w", newline="") as sf:
                    sw = csv.writer(sf)
                    sw.writerow([
                        "track_id", "final_classification", "staff_score",
                        "total_frames", "duration_sec",
                        "avg_displacement", "entropy", "grid_cells",
                        "ever_settled", "is_face_matched",
                        "is_counted", "customer_label",
                        "first_frame", "last_frame",
                        "avg_x", "avg_y",
                        "station_visits", "settled_after_movement",
                    ])
                    for tid, p in sorted(classifier.profiles.items(),
                                          key=lambda x: x[1].first_seen):
                        avg_pos = p.avg_position()
                        cust_label = (p.customer_label
                                      or st.session_state.dedup.get_customer_label(tid)
                                      or "")
                        sw.writerow([
                            tid,
                            p.classification,
                            round(p.staff_score, 1),
                            p.total_frames,
                            round(p.total_frames / fps, 1),
                            round(p.avg_displacement_per_frame(), 2),
                            round(p.entropy(), 4),
                            len(p.grid_cells_visited),
                            p.settled_frame >= 0 or p.is_settled,
                            p.is_face_matched_staff,
                            p.is_counted,
                            cust_label,
                            p.first_seen,
                            p.last_seen,
                            round(avg_pos[0], 1),
                            round(avg_pos[1], 1),
                            getattr(p, 'station_visit_count', 0),
                            getattr(p, 'settled_after_movement', False),
                        ])

                info_bar.success(
                    f"Outputs saved to `{OUTPUT_DIR}/`:\n"
                    f"- `annotated_output.mp4` — video with bounding boxes\n"
                    f"- `frame_log.csv` — per-track per-frame data\n"
                    f"- `summary.csv` — one row per tracked person\n\n"
                    f"**Final count: {st.session_state.customer_count} unique customers**"
                )
        except Exception as e:
            st.warning(f"Could not write summary CSV: {e}")

    if st.session_state.error_msg:
        st.error(st.session_state.error_msg)

else:
    st.info("Press **▶ Start** in the sidebar to begin.")
    st.markdown("""
    **Setup checklist:**
    1. Place staff photos in `staff_photos/` folder (2-3 photos per person)
    2. Set `VIDEO_PATH` to your CCTV video or RTSP stream
    3. Press Start — the system will learn the restaurant layout automatically
    
    **No zones to draw. No entrance lines to configure. No thresholds to tune.**
    """)
    