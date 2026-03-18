"""
app.py (v3 + VLM)
──────────────────
Smart Restaurant Customer Counter

Staff detection: VLM (GPT-5 Nano) auto-annotates staff from camera frames.
Customer counting: Body-embedding dedup with 20-min time window.
Manual override: Sidebar fallback if VLM is unavailable or wrong.

Scaled for 1-hour footage (~10-15 VLM calls total).
"""

import streamlit as st
import cv2
import numpy as np
import csv
import os
import time
import traceback
from pathlib import Path
from ultralytics import YOLO

from appearance_dedup import AppearanceDedup, StaffBodyGallery
from reid_tracker import ReIDTracker
from vlm_annotator import VLMAnnotator, VLM_MODEL

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
VIDEO_PATH       = "D:\\steakaway videos\\Raya St_ch2_20260228185934_20260228195934.mp4"
MODEL_PATH       = "yolo26m.pt"
STAFF_PHOTOS_DIR = "staff_photos"

MIN_BOX_AREA     = 400
TRACK_TTL        = 120

# Counting
MIN_FRAMES_TO_COUNT    = 45     # ~1.5 sec at 30fps before counting
STAFF_CHECK_INTERVAL   = 10     # body gallery check frequency

# Output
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


def get_color(role: str) -> tuple:
    if role == "STAFF":
        return (0, 0, 255)
    elif role == "CUSTOMER":
        return (0, 255, 0)
    elif role == "PENDING":
        return (0, 165, 255)
    return (128, 128, 128)


def draw_box(frame, box, label: str, color: tuple):
    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    cv2.rectangle(frame, (x1, max(y1 - th - 10, 0)),
                  (x1 + tw + 6, max(y1 - 2, 0)), color, -1)
    cv2.putText(frame, label, (x1 + 3, max(y1 - 5, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)


def draw_status_bar(frame, customer_count: int, staff_count: int,
                    vlm_calls: int, frame_idx: int, fps: float, frame_h: int):
    frame_w = frame.shape[1]
    elapsed = frame_idx / fps
    mins = int(elapsed // 60)
    secs = int(elapsed % 60)

    # ── Large customer count (top-right corner) ──
    count_text = f"{customer_count}"
    label_text = "Unique Customers"

    # Background box
    overlay = frame.copy()
    cv2.rectangle(overlay, (frame_w - 220, 8), (frame_w - 10, 80), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    # Large count number
    cv2.putText(frame, count_text, (frame_w - 200, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 255, 0), 3)
    # Label
    cv2.putText(frame, label_text, (frame_w - 130, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    # ── Bottom info bar ──
    bar_text = (f"Staff: {staff_count} | "
                f"VLM calls: {vlm_calls} | "
                f"{mins:02d}:{secs:02d}")
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, frame_h - 32), (frame_w, frame_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay2, 0.6, frame, 0.4, 0, frame)
    cv2.putText(frame, bar_text, (10, frame_h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)


# ─────────────────────────────────────────────
# TRACK STATE
# ─────────────────────────────────────────────

class TrackState:
    __slots__ = [
        "track_id", "first_seen", "last_seen", "total_frames",
        "role", "staff_label", "customer_label",
        "is_counted", "smoothed_box", "vlm_classified",
    ]

    def __init__(self, track_id: str, frame_idx: int):
        self.track_id = track_id
        self.first_seen = frame_idx
        self.last_seen = frame_idx
        self.total_frames = 0
        self.role = "PENDING"
        self.staff_label = None
        self.customer_label = None
        self.is_counted = False
        self.smoothed_box = None
        self.vlm_classified = False  # has VLM weighed in on this track?

    def update(self, box: np.ndarray, frame_idx: int):
        self.last_seen = frame_idx
        self.total_frames += 1
        new_box = np.array(box, dtype=np.float32)
        if self.smoothed_box is None:
            self.smoothed_box = new_box
        else:
            self.smoothed_box = 0.7 * self.smoothed_box + 0.3 * new_box


# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────

def init_state():
    defaults = {
        "reid_tracker":    None,
        "dedup":           None,
        "staff_gallery":   StaffBodyGallery(),
        "vlm":             None,
        "tracks":          {},
        "customer_count":  0,
        "counted_ids":     set(),
        "staff_ids":       set(),
        "last_frame_idx":  0,
        "running":         False,
        "error_msg":       None,
        "vlm_log":         [],  # list of (frame_idx, result_dict)
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ─────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────

st.title("Smart Restaurant Counter")
st.caption("VLM auto-detects staff · Body embeddings track everyone · Time-windowed dedup")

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
    st.header("VLM Status")
    vlm_placeholder = st.empty()

    st.divider()
    st.header("Manual Override")
    st.caption("Fallback if VLM gets it wrong.")
    override_id = st.text_input("Track ID:")
    ocol1, ocol2 = st.columns(2)
    mark_staff_btn = ocol1.button("→ Staff", use_container_width=True)
    mark_cust_btn  = ocol2.button("→ Customer", use_container_width=True)

    if mark_staff_btn and override_id.strip():
        sid = override_id.strip()
        tracks = st.session_state.tracks
        reid_tracker = st.session_state.reid_tracker
        if sid in tracks and reid_tracker is not None:
            t = tracks[sid]
            try:
                embs = reid_tracker.get_body_embeddings_list(int(sid))
            except (ValueError, AttributeError):
                embs = []
            if embs:
                label = st.session_state.staff_gallery.add_staff(embeddings=embs)
                t.role = "STAFF"
                t.staff_label = label
                st.session_state.staff_ids.add(sid)
                if sid in st.session_state.counted_ids:
                    st.session_state.counted_ids.discard(sid)
                    st.session_state.customer_count = max(
                        0, st.session_state.customer_count - 1)
                    counter_placeholder.metric(
                        "Unique Customers", st.session_state.customer_count)
                st.success(f"ID {sid} → STAFF ({label})")
            else:
                st.warning(f"Track {sid} has no embeddings yet.")
        else:
            st.warning(f"Track {sid} not found.")

    if mark_cust_btn and override_id.strip():
        sid = override_id.strip()
        tracks = st.session_state.tracks
        if sid in tracks:
            tracks[sid].role = "PENDING"
            tracks[sid].staff_label = None
            st.session_state.staff_ids.discard(sid)
            st.success(f"ID {sid} → will be counted as customer")

    st.divider()
    st.header("System Status")
    status_placeholder = st.empty()

    st.divider()
    st.header("Active Tracks")
    tracks_placeholder = st.empty()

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
        st.session_state.error_msg = f"Cannot open video: `{VIDEO_PATH}`"
        st.session_state.running = False
        st.stop()

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    if st.session_state.dedup is None:
        st.session_state.dedup = AppearanceDedup(fps=fps)
    dedup: AppearanceDedup = st.session_state.dedup

    # Output setup
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    frame_w_init = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h_init = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(
        OUTPUT_VIDEO_PATH, fourcc, fps, (frame_w_init, frame_h_init))

    csv_file = open(OUTPUT_CSV_LOG, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "frame", "timestamp_sec", "track_id", "role",
        "staff_label", "customer_label", "is_counted",
        "vlm_classified", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
    ])

    # Resume
    resume_frame = st.session_state.last_frame_idx
    if resume_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, resume_frame - 30))

    frame_placeholder = st.empty()
    info_bar = st.empty()

    all_tracks = st.session_state.tracks
    staff_gallery: StaffBodyGallery = st.session_state.staff_gallery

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

            # ── YOLO + Norfair tracking ──
            try:
                results = model(frame, classes=[0], verbose=False, conf=0.15)
                tracks = reid_tracker.update(results, frame, frame_idx)
            except Exception:
                continue

            if warming_up:
                if frame_idx >= resume_frame:
                    warming_up = False
                else:
                    continue

            st.session_state.last_frame_idx = frame_idx

            if not tracks:
                draw_status_bar(frame, st.session_state.customer_count,
                                staff_gallery.count(), vlm.calls_made,
                                frame_idx, fps, frame_h)
                video_writer.write(frame)
                if frame_idx % 3 == 0:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame_placeholder.image(frame_rgb, channels="RGB",
                                            use_container_width=True)
                    time.sleep(0.01)
                continue

            # ── Update all track states ──
            for track_id, box in tracks:
                str_id = str(track_id)
                box_area = max(0, box[2]-box[0]) * max(0, box[3]-box[1])
                if box_area < MIN_BOX_AREA:
                    continue

                if str_id not in all_tracks:
                    all_tracks[str_id] = TrackState(str_id, frame_idx)
                ts = all_tracks[str_id]
                ts.update(box, frame_idx)

                # Sync body embeddings
                dedup.sync_from_tracker(str_id, reid_tracker)

                # Update last-seen for counted customers
                if ts.is_counted:
                    dedup.update_last_seen(str_id, frame_idx)

            # ── VLM call (sparse) ──
            # Gather pending tracks for VLM consideration
            pending_for_vlm = {}
            for track_id, box in tracks:
                str_id = str(track_id)
                ts = all_tracks.get(str_id)
                if ts and ts.role == "PENDING" and not ts.vlm_classified:
                    pending_for_vlm[str_id] = ts.total_frames

            if vlm.should_call(frame_idx, pending_for_vlm):
                # Build list of ALL active tracks for the VLM to see
                vlm_track_boxes = []
                for track_id, box in tracks:
                    str_id = str(track_id)
                    ts = all_tracks.get(str_id)
                    if ts:
                        display_box = ts.smoothed_box if ts.smoothed_box is not None else box
                        vlm_track_boxes.append((str_id, display_box))

                if vlm_track_boxes:
                    vlm_result = vlm.call(frame, vlm_track_boxes, frame_idx)

                    if vlm_result:
                        st.session_state.vlm_log.append(
                            (frame_idx, vlm_result))

                        # Process staff identifications
                        for sid in vlm_result.get("staff", []):
                            if sid in all_tracks:
                                ts = all_tracks[sid]
                                ts.vlm_classified = True
                                if ts.role != "STAFF":
                                    # Save body embeddings to staff gallery
                                    try:
                                        embs = reid_tracker.get_body_embeddings_list(int(sid))
                                    except (ValueError, AttributeError):
                                        embs = []
                                    if embs:
                                        label = staff_gallery.add_staff(
                                            embeddings=embs)
                                        ts.role = "STAFF"
                                        ts.staff_label = label
                                        st.session_state.staff_ids.add(sid)
                                        # Undo count if needed
                                        if sid in st.session_state.counted_ids:
                                            st.session_state.counted_ids.discard(sid)
                                            st.session_state.customer_count = max(
                                                0, st.session_state.customer_count - 1)

                        # Mark VLM-confirmed customers — count immediately
                        for cid in vlm_result.get("customers", []):
                            if cid in all_tracks:
                                ts = all_tracks[cid]
                                ts.vlm_classified = True

                                # Count immediately if not already counted
                                if cid not in st.session_state.counted_ids:
                                    dedup.sync_from_tracker(cid, reid_tracker)
                                    match = dedup.find_matching_customer(cid, frame_idx)
                                    if match is not None:
                                        dedup.track_to_customer[cid] = match
                                        dedup.customer_last_seen[match] = frame_idx
                                        st.session_state.counted_ids.add(cid)
                                        ts.role = "CUSTOMER"
                                        ts.customer_label = match
                                        ts.is_counted = True
                                    else:
                                        label_c, is_new = dedup.register_customer(
                                            cid, frame_idx)
                                        st.session_state.counted_ids.add(cid)
                                        ts.role = "CUSTOMER"
                                        ts.customer_label = label_c
                                        ts.is_counted = True
                                        if is_new:
                                            st.session_state.customer_count += 1
                                            counter_placeholder.metric(
                                                "Unique Customers",
                                                st.session_state.customer_count)

            # ── Per-track: staff body check + counting ──
            for track_id, box in tracks:
                str_id = str(track_id)
                ts = all_tracks.get(str_id)
                if not ts or max(0, box[2]-box[0]) * max(0, box[3]-box[1]) < MIN_BOX_AREA:
                    continue

                # Staff detection is handled by VLM only.
                # Body gallery matching disabled — too many false positives
                # with dark clothing from overhead cameras.

                # Customer counting
                if (ts.role != "STAFF"
                    and str_id not in st.session_state.counted_ids
                    and ts.total_frames >= MIN_FRAMES_TO_COUNT):

                    match = dedup.find_matching_customer(str_id, frame_idx)
                    if match is not None:
                        dedup.track_to_customer[str_id] = match
                        dedup.customer_last_seen[match] = frame_idx
                        st.session_state.counted_ids.add(str_id)
                        ts.role = "CUSTOMER"
                        ts.customer_label = match
                        ts.is_counted = True
                    else:
                        label_c, is_new = dedup.register_customer(
                            str_id, frame_idx)
                        st.session_state.counted_ids.add(str_id)
                        ts.role = "CUSTOMER"
                        ts.customer_label = label_c
                        ts.is_counted = True
                        if is_new:
                            st.session_state.customer_count += 1
                            counter_placeholder.metric(
                                "Unique Customers",
                                st.session_state.customer_count)

                # ── Draw ──
                if ts.role == "STAFF":
                    label = f"STAFF {ts.staff_label or ''} (ID:{str_id})"
                elif ts.is_counted and ts.customer_label:
                    label = f"{ts.customer_label} (ID:{str_id})"
                else:
                    label = f"ID:{str_id}"
                color = get_color(ts.role)
                display_box = ts.smoothed_box if ts.smoothed_box is not None else box
                draw_box(frame, display_box, label, color)

                # CSV log
                db = display_box
                csv_writer.writerow([
                    frame_idx, round(frame_idx / fps, 2),
                    str_id, ts.role,
                    ts.staff_label or "", ts.customer_label or "",
                    ts.is_counted, ts.vlm_classified,
                    int(db[0]), int(db[1]), int(db[2]), int(db[3]),
                ])

            # ── Status bar ──
            draw_status_bar(frame, st.session_state.customer_count,
                            staff_gallery.count(), vlm.calls_made,
                            frame_idx, fps, frame_h)
            video_writer.write(frame)

            # ── Cleanup stale ──
            if frame_idx % 20 == 0:
                stale = [tid for tid, ts in all_tracks.items()
                         if frame_idx - ts.last_seen > TRACK_TTL
                         and not ts.is_counted and ts.role != "STAFF"]
                for tid in stale:
                    dedup.cleanup_track(tid)
                    del all_tracks[tid]

            # ── Sidebar updates ──
            if frame_idx % 15 == 0:
                active = [tid for tid, ts in all_tracks.items()
                          if frame_idx - ts.last_seen <= 30]
                active_staff = [tid for tid in active
                                if all_tracks[tid].role == "STAFF"]
                active_pending = [tid for tid in active
                                  if all_tracks[tid].role == "PENDING"]

                status_placeholder.markdown(
                    f"**Active tracks:** {len(active)}  \n"
                    f"**Staff (body-matched):** {len(active_staff)}  \n"
                    f"**Pending:** {len(active_pending)}  \n"
                    f"**Staff gallery:** {staff_gallery.count()}  \n"
                    f"**Customer gallery:** {len(dedup.customer_embeddings)}  \n"
                    f"**VLM calls:** {vlm.calls_made} "
                    f"({vlm.calls_remaining} remaining)  \n"
                    f"**Frame:** {frame_idx} "
                    f"({frame_idx / fps:.1f}s)"
                )

                vlm_placeholder.markdown(
                    f"**VLM:** {'Connected' if vlm.is_available() else 'Ollama not running'}  \n"
                    f"**Model:** {VLM_MODEL if vlm.is_available() else 'N/A'}  \n"
                    f"**Staff photos:** {vlm.staff_photo_count}  \n"
                    f"**Mode:** {'Photo matching' if vlm.has_staff_photos else 'Appearance guessing'}  \n"
                    f"**Calls made:** {vlm.calls_made}  \n"
                    f"**Last VLM log:**  \n"
                    + (f"```{st.session_state.vlm_log[-1][1]}```"
                       if st.session_state.vlm_log else "No calls yet")
                )

                track_lines = []
                for tid in active[:12]:
                    ts = all_tracks[tid]
                    lbl = ts.staff_label or ts.customer_label or ""
                    vlm_tag = " [VLM]" if ts.vlm_classified else ""
                    track_lines.append(
                        f"**{tid}** — {ts.role} {lbl}{vlm_tag} | "
                        f"{ts.total_frames}f"
                    )
                if track_lines:
                    tracks_placeholder.markdown("\n\n".join(track_lines))

            # ── Display ──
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

        try:
            with open(OUTPUT_CSV_SUMMARY, "w", newline="") as sf:
                sw = csv.writer(sf)
                sw.writerow([
                    "track_id", "role", "staff_label", "customer_label",
                    "total_frames", "duration_sec", "is_counted",
                    "vlm_classified", "first_frame", "last_frame",
                ])
                for tid, ts in sorted(all_tracks.items(),
                                       key=lambda x: x[1].first_seen):
                    sw.writerow([
                        tid, ts.role,
                        ts.staff_label or "", ts.customer_label or "",
                        ts.total_frames, round(ts.total_frames / fps, 1),
                        ts.is_counted, ts.vlm_classified,
                        ts.first_seen, ts.last_seen,
                    ])
            info_bar.success(
                f"**Final count: {st.session_state.customer_count} unique customers**\n\n"
                f"VLM calls used: {vlm.calls_made}\n\n"
                f"Outputs saved to `{OUTPUT_DIR}/`"
            )
        except Exception as e:
            st.warning(f"Could not write summary: {e}")

    if st.session_state.error_msg:
        st.error(st.session_state.error_msg)

else:
    st.info("Press **▶ Start** in the sidebar to begin.")
    st.markdown(f"""
    **How it works:**
    1. Press Start — counting begins immediately
    2. Local VLM (`{VLM_MODEL}`) auto-identifies staff from the video
    3. Staff photos in `staff_photos/` improve accuracy (VLM matches them)
    4. Staff appearances are saved — auto-recognized even with new track IDs
    5. Everyone else is counted as a unique customer (with dedup)
    6. Manual override available in sidebar if VLM gets it wrong
    
    **Setup:**
    ```
    ollama pull {VLM_MODEL}
    ollama serve
    ```
    Place staff photos in `staff_photos/` folder (optional but recommended).
    """)