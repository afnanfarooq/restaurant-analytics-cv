"""
reid_tracker.py (v2)
────────────────────
Norfair-based tracker with FULL-BODY ReID embeddings via boxmot.

KEY CHANGE from v1:
  v1 used Facenet face embeddings → fails with overhead cameras
     because faces are rarely visible (looking down, away, occluded).
  v2 uses OSNet/CLIP full-body appearance model from boxmot that
     works from ANY angle — overhead, back-of-head, side view.

Face embeddings are still used as a BONUS signal when available
(for staff matching), but tracking no longer depends on them.

Install:
    pip install boxmot
    # weights auto-download on first use
"""

import numpy as np
import torch
import cv2
import norfair
from norfair import Detection, Tracker, OptimizedKalmanFilterFactory
from norfair.tracker import TrackedObject
from pathlib import Path

from appearance_dedup import cosine_distance


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

# Body ReID model (auto-downloaded by boxmot)
# Options: "osnet_x0_25_msmt17.pt" (fast), "osnet_x1_0_msmt17.pt" (accurate),
#          "clip_market1501.pt" (heavy but best cross-domain)
REID_MODEL_NAME        = "osnet_x0_25_msmt17.pt"
BODY_INPUT_SIZE        = (256, 128)  # h x w — standard ReID input

# Embedding extraction frequency
BODY_EXTRACT_INTERVAL  = 5       # extract body embedding every N frames
MAX_BODY_EMBEDDINGS    = 8       # rolling window per track

# Tracker core
INITIALIZATION_DELAY   = 3
HIT_COUNTER_MAX        = 120     # ~4 sec at 30fps — longer for restaurant occlusions
DISTANCE_THRESHOLD     = 0.55
PAST_DETECTIONS_LENGTH = 5

# Distance fusion weights
IOU_WEIGHT             = 0.25
BODY_REID_WEIGHT       = 0.75
FALLBACK_IOU_ONLY      = 1.0

# Thresholds
BODY_MATCH_THRESHOLD   = 0.40    # cosine distance — same person if below


# ─────────────────────────────────────────────
# BODY FEATURE EXTRACTOR (via boxmot)
# ─────────────────────────────────────────────

class BodyFeatureExtractor:
    """
    Full-body appearance feature extractor using boxmot's ReID models.

    Works from ANY camera angle — overhead, side, back.
    Extracts a 512-dim embedding from a person crop.

    boxmot handles model download, preprocessing, and inference.
    """

    def __init__(self, model_name: str = REID_MODEL_NAME, device: str = None):
        self.device = device or ("0" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._model_name = model_name

    def _ensure_loaded(self):
        if self._model is not None:
            return
        # boxmot's ReidAutoBackend handles everything: download, load, preprocess
        from boxmot.reid.core.auto_backend import ReidAutoBackend
        weights_path = Path(self._model_name)
        self._model = ReidAutoBackend(
            weights=weights_path,
            device=self.device,
            half=False,
        )

    def extract(self, bbox: np.ndarray, frame: np.ndarray) -> np.ndarray | None:
        """
        Extract body embedding for a person detected in a frame.

        Args:
            bbox: [x1, y1, x2, y2] bounding box
            frame: full BGR frame

        Returns:
            Normalized 512-dim float32 vector, or None on failure.
        """
        self._ensure_loaded()
        try:
            if frame is None or frame.size == 0:
                return None
            # boxmot API: get_features(xyxys, img)
            #   xyxys = (N, 4) array of bounding boxes
            #   img   = full frame (BGR numpy)
            xyxys = np.array(bbox, dtype=np.float32).reshape(1, 4)
            features = self._model.model.get_features(xyxys, frame)
            if features is None or len(features) == 0:
                return None
            emb = np.asarray(features, dtype=np.float32).flatten()
            # Already L2-normalized by boxmot, but ensure
            norm = np.linalg.norm(emb)
            if norm > 0:
                emb = emb / norm
            return emb
        except Exception:
            return None


# ─────────────────────────────────────────────
# EMBEDDING CACHE
# ─────────────────────────────────────────────

class EmbeddingCache:
    """
    Maintains full-body ReID embeddings for active tracks.
    Stores multiple embeddings per track and uses the average for matching.
    """

    def __init__(self, max_per_track: int = MAX_BODY_EMBEDDINGS):
        self.max_per_track = max_per_track
        self.embeddings: dict[int, list[np.ndarray]] = {}
        self.last_extract: dict[int, int] = {}
        # Per-frame detection embeddings (temporary)
        self.detection_embeddings: dict[int, np.ndarray] = {}

    def should_extract(self, track_id: int, frame_idx: int) -> bool:
        last = self.last_extract.get(track_id, -999)
        return (frame_idx - last) >= BODY_EXTRACT_INTERVAL

    def add_embedding(self, track_id: int, embedding: np.ndarray, frame_idx: int):
        if track_id not in self.embeddings:
            self.embeddings[track_id] = []
        embs = self.embeddings[track_id]
        if len(embs) >= self.max_per_track:
            embs.pop(0)
        embs.append(embedding)
        self.last_extract[track_id] = frame_idx

    def get_avg_embedding(self, track_id: int) -> np.ndarray | None:
        embs = self.embeddings.get(track_id, [])
        if not embs:
            return None
        avg = np.mean(embs, axis=0).astype(np.float32)
        norm = np.linalg.norm(avg)
        return avg / norm if norm > 0 else avg

    def set_detection_embedding(self, det_idx: int, embedding: np.ndarray):
        self.detection_embeddings[det_idx] = embedding

    def get_detection_embedding(self, det_idx: int) -> np.ndarray | None:
        return self.detection_embeddings.get(det_idx)

    def clear_frame_detections(self):
        self.detection_embeddings.clear()

    def remove_track(self, track_id: int):
        self.embeddings.pop(track_id, None)
        self.last_extract.pop(track_id, None)

    def get_all_embeddings(self, track_id: int) -> list[np.ndarray]:
        """Return raw embedding list for a track (used by dedup module)."""
        return list(self.embeddings.get(track_id, []))


# ─────────────────────────────────────────────
# DISTANCE FUNCTION
# ─────────────────────────────────────────────

_embedding_cache: EmbeddingCache = None


def body_iou_distance(detection: Detection, tracked_object: TrackedObject) -> float:
    """
    Combined distance: full-body ReID embedding + IoU.

    v1 used face embeddings here — which returned None ~80% of the time
    with an overhead camera. v2 uses body embeddings which succeed on
    virtually every detection regardless of camera angle.
    """
    global _embedding_cache

    # ── IoU distance ──
    det_box = detection.points.flatten()
    track_box = tracked_object.estimate.flatten()

    if len(det_box) >= 4 and len(track_box) >= 4:
        iou = _compute_iou(det_box[:4], track_box[:4])
        iou_dist = 1.0 - iou
    else:
        iou_dist = 1.0

    # ── Body ReID distance ──
    reid_dist = None
    if _embedding_cache is not None:
        det_idx = detection.data.get("det_idx") if detection.data else None
        det_emb = (
            _embedding_cache.get_detection_embedding(det_idx)
            if det_idx is not None else None
        )
        track_emb = _embedding_cache.get_avg_embedding(tracked_object.id)

        if det_emb is not None and track_emb is not None:
            reid_dist = cosine_distance(det_emb, track_emb)

    # ── Combine ──
    if reid_dist is not None:
        if iou_dist > 0.85:
            # Post-occlusion: no spatial overlap, trust appearance
            combined = BODY_REID_WEIGHT * reid_dist + (1 - BODY_REID_WEIGHT) * 0.4
        else:
            combined = BODY_REID_WEIGHT * reid_dist + IOU_WEIGHT * iou_dist
        return combined
    else:
        return iou_dist * FALLBACK_IOU_ONLY


def _compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# ─────────────────────────────────────────────
# MAIN TRACKER CLASS
# ─────────────────────────────────────────────

class ReIDTracker:
    """
    Norfair-based tracker with full-body ReID via boxmot.

    Drop-in replacement for v1 — same interface, better embeddings.

    Usage:
        tracker = ReIDTracker()
        results = model(frame, classes=[0])
        tracks = tracker.update(results, frame, frame_idx)
        # tracks = list of (track_id, bbox) tuples
    """

    def __init__(self, reid_model: str = REID_MODEL_NAME):
        global _embedding_cache

        self.body_extractor = BodyFeatureExtractor(model_name=reid_model)
        self.embedding_cache = EmbeddingCache()
        _embedding_cache = self.embedding_cache

        self.tracker = Tracker(
            distance_function=body_iou_distance,
            distance_threshold=DISTANCE_THRESHOLD,
            hit_counter_max=HIT_COUNTER_MAX,
            initialization_delay=INITIALIZATION_DELAY,
            past_detections_length=PAST_DETECTIONS_LENGTH,
            filter_factory=OptimizedKalmanFilterFactory(),
        )
        self._frame_count = 0

    def update(
        self, yolo_results, frame: np.ndarray, frame_idx: int
    ) -> list[tuple[int, np.ndarray]]:
        """
        Process YOLO detections and return tracked objects.

        Returns list of (track_id, bbox_array[x1,y1,x2,y2]).
        """
        self._frame_count = frame_idx
        self.embedding_cache.clear_frame_detections()

        boxes = yolo_results[0].boxes
        if boxes is None or len(boxes) == 0:
            tracked = self.tracker.update()
            return self._format_output(tracked)

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()

        norfair_detections = []
        for i, (box, conf) in enumerate(zip(xyxy, confs)):
            x1, y1, x2, y2 = box
            det = Detection(
                points=np.array([[x1, y1], [x2, y2]]),
                scores=np.array([conf, conf]),
                data={"det_idx": i, "box": box},
            )
            norfair_detections.append(det)

            # Extract BODY embedding for every detection
            emb = self.body_extractor.extract(box, frame)
            if emb is not None:
                self.embedding_cache.set_detection_embedding(i, emb)

        # Run Norfair tracker
        tracked_objects = self.tracker.update(detections=norfair_detections)

        # Update embedding cache for confirmed tracks
        for obj in tracked_objects:
            if obj.last_detection is not None and obj.last_detection.data:
                det_idx = obj.last_detection.data.get("det_idx")
                det_emb = (
                    self.embedding_cache.get_detection_embedding(det_idx)
                    if det_idx is not None else None
                )
                if (det_emb is not None
                        and self.embedding_cache.should_extract(obj.id, frame_idx)):
                    self.embedding_cache.add_embedding(obj.id, det_emb, frame_idx)

        return self._format_output(tracked_objects)

    def get_body_embedding(self, track_id: int) -> np.ndarray | None:
        """Get averaged body embedding for a track (for dedup module)."""
        return self.embedding_cache.get_avg_embedding(track_id)

    def get_body_embeddings_list(self, track_id: int) -> list[np.ndarray]:
        """Get all body embeddings for a track (for dedup gallery)."""
        return self.embedding_cache.get_all_embeddings(track_id)

    def _format_output(self, tracked_objects) -> list[tuple[int, np.ndarray]]:
        results = []
        for obj in tracked_objects:
            if not obj.live_points.any():
                continue
            est = obj.estimate
            if est.shape[0] >= 2:
                bbox = np.array([est[0][0], est[0][1], est[1][0], est[1][1]])
                results.append((obj.id, bbox))
        return results

    def _safe_crop(
        self, frame: np.ndarray, box: np.ndarray, min_px: int = 40
    ) -> np.ndarray | None:
        try:
            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            h, w = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if (x2 - x1) < min_px or (y2 - y1) < min_px:
                return None
            crop = frame[y1:y2, x1:x2]
            return crop if crop.size > 0 else None
        except Exception:
            return None

    def get_active_ids(self) -> list[int]:
        return [
            obj.id for obj in self.tracker.tracked_objects
            if obj.live_points.any()
        ]