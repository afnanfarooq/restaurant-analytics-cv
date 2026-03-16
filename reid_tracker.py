"""
reid_tracker.py
───────────────
Norfair-based multi-object tracker with ReID embedding support.

Solves the core problem: ByteTrack/BoT-SORT uses IoU distance which
fails after occlusion (IoU = 0 when old position and new detection
are far apart). This tracker uses ReID embedding distance as the
primary matching metric, with IoU as a secondary signal.

This means a person who disappears behind a pillar for 5 seconds
and reappears 200 pixels away will keep the same ID — as long as
their appearance embedding matches.
"""

import numpy as np
import norfair
from norfair import Detection, Tracker, OptimizedKalmanFilterFactory
from norfair.tracker import TrackedObject

from appearance_dedup import extract_best_face, get_face_embedding, cosine_distance


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

# ReID embedding settings
REID_MATCH_THRESHOLD   = 0.45   # cosine distance — same person if below this
REID_EXTRACT_INTERVAL  = 10     # extract embedding every N frames per track
EMBEDDING_DIM          = 128    # Facenet embedding size

# Tracker settings
INITIALIZATION_DELAY   = 3      # frames before a track is confirmed
HIT_COUNTER_MAX        = 90     # frames to keep a lost track alive (~3 sec at 30fps)
DISTANCE_THRESHOLD     = 0.50   # max distance for matching (combined metric)
PAST_DETECTIONS_LENGTH = 5      # smoothing window for Kalman filter

# Distance fusion
IOU_WEIGHT             = 0.3    # weight for IoU distance in combined metric
REID_WEIGHT            = 0.7    # weight for ReID distance in combined metric
FALLBACK_IOU_ONLY      = 1.0    # use this when no embeddings are available


# ─────────────────────────────────────────────
# EMBEDDING CACHE
# ─────────────────────────────────────────────

class EmbeddingCache:
    """
    Maintains ReID embeddings for active tracks.
    Stores multiple embeddings per track and uses the average for matching.
    """

    def __init__(self, max_per_track: int = 5):
        self.max_per_track = max_per_track
        # track_id -> list of embeddings
        self.embeddings: dict[int, list[np.ndarray]] = {}
        # track_id -> last frame embedding was extracted
        self.last_extract: dict[int, int] = {}
        # detection_idx -> embedding (temporary, per-frame)
        self.detection_embeddings: dict[int, np.ndarray] = {}

    def should_extract(self, track_id: int, frame_idx: int) -> bool:
        last = self.last_extract.get(track_id, -999)
        return (frame_idx - last) >= REID_EXTRACT_INTERVAL

    def add_embedding(self, track_id: int, embedding: np.ndarray, frame_idx: int):
        if track_id not in self.embeddings:
            self.embeddings[track_id] = []
        embs = self.embeddings[track_id]
        if len(embs) >= self.max_per_track:
            embs.pop(0)  # remove oldest
        embs.append(embedding)
        self.last_extract[track_id] = frame_idx

    def get_avg_embedding(self, track_id: int) -> np.ndarray | None:
        embs = self.embeddings.get(track_id, [])
        if not embs:
            return None
        return np.mean(embs, axis=0).astype(np.float32)

    def set_detection_embedding(self, det_idx: int, embedding: np.ndarray):
        self.detection_embeddings[det_idx] = embedding

    def get_detection_embedding(self, det_idx: int) -> np.ndarray | None:
        return self.detection_embeddings.get(det_idx)

    def clear_frame_detections(self):
        self.detection_embeddings.clear()

    def remove_track(self, track_id: int):
        self.embeddings.pop(track_id, None)
        self.last_extract.pop(track_id, None)


# ─────────────────────────────────────────────
# DISTANCE FUNCTION
# ─────────────────────────────────────────────

# Global reference to the embedding cache (set by ReIDTracker)
_embedding_cache: EmbeddingCache = None


def embedding_iou_distance(detection: Detection, tracked_object: TrackedObject) -> float:
    """
    Combined distance function: ReID embedding + IoU.
    
    When embeddings are available for both the detection and tracked object,
    uses a weighted combination of cosine distance and IoU distance.
    When embeddings are missing, falls back to IoU-only distance.
    
    This is the key fix: after occlusion, IoU is useless (the positions
    are too far apart), but the ReID embedding can still match correctly.
    """
    global _embedding_cache

    # ── IoU distance ──
    det_box = detection.points.flatten()  # [x1, y1, x2, y2]
    
    # Get tracked object's estimated position
    track_box = tracked_object.estimate.flatten()
    
    if len(det_box) >= 4 and len(track_box) >= 4:
        iou = compute_iou(det_box[:4], track_box[:4])
        iou_dist = 1.0 - iou  # 0 = perfect overlap, 1 = no overlap
    else:
        iou_dist = 1.0

    # ── ReID embedding distance ──
    reid_dist = None
    if _embedding_cache is not None:
        # Get detection embedding (stored by index in detection.data)
        det_idx = detection.data.get("det_idx") if detection.data else None
        det_emb = _embedding_cache.get_detection_embedding(det_idx) if det_idx is not None else None

        # Get tracked object embedding
        track_id = tracked_object.id
        track_emb = _embedding_cache.get_avg_embedding(track_id)

        if det_emb is not None and track_emb is not None:
            reid_dist = cosine_distance(det_emb, track_emb)

    # ── Combine ──
    if reid_dist is not None:
        # Both embeddings available — use weighted combination
        # But if IoU is very bad (post-occlusion), rely more on ReID
        if iou_dist > 0.9:
            # IoU says "no overlap at all" — trust ReID mostly
            combined = REID_WEIGHT * reid_dist + (1 - REID_WEIGHT) * min(iou_dist, 0.5)
        else:
            combined = REID_WEIGHT * reid_dist + IOU_WEIGHT * iou_dist
        return combined
    else:
        # No embeddings — fall back to IoU only
        return iou_dist * FALLBACK_IOU_ONLY


def compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute IoU between two [x1,y1,x2,y2] boxes."""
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
    Norfair-based tracker with ReID embedding support.
    
    Drop-in replacement for Ultralytics' built-in tracker.
    
    Usage:
        tracker = ReIDTracker()
        
        # Each frame:
        results = model(frame, classes=[0])  # YOLO detection (no tracking)
        tracks = tracker.update(results, frame, frame_idx)
        # tracks = list of (track_id, bbox) tuples
    """

    def __init__(self):
        global _embedding_cache

        self.embedding_cache = EmbeddingCache()
        _embedding_cache = self.embedding_cache

        self.tracker = Tracker(
            distance_function=embedding_iou_distance,
            distance_threshold=DISTANCE_THRESHOLD,
            hit_counter_max=HIT_COUNTER_MAX,
            initialization_delay=INITIALIZATION_DELAY,
            past_detections_length=PAST_DETECTIONS_LENGTH,
            filter_factory=OptimizedKalmanFilterFactory(),
        )

        self._frame_count = 0

    def update(self, yolo_results, frame: np.ndarray, frame_idx: int) -> list[tuple[int, np.ndarray]]:
        """
        Process YOLO detections and return tracked objects.
        
        Args:
            yolo_results: YOLO model output (from model(frame))
            frame: BGR frame for face extraction
            frame_idx: current frame number
            
        Returns:
            List of (track_id, bbox_array) where bbox is [x1,y1,x2,y2]
        """
        self._frame_count = frame_idx
        self.embedding_cache.clear_frame_detections()

        # Convert YOLO detections to Norfair format
        boxes = yolo_results[0].boxes
        if boxes is None or len(boxes) == 0:
            tracked = self.tracker.update()
            return self._format_output(tracked)

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()

        norfair_detections = []
        for i, (box, conf) in enumerate(zip(xyxy, confs)):
            x1, y1, x2, y2 = box
            # Norfair Detection takes points as [[x1,y1], [x2,y2]]
            det = Detection(
                points=np.array([[x1, y1], [x2, y2]]),
                scores=np.array([conf, conf]),
                data={"det_idx": i, "box": box},
            )
            norfair_detections.append(det)

            # Extract face embedding for this detection
            crop = self._safe_crop(frame, box)
            if crop is not None:
                face = extract_best_face(crop)
                if face is not None:
                    emb = get_face_embedding(face)
                    if emb is not None:
                        self.embedding_cache.set_detection_embedding(i, emb)

        # Run Norfair tracker
        tracked_objects = self.tracker.update(detections=norfair_detections)

        # Update embedding cache for tracked objects
        for obj in tracked_objects:
            if obj.last_detection is not None and obj.last_detection.data:
                det_idx = obj.last_detection.data.get("det_idx")
                det_emb = self.embedding_cache.get_detection_embedding(det_idx) if det_idx is not None else None
                if det_emb is not None and self.embedding_cache.should_extract(obj.id, frame_idx):
                    self.embedding_cache.add_embedding(obj.id, det_emb, frame_idx)

        return self._format_output(tracked_objects)

    def _format_output(self, tracked_objects) -> list[tuple[int, np.ndarray]]:
        """Convert Norfair tracked objects to (id, bbox) tuples."""
        results = []
        for obj in tracked_objects:
            if not obj.live_points.any():
                continue
            # Norfair stores estimate as [[x1,y1], [x2,y2]]
            est = obj.estimate
            if est.shape[0] >= 2:
                bbox = np.array([est[0][0], est[0][1], est[1][0], est[1][1]])
                results.append((obj.id, bbox))
        return results

    def _safe_crop(self, frame: np.ndarray, box: np.ndarray, min_px: int = 40) -> np.ndarray | None:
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
        """Return IDs of all currently active tracks."""
        return [obj.id for obj in self.tracker.tracked_objects if obj.live_points.any()]