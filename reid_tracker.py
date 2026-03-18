"""
reid_tracker.py (v3)
────────────────────
Norfair-based tracker with full-body ReID embeddings via boxmot.
Unchanged from v2 — included for completeness.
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

REID_MODEL_NAME        = "osnet_x0_25_msmt17.pt"
BODY_INPUT_SIZE        = (256, 128)

BODY_EXTRACT_INTERVAL  = 5
MAX_BODY_EMBEDDINGS    = 8

INITIALIZATION_DELAY   = 3
HIT_COUNTER_MAX        = 120
DISTANCE_THRESHOLD     = 0.55
PAST_DETECTIONS_LENGTH = 5

IOU_WEIGHT             = 0.25
BODY_REID_WEIGHT       = 0.75
FALLBACK_IOU_ONLY      = 1.0
BODY_MATCH_THRESHOLD   = 0.40


# ─────────────────────────────────────────────
# BODY FEATURE EXTRACTOR
# ─────────────────────────────────────────────

class BodyFeatureExtractor:
    def __init__(self, model_name: str = REID_MODEL_NAME, device: str = None):
        self.device = device or ("0" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._model_name = model_name

    def _ensure_loaded(self):
        if self._model is not None:
            return
        from boxmot.reid.core.auto_backend import ReidAutoBackend
        weights_path = Path(self._model_name)
        self._model = ReidAutoBackend(
            weights=weights_path,
            device=self.device,
            half=False,
        )

    def extract(self, bbox: np.ndarray, frame: np.ndarray) -> np.ndarray | None:
        """Extract body embedding. bbox=[x1,y1,x2,y2], frame=full BGR."""
        self._ensure_loaded()
        try:
            if frame is None or frame.size == 0:
                return None
            xyxys = np.array(bbox, dtype=np.float32).reshape(1, 4)
            features = self._model.model.get_features(xyxys, frame)
            if features is None or len(features) == 0:
                return None
            emb = np.asarray(features, dtype=np.float32).flatten()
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
    def __init__(self, max_per_track: int = MAX_BODY_EMBEDDINGS):
        self.max_per_track = max_per_track
        self.embeddings: dict[int, list[np.ndarray]] = {}
        self.last_extract: dict[int, int] = {}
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
        return list(self.embeddings.get(track_id, []))


# ─────────────────────────────────────────────
# DISTANCE FUNCTION
# ─────────────────────────────────────────────

_embedding_cache: EmbeddingCache = None


def body_iou_distance(detection: Detection, tracked_object: TrackedObject) -> float:
    global _embedding_cache

    det_box = detection.points.flatten()
    track_box = tracked_object.estimate.flatten()

    if len(det_box) >= 4 and len(track_box) >= 4:
        iou = _compute_iou(det_box[:4], track_box[:4])
        iou_dist = 1.0 - iou
    else:
        iou_dist = 1.0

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

    if reid_dist is not None:
        if iou_dist > 0.85:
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

    def update(self, yolo_results, frame: np.ndarray, frame_idx: int
               ) -> list[tuple[int, np.ndarray]]:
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

            emb = self.body_extractor.extract(box, frame)
            if emb is not None:
                self.embedding_cache.set_detection_embedding(i, emb)

        tracked_objects = self.tracker.update(detections=norfair_detections)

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
        return self.embedding_cache.get_avg_embedding(track_id)

    def get_body_embeddings_list(self, track_id: int) -> list[np.ndarray]:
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

    def get_active_ids(self) -> list[int]:
        return [
            obj.id for obj in self.tracker.tracked_objects
            if obj.live_points.any()
        ]