"""
Kitchen PPE Violation Detector using YOLO-World + YOLOv8
=========================================================

Kitchen Rules:
1. All staff must wear complete uniform while in the kitchen.
2. No staff/unauthorized persons allowed without a hairnet.
3. Staff with beards must wear a face mask.

Approach:
- YOLO-World (open-vocabulary) detects: person, hairnet, face mask, beard,
  apron, gloves, chef hat, cap, uniform
- YOLOv8-face (optional) for better face/beard detection
- Logic layer checks rule compliance per-person

Requirements:
    pip install ultralytics opencv-python-headless numpy

Usage:
    python kitchen_ppe_detector.py --source kitchen_cam_frame_750.jpg
    python kitchen_ppe_detector.py --source kitchen_video.mp4
    python kitchen_ppe_detector.py --source 0  # webcam / RTSP stream
"""

import argparse
import cv2
import numpy as np
import json
import csv
import os
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO


# ──────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────

# YOLO-World text prompts — these are the objects we want to detect
# Tune these prompts based on your actual kitchen environment
DETECTION_CLASSES = [
    "person",
    "hairnet",
    "hair net",
    "chef hat",
    "cap",
    "head covering",
    "face mask",
    "surgical mask",
    "beard",
    "facial hair",
    "apron",
    "kitchen uniform",
    "gloves",
    "rubber gloves",
]

# Map raw detections to normalized categories
CLASS_MAPPING = {
    "person":           "person",
    "hairnet":          "hairnet",
    "hair net":         "hairnet",
    "chef hat":         "hairnet",      # counts as head covering
    "cap":              "hairnet",      # counts as head covering
    "head covering":    "hairnet",
    "face mask":        "face_mask",
    "surgical mask":    "face_mask",
    "beard":            "beard",
    "facial hair":      "beard",
    "apron":            "apron",
    "kitchen uniform":  "uniform",
    "gloves":           "gloves",
    "rubber gloves":    "gloves",
}

# Confidence thresholds (tune per class)
CONFIDENCE_THRESHOLDS = {
    "person":    0.35,
    "hairnet":   0.25,   # lower threshold — hairnets are hard to detect
    "face_mask": 0.30,
    "beard":     0.25,
    "apron":     0.30,
    "uniform":   0.30,
    "gloves":    0.30,
}

# Violation colors (BGR for OpenCV)
COLOR_OK       = (0, 200, 0)      # green
COLOR_VIOLATION = (0, 0, 255)     # red
COLOR_WARNING  = (0, 165, 255)    # orange
COLOR_PERSON   = (255, 200, 0)    # cyan
COLOR_TEXT_BG  = (0, 0, 0)        # black


# ──────────────────────────────────────────────
# CORE DETECTOR CLASS
# ──────────────────────────────────────────────

class KitchenPPEDetector:
    """
    Detects PPE violations in kitchen environments using YOLO-World
    for open-vocabulary object detection.
    """

    def __init__(self, model_size="l", device="cpu", conf=0.25, iou=0.45):
        """
        Args:
            model_size: YOLO-World model size — 's', 'm', 'l', 'x'
                        Larger = more accurate but slower
            device: 'cpu' or 'cuda' or 'cuda:0'
            conf: base confidence threshold
            iou: IoU threshold for NMS
        """
        self.device = device
        self.conf = conf
        self.iou = iou

        # Load YOLO-World model
        print(f"[INFO] Loading YOLO-World-{model_size} model...")
        self.model = YOLO(f"yolov8{model_size}-worldv2.pt")

        # Set custom text prompts for open-vocabulary detection
        self.model.set_classes(DETECTION_CLASSES)
        print(f"[INFO] Detection classes set: {DETECTION_CLASSES}")

        # Violation log
        self.violation_log = []

    def detect(self, frame):
        """
        Run detection on a single frame.

        Returns:
            detections: list of dicts with keys:
                {class_name, normalized_class, confidence, bbox_xyxy}
        """
        results = self.model.predict(
            frame,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )

        detections = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                cls_name = self.model.names[cls_id]
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].cpu().numpy().astype(int)

                normalized = CLASS_MAPPING.get(cls_name, cls_name)

                # Apply per-class confidence threshold
                min_conf = CONFIDENCE_THRESHOLDS.get(normalized, self.conf)
                if conf < min_conf:
                    continue

                detections.append({
                    "class_name": cls_name,
                    "normalized_class": normalized,
                    "confidence": round(conf, 3),
                    "bbox_xyxy": xyxy.tolist(),
                })

        return detections

    def associate_ppe_to_persons(self, detections, frame_shape):
        """
        Associate PPE items (hairnet, mask, etc.) with detected persons
        using spatial overlap / proximity.

        Returns:
            persons: list of dicts, each with:
                {bbox, ppe_items: {hairnet: bool, face_mask: bool, beard: bool, ...}, violations: [...]}
        """
        h, w = frame_shape[:2]

        # Separate persons from PPE items
        persons = [d for d in detections if d["normalized_class"] == "person"]
        ppe_items = [d for d in detections if d["normalized_class"] != "person"]

        person_records = []
        for p in persons:
            px1, py1, px2, py2 = p["bbox_xyxy"]
            p_w = px2 - px1
            p_h = py2 - py1

            # Define head region (top 35% of person bbox) for hairnet/mask
            head_region = {
                "x1": px1,
                "y1": py1,
                "x2": px2,
                "y2": int(py1 + p_h * 0.35),
            }

            # Define upper body region (top 60%) for apron/uniform
            upper_body = {
                "x1": px1,
                "y1": py1,
                "x2": px2,
                "y2": int(py1 + p_h * 0.60),
            }

            # Define hand region (lower 50%, wider) for gloves
            hand_region = {
                "x1": max(0, px1 - int(p_w * 0.1)),
                "y1": int(py1 + p_h * 0.50),
                "x2": min(w, px2 + int(p_w * 0.1)),
                "y2": py2,
            }

            record = {
                "bbox": p["bbox_xyxy"],
                "confidence": p["confidence"],
                "head_region": head_region,
                "ppe_detected": {
                    "hairnet":   False,
                    "face_mask": False,
                    "beard":     False,
                    "apron":     False,
                    "uniform":   False,
                    "gloves":    False,
                },
                "ppe_confidences": {},
                "violations": [],
            }

            # Check each PPE item against this person's regions
            for item in ppe_items:
                ix1, iy1, ix2, iy2 = item["bbox_xyxy"]
                item_class = item["normalized_class"]
                item_center = ((ix1 + ix2) / 2, (iy1 + iy2) / 2)

                # Choose the correct region based on item type
                if item_class in ("hairnet", "face_mask", "beard"):
                    region = head_region
                elif item_class in ("apron", "uniform"):
                    region = upper_body
                elif item_class == "gloves":
                    region = hand_region
                else:
                    region = {"x1": px1, "y1": py1, "x2": px2, "y2": py2}

                # Check if PPE item center is within the person's relevant region
                if (region["x1"] <= item_center[0] <= region["x2"] and
                    region["y1"] <= item_center[1] <= region["y2"]):
                    record["ppe_detected"][item_class] = True
                    record["ppe_confidences"][item_class] = item["confidence"]

            person_records.append(record)

        return person_records

    def check_violations(self, person_records):
        """
        Apply kitchen rules to each person record.

        Rules:
        1. All staff must wear complete uniform in kitchen.
        2. No one allowed without a hairnet.
        3. Staff with beards must wear a face mask.
        """
        for person in person_records:
            ppe = person["ppe_detected"]
            violations = []

            # RULE 2: Hairnet is mandatory for everyone
            if not ppe["hairnet"]:
                violations.append({
                    "rule": 2,
                    "severity": "HIGH",
                    "message": "NO HAIRNET — hairnet required in kitchen",
                })

            # RULE 3: Beard detected → face mask required
            if ppe["beard"] and not ppe["face_mask"]:
                violations.append({
                    "rule": 3,
                    "severity": "HIGH",
                    "message": "BEARD WITHOUT MASK — bearded staff must wear face mask",
                })

            # RULE 1: Complete uniform check (apron/uniform)
            if not ppe["apron"] and not ppe["uniform"]:
                violations.append({
                    "rule": 1,
                    "severity": "MEDIUM",
                    "message": "INCOMPLETE UNIFORM — apron/uniform not detected",
                })

            # Optional: gloves check (uncomment if needed)
            # if not ppe["gloves"]:
            #     violations.append({
            #         "rule": 1,
            #         "severity": "LOW",
            #         "message": "NO GLOVES — gloves recommended for food handling",
            #     })

            person["violations"] = violations

        return person_records

    def annotate_frame(self, frame, person_records, detections):
        """
        Draw bounding boxes, labels, and violation alerts on the frame.
        """
        annotated = frame.copy()

        # Draw all PPE item detections (small boxes)
        for det in detections:
            if det["normalized_class"] == "person":
                continue
            x1, y1, x2, y2 = det["bbox_xyxy"]
            color = COLOR_OK
            label = f"{det['class_name']} {det['confidence']:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            self._put_label(annotated, label, x1, y1 - 5, color)

        # Draw person boxes with violation status
        for i, person in enumerate(person_records):
            x1, y1, x2, y2 = person["bbox"]
            has_violations = len(person["violations"]) > 0

            # Person bbox color
            box_color = COLOR_VIOLATION if has_violations else COLOR_OK
            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 3)

            # Status label
            if has_violations:
                status = f"PERSON {i+1}: {len(person['violations'])} VIOLATION(S)"
                self._put_label(annotated, status, x1, y1 - 10, COLOR_VIOLATION)

                # List violations below person box
                for j, v in enumerate(person["violations"]):
                    vy = y2 + 20 + j * 22
                    sev_color = COLOR_VIOLATION if v["severity"] == "HIGH" else COLOR_WARNING
                    self._put_label(annotated, v["message"], x1, vy, sev_color)
            else:
                status = f"PERSON {i+1}: COMPLIANT"
                self._put_label(annotated, status, x1, y1 - 10, COLOR_OK)

            # Show detected PPE items
            ppe_str = " | ".join(
                f"{k}:{'YES' if v else 'NO'}"
                for k, v in person["ppe_detected"].items()
                if k != "uniform"  # skip uniform for cleaner display
            )
            self._put_label(annotated, ppe_str, x1, y2 + 5 + len(person["violations"]) * 22, (200, 200, 200))

        # Top-left summary banner
        total_persons = len(person_records)
        total_violations = sum(len(p["violations"]) for p in person_records)
        banner_color = COLOR_VIOLATION if total_violations > 0 else COLOR_OK
        banner_text = f"PERSONS: {total_persons} | VIOLATIONS: {total_violations}"
        cv2.rectangle(annotated, (5, 5), (400, 40), banner_color, -1)
        cv2.putText(annotated, banner_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        return annotated

    def _put_label(self, img, text, x, y, color):
        """Draw text with background."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.5
        thickness = 1
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y + 4), COLOR_TEXT_BG, -1)
        cv2.putText(img, text, (x + 2, y), font, scale, color, thickness)

    def process_frame(self, frame, frame_id=0, timestamp=None):
        """
        Full pipeline: detect → associate → check violations → annotate.

        Returns:
            annotated_frame, person_records
        """
        # Step 1: Detect all objects
        detections = self.detect(frame)

        # Step 2: Associate PPE items to persons
        person_records = self.associate_ppe_to_persons(detections, frame.shape)

        # Step 3: Check violations
        person_records = self.check_violations(person_records)

        # Step 4: Annotate
        annotated = self.annotate_frame(frame, person_records, detections)

        # Step 5: Log violations
        for i, person in enumerate(person_records):
            if person["violations"]:
                self.violation_log.append({
                    "frame_id": frame_id,
                    "timestamp": timestamp or datetime.now().isoformat(),
                    "person_index": i,
                    "person_bbox": person["bbox"],
                    "ppe_detected": person["ppe_detected"],
                    "violations": [v["message"] for v in person["violations"]],
                    "severity": max(v["severity"] for v in person["violations"]),
                })

        return annotated, person_records

    def export_violations(self, output_dir="output"):
        """Export violation log as JSON and CSV."""
        os.makedirs(output_dir, exist_ok=True)

        # JSON
        json_path = os.path.join(output_dir, "violations.json")
        with open(json_path, "w") as f:
            json.dump(self.violation_log, f, indent=2)
        print(f"[INFO] Violations JSON saved to {json_path}")

        # CSV
        csv_path = os.path.join(output_dir, "violations.csv")
        if self.violation_log:
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.violation_log[0].keys())
                writer.writeheader()
                writer.writerows(self.violation_log)
            print(f"[INFO] Violations CSV saved to {csv_path}")

        return json_path, csv_path


# ──────────────────────────────────────────────
# ALTERNATIVE: YOLOe CUSTOM-TRAINED APPROACH
# ──────────────────────────────────────────────

class KitchenPPEDetectorYOLOe:
    """
    Alternative approach using a fine-tuned YOLOv8/YOLOe model
    trained on a custom kitchen PPE dataset.

    Use this if YOLO-World's zero-shot performance isn't good enough
    for your specific environment.

    Training steps:
    1. Collect & label data (Roboflow / CVAT / Label Studio)
    2. Classes: person, hairnet, no_hairnet, face_mask, beard,
                beard_no_mask, apron, gloves
    3. Train: yolo detect train data=kitchen_ppe.yaml model=yolov8l.pt epochs=100
    4. Use the best.pt weights here
    """

    def __init__(self, weights_path, device="cpu", conf=0.30, iou=0.45):
        print(f"[INFO] Loading custom YOLOe model from {weights_path}...")
        self.model = YOLO(weights_path)
        self.device = device
        self.conf = conf
        self.iou = iou

    def detect(self, frame):
        results = self.model.predict(
            frame, conf=self.conf, iou=self.iou,
            device=self.device, verbose=False,
        )
        detections = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                detections.append({
                    "class_name": self.model.names[cls_id],
                    "confidence": round(float(box.conf[0]), 3),
                    "bbox_xyxy": box.xyxy[0].cpu().numpy().astype(int).tolist(),
                })
        return detections


# ──────────────────────────────────────────────
# TRAINING SCRIPT (for custom YOLOe approach)
# ──────────────────────────────────────────────

TRAINING_YAML_TEMPLATE = """
# kitchen_ppe.yaml — save this alongside your dataset
# Dataset structure:
#   kitchen_ppe/
#   ├── images/
#   │   ├── train/
#   │   └── val/
#   └── labels/
#       ├── train/
#       └── val/

path: ./kitchen_ppe
train: images/train
val: images/val

names:
  0: person
  1: hairnet
  2: no_hairnet
  3: face_mask
  4: beard
  5: beard_no_mask
  6: apron
  7: gloves

# To train:
# yolo detect train data=kitchen_ppe.yaml model=yolov8l.pt epochs=100 imgsz=640 batch=16 device=0
# yolo detect train data=kitchen_ppe.yaml model=yolov8x-worldv2.pt epochs=50 imgsz=640  # YOLOe/YOLO-World fine-tune
"""


# ──────────────────────────────────────────────
# MAIN — CLI entry point
# ──────────────────────────────────────────────

def process_image(detector, image_path, output_dir="output"):
    """Process a single image."""
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"[ERROR] Could not read image: {image_path}")
        return

    annotated, persons = detector.process_frame(frame, frame_id=0, timestamp=str(Path(image_path).stem))

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"annotated_{Path(image_path).name}")
    cv2.imwrite(out_path, annotated)
    print(f"[INFO] Annotated image saved to {out_path}")

    # Print summary
    for i, p in enumerate(persons):
        status = "VIOLATION" if p["violations"] else "OK"
        print(f"  Person {i+1}: {status}")
        for k, v in p["ppe_detected"].items():
            print(f"    {k}: {'detected' if v else 'NOT detected'}")
        for v in p["violations"]:
            print(f"    ⚠  [{v['severity']}] {v['message']}")


def process_video(detector, source, output_dir="output", skip_frames=2, show=False):
    """
    Process video file or RTSP/webcam stream.

    Args:
        source: video path, RTSP URL, or 0 for webcam
        skip_frames: process every Nth frame (for speed)
        show: display live inference window
    """
    cap = cv2.VideoCapture(source if not str(source).isdigit() else int(source))
    if not cap.isOpened():
        print(f"[ERROR] Could not open video source: {source}")
        return

    os.makedirs(output_dir, exist_ok=True)

    # Output video writer
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_path = os.path.join(output_dir, "annotated_output.mp4")
    writer = cv2.VideoWriter(out_path, fourcc, fps / skip_frames, (w, h))

    # For live display, scale down if frame is too large
    display_scale = 1.0
    if show:
        max_display_w = 1280
        if w > max_display_w:
            display_scale = max_display_w / w
        cv2.namedWindow("Kitchen PPE Monitor", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Kitchen PPE Monitor", int(w * display_scale), int(h * display_scale))

    frame_id = 0
    processed = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    print(f"[INFO] Processing video... (skip_frames={skip_frames}, show={show})")
    if show:
        print("[INFO] Press 'q' to quit, SPACE to pause/resume, 's' to save screenshot")

    paused = False

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break
        else:
            # While paused, just wait for key
            key = cv2.waitKey(30) & 0xFF
            if key == ord(' '):
                paused = False
            elif key == ord('q'):
                break
            continue

        if frame_id % skip_frames == 0:
            timestamp = f"{frame_id / fps:.2f}s"
            annotated, persons = detector.process_frame(frame, frame_id, timestamp)
            writer.write(annotated)
            processed += 1

            # Live violations count
            violations = sum(len(p["violations"]) for p in persons)
            if violations > 0:
                print(f"  Frame {frame_id} ({timestamp}): {violations} violation(s)")

            # Live display
            if show:
                # Add FPS and progress info to display
                progress = f"Frame {frame_id}/{total_frames}" if total_frames else f"Frame {frame_id}"
                cv2.putText(annotated, progress, (w - 300, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                cv2.imshow("Kitchen PPE Monitor", annotated)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("[INFO] Quit by user.")
                    break
                elif key == ord(' '):
                    paused = True
                elif key == ord('s'):
                    ss_path = os.path.join(output_dir, f"screenshot_{frame_id}.jpg")
                    cv2.imwrite(ss_path, annotated)
                    print(f"[INFO] Screenshot saved: {ss_path}")

        frame_id += 1

    cap.release()
    writer.release()
    if show:
        cv2.destroyAllWindows()
    print(f"[INFO] Processed {processed} frames. Output: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Kitchen PPE Violation Detector")
    parser.add_argument("--source", required=True,
                        help="Image path, video path, RTSP URL, or 0 for webcam")
    parser.add_argument("--model-size", default="l", choices=["s", "m", "l", "x"],
                        help="YOLO-World model size (default: l)")
    parser.add_argument("--device", default="cpu",
                        help="Inference device: cpu or cuda")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Base confidence threshold")
    parser.add_argument("--output", default="output",
                        help="Output directory")
    parser.add_argument("--skip-frames", type=int, default=2,
                        help="Process every Nth frame for video")
    parser.add_argument("--show", action="store_true",
                        help="Show live inference window (press q=quit, SPACE=pause, s=screenshot)")
    parser.add_argument("--custom-weights", default=None,
                        help="Path to custom-trained YOLOe weights (best.pt)")

    args = parser.parse_args()

    # Initialize detector
    if args.custom_weights:
        detector = KitchenPPEDetectorYOLOe(
            weights_path=args.custom_weights,
            device=args.device,
            conf=args.conf,
        )
        # Note: custom model needs its own violation logic — see KitchenPPEDetector
        print("[WARN] Custom weights mode — using basic detection only.")
        print("       Integrate violation logic based on your label scheme.")
    else:
        detector = KitchenPPEDetector(
            model_size=args.model_size,
            device=args.device,
            conf=args.conf,
        )

    source = args.source

    # Determine if source is image or video
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    if Path(source).suffix.lower() in image_exts:
        process_image(detector, source, args.output)
    else:
        process_video(detector, source, args.output, args.skip_frames, args.show)

    # Export violation report
    detector.export_violations(args.output)
    print(f"\n[DONE] Total violations logged: {len(detector.violation_log)}")


if __name__ == "__main__":
    main()