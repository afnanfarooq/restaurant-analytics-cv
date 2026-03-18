"""
vlm_annotator.py (v5 — sole authority)
───────────────────────────────────────
VLM-based staff detection using GPT-5 Nano (OpenAI).

v5: VLM is now the SOLE authority for staff classification.
Everyone defaults to CUSTOMER. Only VLM can promote to STAFF.

Changes from v4:
  - Bootstrap at frame 30 (unchanged)
  - Periodic sweep every ~10 sec (was ~15 sec)
  - Re-check ALL non-staff tracks on sweeps (not just uncertain)
  - Budget increased to 300/hour (was 200)
  - Cooldown reduced to 20 frames (~0.7s, was 30)
  - Tracks pending for 30+ frames trigger a call (was 30 but
    was gated behind behavioral score — now ungated)
"""

import base64
import json
import cv2
import numpy as np
import time
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()
from openai import OpenAI


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

VLM_MODEL = "gpt-5-nano"
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

# Trigger thresholds — aggressive, VLM is the only classifier
PENDING_TRIGGER_FRAMES   = 30     # ~1 sec — classify new tracks quickly
PERIODIC_INTERVAL_FRAMES = 300    # ~10 sec — sweep for new people
BOOTSTRAP_FRAME          = 30     # ~1 sec — first call fires early
MIN_TRACKS_FOR_CALL      = 1
COOLDOWN_FRAMES          = 20     # ~0.7 sec between calls

MAX_CALLS_PER_HOUR       = 300    # Increased from 200 — sole classifier needs more budget

# Re-classification
RECHECK_INTERVAL_FRAMES  = 900    # ~30 sec — re-ask about non-staff tracks
                                   # in case VLM missed someone on first pass

# Headcount validation
HEADCOUNT_BUDGET         = 60     # Separate budget for headcount calls per hour

# Staff photos
STAFF_PHOTOS_DIR         = "staff_photos"
MAX_STAFF_PHOTOS_PER_CALL = 6


HEADCOUNT_SYSTEM_PROMPT = """You are analyzing an overhead restaurant security camera frame.
Each person has a bounding box with a yellow track ID label (e.g. ID:7).

Your job: count how many CUSTOMERS (non-staff) are currently visible in this frame.

RULES:
1. Count anyone SEATED at a table as a customer.
2. Count anyone standing who appears to be a patron (waiting, looking at menu, etc.).
3. Do NOT count staff — people who are serving, behind the counter, or carrying items between tables.
4. Count each visible person only once.
5. If you see people partially occluded or at the edge of frame, still count them if you can tell they're customers.

Respond ONLY with valid JSON:
{"customer_count": <number>, "staff_count": <number>, "notes": "<brief observation>"}"""


SYSTEM_PROMPT_WITH_PHOTOS = """You are analyzing an overhead restaurant security camera frame.
Each person has a bounding box with a yellow track ID label (e.g. ID:7).

Your job: classify each person as STAFF or CUSTOMER.

CRITICAL RULES — read carefully:
1. Anyone SEATED at a table is a CUSTOMER. Period. Staff do not sit at customer tables.
2. Anyone with food/drinks in front of them is a CUSTOMER.
3. Staff are the people who are STANDING and WALKING around, especially:
   - Walking between tables (serving)
   - Standing behind the counter or near the kitchen area
   - Carrying items between areas
4. If someone is seated at a table, they are a CUSTOMER even if wearing dark clothing.
5. When in doubt, classify as CUSTOMER — it's better to miss a staff member than to wrongly exclude a customer from the count.

I have also included reference photos of known staff members. If anyone in the camera frame
matches these reference photos, classify them as STAFF.

Respond ONLY with valid JSON:
{"staff": [list of track ID numbers who are STANDING/WALKING staff], "customers": [list of track ID numbers who are SEATED or clearly customers], "uncertain": [list you cannot determine]}"""


SYSTEM_PROMPT_NO_PHOTOS = """You are analyzing an overhead restaurant security camera frame.
Each person has a bounding box with a yellow track ID label (e.g. ID:7).

CRITICAL RULES:
1. Anyone SEATED at a table is a CUSTOMER. Period.
2. Anyone with food/drinks in front of them is a CUSTOMER.
3. Staff are STANDING and WALKING: serving tables, behind counter, near kitchen.
4. When in doubt, classify as CUSTOMER.

Respond ONLY with valid JSON:
{"staff": [list of STANDING/WALKING staff IDs], "customers": [list of SEATED customer IDs], "uncertain": []}"""


class VLMAnnotator:
    """
    GPT-5 Nano staff detection — sole authority.
    Everyone is CUSTOMER until VLM says STAFF.
    """

    def __init__(self, api_key: str = None, staff_photos_dir: str = STAFF_PHOTOS_DIR):
        key = api_key or OPENAI_API_KEY
        if key:
            self.client = OpenAI(api_key=key)
        else:
            self.client = None
        self._call_count = 0
        self._headcount_count = 0      # Separate counter for headcount calls
        self._last_call_frame = -9999
        self._start_time = time.time()
        self._bootstrap_done = False
        self._asked_ids: dict[str, int] = {}   # track_id → last frame asked
        self._uncertain_ids: set[str] = set()

        # Load staff reference photos
        self._staff_photos_b64: list[tuple[str, str]] = []
        self._load_staff_photos(staff_photos_dir)

    def _load_staff_photos(self, directory: str):
        self._staff_photos_b64 = []
        if not os.path.isdir(directory):
            print(f"[VLM] Staff photos directory not found: {directory}")
            return

        for name in sorted(os.listdir(directory)):
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            path = os.path.join(directory, name)
            try:
                img = cv2.imread(path)
                if img is None:
                    continue
                h, w = img.shape[:2]
                if max(h, w) > 512:
                    scale = 512 / max(h, w)
                    img = cv2.resize(img, (int(w * scale), int(h * scale)))
                _, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                b64 = base64.b64encode(buf).decode('utf-8')
                self._staff_photos_b64.append((name, b64))
            except Exception:
                continue

        print(f"[VLM] Loaded {len(self._staff_photos_b64)} staff reference photos")

    @property
    def has_staff_photos(self) -> bool:
        return len(self._staff_photos_b64) > 0

    @property
    def staff_photo_count(self) -> int:
        return len(self._staff_photos_b64)

    def is_available(self) -> bool:
        return self.client is not None

    def should_call(self, frame_idx: int, pending_tracks: dict[str, int]) -> bool:
        """
        Decide whether to call VLM now.
        pending_tracks: {track_id: total_frames} for all non-staff, non-vlm-classified tracks.
        """
        if not self.is_available():
            return False
        if self._call_count >= MAX_CALLS_PER_HOUR:
            return False
        if frame_idx - self._last_call_frame < COOLDOWN_FRAMES:
            return False

        # Bootstrap — first call fires early
        if not self._bootstrap_done and frame_idx >= BOOTSTRAP_FRAME:
            if len(pending_tracks) >= MIN_TRACKS_FOR_CALL:
                return True

        # Periodic sweep — re-check everyone
        if frame_idx % PERIODIC_INTERVAL_FRAMES < 2:
            return True   # Always call on sweep, even if all tracks were asked before

        # New track that hasn't been asked yet
        for tid, total_frames in pending_tracks.items():
            if total_frames >= PENDING_TRIGGER_FRAMES and tid not in self._asked_ids:
                return True

        # Re-ask uncertain tracks
        for tid in self._uncertain_ids:
            if tid in pending_tracks and pending_tracks[tid] >= PENDING_TRIGGER_FRAMES * 3:
                return True

        # Re-check tracks that were asked a long time ago (might have changed behavior)
        for tid, total_frames in pending_tracks.items():
            if tid in self._asked_ids:
                frames_since_asked = frame_idx - self._asked_ids[tid]
                if frames_since_asked >= RECHECK_INTERVAL_FRAMES:
                    return True

        return False

    def annotate_frame(self, frame: np.ndarray,
                        track_boxes: list[tuple[str, np.ndarray]]) -> np.ndarray:
        annotated = frame.copy()
        for str_id, box in track_boxes:
            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 255), 3)
            label = f"ID:{str_id}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
            cv2.rectangle(annotated, (x1, max(y1 - th - 12, 0)),
                          (x1 + tw + 8, max(y1 - 2, 0)), (0, 255, 255), -1)
            cv2.putText(annotated, label, (x1 + 4, max(y1 - 6, 16)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        return annotated

    def frame_to_base64(self, frame: np.ndarray, max_size: int = 800) -> str:
        h, w = frame.shape[:2]
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(buf).decode('utf-8')

    def call(self, frame: np.ndarray,
             track_boxes: list[tuple[str, np.ndarray]],
             frame_idx: int) -> dict:
        if not self.is_available():
            return {}

        annotated = self.annotate_frame(frame, track_boxes)
        img_b64 = self.frame_to_base64(annotated)
        id_list = ", ".join(f"ID:{tid}" for tid, _ in track_boxes)

        content_parts = []
        system_prompt = SYSTEM_PROMPT_WITH_PHOTOS if self.has_staff_photos else SYSTEM_PROMPT_NO_PHOTOS

        content_parts.append({
            "type": "text",
            "text": (
                f"Here is the overhead camera frame. "
                f"People visible: {id_list}. "
                f"Remember: anyone SEATED at a table = CUSTOMER. "
                f"Only people STANDING and WALKING are potential staff. "
                f"When in doubt, say CUSTOMER. "
                f"Reply with JSON only."
            ),
        })
        content_parts.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{img_b64}",
                "detail": "high",
            },
        })

        # Include staff reference photos if available
        if self.has_staff_photos:
            photos_to_send = self._staff_photos_b64[:MAX_STAFF_PHOTOS_PER_CALL]
            content_parts.append({
                "type": "text",
                "text": f"Reference photos of known staff members ({len(photos_to_send)} photos):",
            })
            for name, b64 in photos_to_send:
                content_parts.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{b64}",
                        "detail": "low",
                    },
                })

        try:
            response = self.client.chat.completions.create(
                model=VLM_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": content_parts},
                ],
            )

            raw_content = response.choices[0].message.content
            content = raw_content.strip() if raw_content else ""

            print(f"\n{'='*50}")
            print(f"[VLM] Frame {frame_idx} | Tracks: {id_list}")
            print(f"[VLM] Mode: {'staff photos' if self.has_staff_photos else 'no photos'}")
            print(f"[VLM] Response: '{content}'")
            print(f"[VLM] Finish: {response.choices[0].finish_reason}")
            print(f"[VLM] Call #{self._call_count + 1} "
                  f"({self.calls_remaining - 1} remaining)")
            print(f"{'='*50}\n")

            if not content:
                print("[VLM] Empty response")
                self._call_count += 1
                self._last_call_frame = frame_idx
                return {}

            # Strip markdown fences and extract JSON
            if content.startswith("```"):
                content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

            json_str = content
            start = content.find("{")
            end = content.rfind("}")
            if start != -1 and end != -1 and end > start:
                json_str = content[start:end + 1]

            result = json.loads(json_str)

            staff = [str(x) for x in result.get("staff", [])]
            customers = [str(x) for x in result.get("customers", [])]
            uncertain = [str(x) for x in result.get("uncertain", [])]

            self._call_count += 1
            self._last_call_frame = frame_idx
            if not self._bootstrap_done:
                self._bootstrap_done = True

            # Track which IDs have been asked and WHEN
            for tid, _ in track_boxes:
                self._asked_ids[tid] = frame_idx

            # Track uncertain IDs for re-asking later
            for uid in uncertain:
                self._uncertain_ids.add(uid)
            for sid in staff:
                self._uncertain_ids.discard(sid)
            for cid in customers:
                self._uncertain_ids.discard(cid)

            return {
                "staff": staff,
                "customers": customers,
                "uncertain": uncertain,
            }

        except json.JSONDecodeError:
            print(f"[VLM] JSON parse error. Raw: '{content}'")
            self._call_count += 1
            self._last_call_frame = frame_idx
            return {}
        except Exception as e:
            print(f"[VLM] API error: {e}")
            self._call_count += 1
            self._last_call_frame = frame_idx
            return {}

    def headcount(self, frame: np.ndarray,
                  track_boxes: list[tuple[str, np.ndarray]],
                  frame_idx: int) -> dict | None:
        """
        Ask VLM to count customers visible in the frame.
        Uses a separate budget from staff classification calls.
        Returns {"customer_count": N, "staff_count": N, "notes": "..."} or None.
        """
        if not self.is_available():
            return None
        if self._headcount_count >= HEADCOUNT_BUDGET:
            return None

        # Annotate frame with boxes so VLM can see who's tracked
        annotated = self.annotate_frame(frame, track_boxes)
        img_b64 = self.frame_to_base64(annotated)
        id_list = ", ".join(f"ID:{tid}" for tid, _ in track_boxes)

        content_parts = [
            {
                "type": "text",
                "text": (
                    f"Here is the camera frame. "
                    f"Tracked people: {id_list}. "
                    f"Count how many CUSTOMERS (non-staff) you see. "
                    f"Include anyone visible even if not tracked. "
                    f"Reply with JSON only."
                ),
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{img_b64}",
                    "detail": "high",
                },
            },
        ]

        try:
            response = self.client.chat.completions.create(
                model=VLM_MODEL,
                messages=[
                    {"role": "system", "content": HEADCOUNT_SYSTEM_PROMPT},
                    {"role": "user", "content": content_parts},
                ],
            )

            raw_content = response.choices[0].message.content
            content = raw_content.strip() if raw_content else ""

            print(f"\n{'='*50}")
            print(f"[VLM-HEADCOUNT] Frame {frame_idx}")
            print(f"[VLM-HEADCOUNT] Tracked: {id_list}")
            print(f"[VLM-HEADCOUNT] Response: '{content}'")
            print(f"[VLM-HEADCOUNT] Call #{self._headcount_count + 1}"
                  f"/{HEADCOUNT_BUDGET}")
            print(f"{'='*50}\n")

            if not content:
                self._headcount_count += 1
                return None

            # Strip markdown fences
            if content.startswith("```"):
                content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

            start = content.find("{")
            end = content.rfind("}")
            if start != -1 and end != -1 and end > start:
                content = content[start:end + 1]

            result = json.loads(content)
            self._headcount_count += 1

            return {
                "customer_count": int(result.get("customer_count", 0)),
                "staff_count": int(result.get("staff_count", 0)),
                "notes": str(result.get("notes", "")),
            }

        except json.JSONDecodeError:
            print(f"[VLM-HEADCOUNT] JSON parse error: '{content}'")
            self._headcount_count += 1
            return None
        except Exception as e:
            print(f"[VLM-HEADCOUNT] API error: {e}")
            self._headcount_count += 1
            return None

    @property
    def calls_made(self) -> int:
        return self._call_count

    @property
    def headcount_calls_made(self) -> int:
        return self._headcount_count

    @property
    def calls_remaining(self) -> int:
        return max(0, MAX_CALLS_PER_HOUR - self._call_count)