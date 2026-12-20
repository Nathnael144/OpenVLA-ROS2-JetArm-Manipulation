#!/usr/bin/env python3
# encoding: utf-8
"""
fruit_llm_pick_place_node.py
============================
Fruit-specific VLM pick-and-place node.

This node upgrades the fruit workflow from color matching to actual
vision-language detection of:
  - banana
  - apple
  - strawberry

Pipeline:
  1. Speech is parsed by the local LLM into {object, place}
  2. A vision-language model is asked to locate the named fruit in the image
  3. Pixel coordinates are projected into world coordinates
  4. The inherited JetArm pick-and-place motion executes the task

Fallback:
  If the VLM fails to find a fruit, the node can still try a color-based
  fallback using the fruit's typical color. This keeps the system usable
  while we improve the detector.
"""

import base64
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

import cv2
import numpy as np
import rclpy
import torch
from rclpy.executors import MultiThreadedExecutor
from std_msgs.msg import String

from llm_arm_bridge.vlm_pick_place_node import (
    LLM_MODEL,
    OLLAMA_URL,
    PLACE_POSITIONS,
    VLM_MODEL,
    VlmPickPlaceNode,
)

sys.path.insert(0, '/home/jetson/Documents/ros2_ws/src/app')
try:
    from app.yolov8_onnx import YOLOV8ONNX
    YOLO_AVAILABLE = True
except Exception:
    YOLO_AVAILABLE = False

try:
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    OWL_AVAILABLE = True
except Exception:
    OWL_AVAILABLE = False


SUPPORTED_FRUITS = ('banana', 'apple', 'strawberry')
FRUIT_COLOR_FALLBACK = {
    'banana': 'yellow',
    'apple': 'red',
    'strawberry': 'red',
}
OWL_SINGLE_SHOT_FRUITS = {'banana', 'apple'}
YOLO_MODEL_PATH = os.environ.get('FRUIT_YOLO_MODEL', '/home/jetson/Documents/ros2_ws/best_fixed.onnx')
YOLO_MODEL_CLASSES = tuple(
    part.strip() for part in os.environ.get(
        'FRUIT_YOLO_CLASSES',
        'fresh strawberry,fresh tomato,rotten strawberry,rotten tomato',
    ).split(',') if part.strip()
)
YOLO_MODEL_LABEL_MAP = {
    'fresh strawberry': 'strawberry',
    'rotten strawberry': 'strawberry',
    'strawberry': 'strawberry',
    'banana': 'banana',
    'apple': 'apple',
}
OWL_MODEL_PATH = os.environ.get(
    'FRUIT_OWL_MODEL',
    '/home/jetson/Documents/ros2_ws/models/owlv2-base-patch16-ensemble',
)

FRUIT_SPEECH_PROMPT = """You are a robot arm controller for fruit picking.

Output ONLY valid JSON. No explanation, no extra text.

Format:
{"object": "<banana|apple|strawberry|null>", "place": "<left|center|right|null>"}

Special commands:
- {"action": "home"}         — "go home", "stop", "reset", "return"
- {"action": "open_gripper"} — "open", "open gripper", "release"
- {"action": "close_gripper"}— "close", "close gripper", "grip"

OBJECT rules:
- banana: "banana", "bananas"
- apple: "apple", "apples"
- strawberry: "strawberry", "strawberries", "berry"

PLACE rules:
- left: "left", "left side", "on the left"
- center: "center", "centre", "middle"
- right: "right", "right side", "on the right"

Examples:
"pick up the banana"                         -> {"object": "banana", "place": null}
"grab the apple and place it on the left"   -> {"object": "apple", "place": "left"}
"move the strawberry to the center"         -> {"object": "strawberry", "place": "center"}
"go home"                                   -> {"action": "home"}
"""

FRUIT_DETECT_PROMPT = """Look at this image. Find the {fruit}.

If a {fruit} is visible, respond with ONLY this exact JSON:
{{"found": true, "x": <center_x>, "y": <center_y>}}

Use the center of the visible {fruit}. The image size is {width}x{height}.
Return pixel coordinates as integers. If the model prefers normalized
coordinates from 0 to 1, that is also acceptable.

If no {fruit} is visible, respond with ONLY:
{{"found": false}}
"""

_FRUIT_RE = re.compile(r'\b(banana|bananas|apple|apples|strawberry|strawberries|berry|berries)\b', re.IGNORECASE)
_PLACE_RE = re.compile(r'\b(left|right|center|centre|middle)\b', re.IGNORECASE)
_HOME_RE = re.compile(r'\b(home|stop|reset|return|park|base)\b', re.IGNORECASE)
_OPEN_RE = re.compile(r'\b(open|release|let go)\b', re.IGNORECASE)
_CLOSE_RE = re.compile(r'\b(close|grip|clamp|hold)\b', re.IGNORECASE)

_FRUIT_MAP = {
    'banana': 'banana',
    'bananas': 'banana',
    'apple': 'apple',
    'apples': 'apple',
    'strawberry': 'strawberry',
    'strawberries': 'strawberry',
    'berry': 'strawberry',
    'berries': 'strawberry',
}
_PLACE_MAP = {
    'left': 'left',
    'right': 'right',
    'center': 'center',
    'centre': 'center',
    'middle': 'center',
}


def _parse_fruit_regex(text: str) -> dict:
    t = text.lower()
    if _HOME_RE.search(t):
        return {'action': 'home'}
    if _OPEN_RE.search(t) and 'gripper' in t:
        return {'action': 'open_gripper'}
    if _CLOSE_RE.search(t) and 'gripper' in t:
        return {'action': 'close_gripper'}
    fm = _FRUIT_RE.search(t)
    pm = _PLACE_RE.search(t)
    fruit = _FRUIT_MAP.get(fm.group(1).lower()) if fm else None
    place = _PLACE_MAP.get(pm.group(1).lower()) if pm else None
    if fruit or place:
        return {'object': fruit, 'place': place}
    return {}


def _parse_fruit_with_llm(user_text: str) -> dict:
    regex_result = _parse_fruit_regex(user_text)

    payload = json.dumps({
        'model': LLM_MODEL,
        'prompt': user_text,
        'system': FRUIT_SPEECH_PROMPT,
        'stream': False,
        'options': {'temperature': 0.0, 'num_predict': 80},
    }).encode()

    llm_result = {}
    for attempt in range(2):
        try:
            req = urllib.request.Request(
                OLLAMA_URL,
                data=payload,
                headers={'Content-Type': 'application/json'},
                method='POST')
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read())
            raw = body.get('response', '').strip()
            start = raw.find('{')
            end = raw.rfind('}')
            if start != -1 and end != -1:
                parsed = json.loads(raw[start:end + 1])
                fruit = parsed.get('object')
                place = parsed.get('place')
                action = parsed.get('action')
                if action or (fruit in (*SUPPORTED_FRUITS, None) and place in ('left', 'center', 'right', None)):
                    llm_result = parsed
                    break
        except Exception as exc:
            print(f'[Fruit LLM] Attempt {attempt + 1} error: {exc}')

    merged = {**regex_result, **llm_result}
    if merged.get('action'):
        return {'action': merged['action']}
    fruit = llm_result.get('object') or regex_result.get('object')
    place = llm_result.get('place') or regex_result.get('place')
    if fruit or place:
        return {'object': fruit, 'place': place}
    return {}


def _vlm_detect_fruit(bgr: np.ndarray, fruit: str):
    h, w = bgr.shape[:2]
    _, jpeg = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
    b64 = base64.b64encode(jpeg.tobytes()).decode('utf-8')

    payload = json.dumps({
        'model': VLM_MODEL,
        'prompt': FRUIT_DETECT_PROMPT.format(fruit=fruit, width=w, height=h),
        'images': [b64],
        'stream': False,
        'options': {'temperature': 0.0, 'num_predict': 80},
    }).encode()

    try:
        req = urllib.request.Request(
            OLLAMA_URL,
            data=payload,
            headers={'Content-Type': 'application/json'},
            method='POST')
        with urllib.request.urlopen(req, timeout=180) as resp:
            body = json.loads(resp.read())
        raw = body.get('response', '').strip()
        print(f'[Fruit VLM detect] raw response: {raw!r}')
        start = raw.find('{')
        end = raw.rfind('}')
        if start == -1 or end == -1:
            return None
        result = json.loads(raw[start:end + 1])
        if result.get('found') is False:
            return None
        rx = result.get('x', 0)
        ry = result.get('y', 0)
        if isinstance(rx, float) and isinstance(ry, float) and rx <= 1.5 and ry <= 1.5:
            cx = int(rx * w)
            cy = int(ry * h)
        else:
            cx = int(rx)
            cy = int(ry)
        if 0 < cx < w and 0 < cy < h:
            return (cx, cy)
    except Exception as exc:
        print(f'[Fruit VLM detect] error: {exc}')
    return None


def _speak(text: str):
    """Speak short status text via espeak-ng without blocking the node."""
    try:
        subprocess.Popen(
            ['espeak-ng', '-v', 'en', '-s', '140', '-p', '50', text],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass


class FruitLlmPickPlaceNode(VlmPickPlaceNode):
    """Fruit-focused VLM node using actual fruit names for grounding."""

    def __init__(self):
        super().__init__()
        self._owl_processor = None
        self._owl_model = None
        self._yolo_detector = None
        self._yolo_supported_fruits = set()
        self._last_detector_used = 'none'
        self._init_owl_detector()
        self._init_yolo_detector()
        self.get_logger().info('[FruitVLM] I am ready. Waiting for your command.')
        _speak('I am ready. Please say the command.')

    def _init_owl_detector(self):
        if not OWL_AVAILABLE:
            self.get_logger().warn('[FruitOWL] OWLv2 backend unavailable; using YOLO/VLM')
            return
        if not os.path.exists(OWL_MODEL_PATH):
            self.get_logger().warn(f'[FruitOWL] Model not found: {OWL_MODEL_PATH} — using YOLO/VLM')
            return
        try:
            self._owl_processor = Owlv2Processor.from_pretrained(OWL_MODEL_PATH)
            self._owl_model = Owlv2ForObjectDetection.from_pretrained(OWL_MODEL_PATH)
            self._owl_model.eval()
            self.get_logger().info(f'[FruitOWL] Loaded OWLv2 detector from {OWL_MODEL_PATH}')
        except Exception as exc:
            self._owl_processor = None
            self._owl_model = None
            self.get_logger().warn(f'[FruitOWL] Failed to load OWLv2: {exc} — using YOLO/VLM')

    def _init_yolo_detector(self):
        if not YOLO_AVAILABLE:
            self.get_logger().warn('[FruitYOLO] YOLO backend unavailable; using VLM only')
            return
        if not os.path.exists(YOLO_MODEL_PATH):
            self.get_logger().warn(f'[FruitYOLO] Model not found: {YOLO_MODEL_PATH} — using VLM only')
            return
        try:
            self._yolo_detector = YOLOV8ONNX(
                YOLO_MODEL_PATH,
                YOLO_MODEL_CLASSES,
                conf_thresh=0.55,
                iou_threshold=0.45,
            )
            self._yolo_supported_fruits = {
                mapped for mapped in (YOLO_MODEL_LABEL_MAP.get(name) for name in YOLO_MODEL_CLASSES)
                if mapped in SUPPORTED_FRUITS
            }
            self.get_logger().info(
                f'[FruitYOLO] Loaded {YOLO_MODEL_PATH} with classes {list(YOLO_MODEL_CLASSES)}')
            if self._yolo_supported_fruits:
                self.get_logger().info(
                    f'[FruitYOLO] YOLO-supported fruits: {sorted(self._yolo_supported_fruits)}')
            else:
                self.get_logger().warn('[FruitYOLO] Loaded model does not expose banana/apple/strawberry labels')
        except Exception as exc:
            self._yolo_detector = None
            self._yolo_supported_fruits = set()
            self.get_logger().warn(f'[FruitYOLO] Failed to load model: {exc} — using VLM only')

    def _process_speech(self, text: str):
        if self._busy:
            self.get_logger().warn('[FruitVLM] Busy — ignoring new command')
            return

        self.get_logger().info(f'\033[1;35m[FruitVLM] Parsing speech with {LLM_MODEL}...\033[0m')
        t0 = time.time()
        result = _parse_fruit_with_llm(text)
        self.get_logger().info(
            f'\033[1;35m[FruitVLM] Intent ({time.time() - t0:.1f}s): {result}\033[0m')
        self._emit_event(
            'intent_result',
            raw_text=text,
            parsed_action=result.get('action'),
            parsed_object=result.get('object'),
            parsed_place=result.get('place'),
            latency_sec=round(time.time() - t0, 3),
        )

        action = result.get('action', '')
        fruit = result.get('object') or None
        place = result.get('place') or None

        if place not in ('left', 'center', 'right'):
            place = None

        if action == 'home':
            with self._cmd_lock:
                self._pending_cmd = 'home'
            return
        if action == 'open_gripper':
            with self._cmd_lock:
                self._pending_cmd = 'open_gripper'
            return
        if action == 'close_gripper':
            with self._cmd_lock:
                self._pending_cmd = 'close_gripper'
            return
        if fruit not in SUPPORTED_FRUITS:
            self.get_logger().warn(f'[FruitVLM] Could not extract fruit from: "{text}"')
            self._emit_event('intent_failed', raw_text=text)
            self._pub_status('not_understood')
            return

        with self._cmd_lock:
            self._pending_cmd = (fruit, place)
        self.get_logger().info(
            f'\033[1;32m[FruitVLM] Queued: pick {fruit}'
            f'{" place " + place if place else ""}\033[0m')
        self._emit_event('task_queued', object_name=fruit, place=place)

    def _main_loop(self):
        while self.running and rclpy.ok():
            try:
                bgr = self.image_queue.get(timeout=1.0)
            except Exception:
                continue

            result = bgr.copy()
            h, _ = bgr.shape[:2]

            yolo_overlay = self._detect_all_yolo_fruits(bgr) if self._yolo_detector else []
            if yolo_overlay:
                for item in yolo_overlay:
                    x1, y1, x2, y2 = item['box']
                    label = f"{item['fruit']}:{item['score']:.2f}"
                    cv2.rectangle(result, (x1, y1), (x2, y2), (0, 255, 120), 2)
                    cv2.putText(result, label, (x1, max(20, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 120), 2)
            else:
                for fruit, color in FRUIT_COLOR_FALLBACK.items():
                    det = self._opencv_detect(bgr, color)
                    if det:
                        cx, cy, contour = det
                        cv2.drawContours(result, [contour], -1, (0, 200, 255), 2)
                        cv2.circle(result, (cx, cy), 6, (0, 200, 255), -1)
                        cv2.putText(result, f'{fruit}? ({cx},{cy})',
                                    (cx + 8, cy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 255), 1)

            if self._busy:
                cv2.putText(result, 'WORKING...', (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)
            else:
                cv2.putText(result,
                            f'FRUIT DET READY [YOLO/VLM] say: "pick banana"',
                            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 180), 1)
            cv2.putText(result,
                        f'Detector: {self._last_detector_used}',
                        (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 230, 120), 1)
            if self.K is None:
                cv2.putText(result, 'Waiting for camera info...', (10, h - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            cv2.imshow('Fruit VLM Pick & Place', result)
            cv2.waitKey(1)

            with self._cmd_lock:
                cmd = self._pending_cmd
                self._pending_cmd = None

            if cmd and not self._busy:
                self._abort = False
                import threading
                threading.Thread(target=self._dispatch, args=(cmd,), daemon=True).start()
            elif cmd:
                self.get_logger().warn('[FruitVLM] Still busy — command dropped')

    def _dispatch(self, cmd):
        self._busy = True
        self._abort = False
        try:
            if cmd == 'home':
                self._go_scan()
            elif cmd == 'open_gripper':
                self._set_gripper(self.GRIPPER_OPEN if hasattr(self, 'GRIPPER_OPEN') else 200)
            elif cmd == 'close_gripper':
                self._set_gripper(self.GRIPPER_CLOSE if hasattr(self, 'GRIPPER_CLOSE') else 600)
            elif isinstance(cmd, tuple):
                fruit, place = cmd
                self._pick_and_place(fruit, place)
        except Exception as exc:
            self.get_logger().error(f'[Fruit Task] Exception: {exc}')
        finally:
            self._busy = False
            self._pub_status('done')

    def _pick_and_place(self, fruit: str, place_zone: str):
        task_t0 = time.time()
        self.get_logger().info(
            f'\033[1;32m[Fruit Task] START pick {fruit}'
            f'{" -> place " + place_zone if place_zone else ""}\033[0m')
        self._pub_status(f'picking_{fruit}')
        self._emit_event('task_started', object_name=fruit, place=place_zone)

        self.get_logger().info('[Fruit Task] 1. Scan position')
        self._go_scan()

        self.get_logger().info(
            f'\033[1;35m[Fruit Task] 2. Detecting {fruit} with VLM ({VLM_MODEL})...\033[0m')
        detected = self._vlm_wait_stable_fruit(fruit)
        if detected is None:
            self.get_logger().error(f'[Fruit Task] {fruit} not found — abort')
            self.get_logger().info('[Fruit Task] Detector used: none')
            self._emit_event('object_grounding_result', object_name=fruit, success=False, detector='none')
            self._pub_status('no_detection')
            self._go_scan()
            self._emit_event(
                'task_completed',
                object_name=fruit,
                place=place_zone,
                success=False,
                duration_sec=round(time.time() - task_t0, 3),
            )
            return

        self.get_logger().info(f'[Fruit Task] Detector used: {self._last_detector_used}')
        self.get_logger().info(f'[Fruit Task] {fruit} world pose: {[round(v, 4) for v in detected]}')
        self._emit_event(
            'object_grounding_result',
            object_name=fruit,
            success=True,
            detector=self._last_detector_used,
            world_pose=[round(v, 4) for v in detected],
        )

        pick_ok = self._do_pick(detected)
        self._emit_event('grasp_result', object_name=fruit, success=bool(pick_ok))
        if not pick_ok:
            self._go_scan()
            self._emit_event(
                'task_completed',
                object_name=fruit,
                place=place_zone,
                success=False,
                duration_sec=round(time.time() - task_t0, 3),
            )
            return

        if place_zone and place_zone in PLACE_POSITIONS:
            self._pub_status(f'placing_{place_zone}')
            self.get_logger().info(f'[Fruit Task] 4. Placing at {place_zone}...')
            place_ok = self._do_place(PLACE_POSITIONS[place_zone])
            self._emit_event('placement_result', place=place_zone, success=bool(place_ok))
            if not place_ok:
                self._go_scan()
                self._emit_event(
                    'task_completed',
                    object_name=fruit,
                    place=place_zone,
                    success=False,
                    duration_sec=round(time.time() - task_t0, 3),
                )
                return
        else:
            self._set_gripper(200)

        self.get_logger().info('[Fruit Task] 5. Back to scan position')
        self._go_scan()
        self.get_logger().info(
            f'\033[1;32m[Fruit Task] DONE pick {fruit} place {place_zone or "-"}\033[0m')
        self._emit_event(
            'task_completed',
            object_name=fruit,
            place=place_zone,
            success=True,
            duration_sec=round(time.time() - task_t0, 3),
        )

    def _detect_all_yolo_fruits(self, bgr):
        if not self._yolo_detector:
            return []
        try:
            boxes, scores, class_ids = self._yolo_detector.infer(bgr)
        except Exception as exc:
            self.get_logger().warn(f'[FruitYOLO] inference failed: {exc}')
            return []

        detections = []
        for box, score, class_id in zip(boxes, scores, class_ids):
            if class_id >= len(YOLO_MODEL_CLASSES):
                continue
            raw_label = YOLO_MODEL_CLASSES[class_id]
            fruit = YOLO_MODEL_LABEL_MAP.get(raw_label)
            if fruit not in SUPPORTED_FRUITS:
                continue
            x1, y1, x2, y2 = map(int, box)
            detections.append({
                'fruit': fruit,
                'raw_label': raw_label,
                'score': float(score),
                'box': (x1, y1, x2, y2),
                'center': (int((x1 + x2) / 2), int((y1 + y2) / 2)),
            })
        detections.sort(key=lambda item: item['score'], reverse=True)
        return detections

    def _owl_detect_fruit_center(self, bgr, fruit):
        if self._owl_processor is None or self._owl_model is None:
            return None
        try:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            inputs = self._owl_processor(text=[[fruit]], images=rgb, return_tensors='pt')
            with torch.no_grad():
                outputs = self._owl_model(**inputs)
            target_sizes = torch.tensor([[bgr.shape[0], bgr.shape[1]]])
            results = self._owl_processor.post_process_object_detection(
                outputs=outputs,
                target_sizes=target_sizes,
                threshold=0.12,
            )[0]
            scores = results.get('scores')
            boxes = results.get('boxes')
            if scores is None or boxes is None or len(scores) == 0:
                return None
            best_idx = int(torch.argmax(scores).item())
            box = boxes[best_idx].tolist()
            x1, y1, x2, y2 = box
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            if 0 < cx < bgr.shape[1] and 0 < cy < bgr.shape[0]:
                return (cx, cy)
        except Exception as exc:
            self.get_logger().warn(f'[FruitOWL] inference failed: {exc}')
        return None

    def _yolo_detect_fruit_center(self, bgr, fruit):
        detections = self._detect_all_yolo_fruits(bgr)
        for det in detections:
            if det['fruit'] == fruit:
                return det['center']
        return None

    def _vlm_wait_stable_fruit(self, fruit: str, max_attempts: int = 10):
        poses = []
        stable_min = 3
        last_successful_detector = 'none'

        for attempt in range(1, max_attempts + 1):
            if self._abort:
                return None
            try:
                bgr = self.image_queue.get(timeout=2.0)
            except Exception:
                continue

            self.get_logger().info(
                f'[Fruit detect] attempt {attempt}/{max_attempts} — locating {fruit}...')
            t0 = time.time()
            detector_name = 'none'
            px = None
            if self._owl_model is not None:
                px = self._owl_detect_fruit_center(bgr, fruit)
                detector_name = 'owlv2'
            if px is None and fruit in self._yolo_supported_fruits:
                px = self._yolo_detect_fruit_center(bgr, fruit)
                detector_name = 'yolo'
            if px is None:
                px = _vlm_detect_fruit(bgr, fruit)
                detector_name = 'vlm'
            elapsed = time.time() - t0

            if px is None:
                fallback_color = FRUIT_COLOR_FALLBACK.get(fruit)
                self.get_logger().warn(
                    f'[Fruit detect] {fruit} not found by YOLO/VLM ({elapsed:.1f}s) — trying {fallback_color} fallback')
                px = self._opencv_detect_center(bgr, fallback_color) if fallback_color else None
                if px is None:
                    poses = []
                    self._last_detector_used = 'none'
                    continue
                detector_name = 'color_fallback'

            cx, cy = px
            self.get_logger().info(
                f'[Fruit detect] {fruit} at pixel ({cx},{cy}) via {detector_name} [{elapsed:.1f}s]')
            pose_t = self._pixel_to_world(cx, cy)
            if pose_t is None:
                self.get_logger().warn('[Fruit detect] pixel->world failed')
                continue

            poses.append(pose_t)
            last_successful_detector = detector_name
            if detector_name == 'owlv2' and fruit in OWL_SINGLE_SHOT_FRUITS:
                self._last_detector_used = detector_name
                self.get_logger().info(
                    f'[Fruit detect] Fast-path accepting first {detector_name} detection for {fruit}: '
                    f'{[round(v, 4) for v in pose_t]}')
                return pose_t.tolist() if hasattr(pose_t, 'tolist') else pose_t
            if len(poses) >= stable_min:
                recent = poses[-stable_min:]
                dists = [np.linalg.norm(np.array(recent[i]) - np.array(recent[0]))
                         for i in range(1, len(recent))]
                if all(d < 0.015 for d in dists):
                    avg = np.mean(recent, axis=0).tolist()
                    self._last_detector_used = last_successful_detector
                    self.get_logger().info(
                        f'[Fruit detect] Stable {fruit} pose via {self._last_detector_used}: {[round(v, 4) for v in avg]}')
                    return avg
            time.sleep(0.1)

        self._last_detector_used = 'none'
        self.get_logger().error(f'[Fruit detect] Could not stabilise {fruit} after {max_attempts} attempts')
        return None

    def _emit_event(self, event, **payload):
        msg = String()
        record = {
            'node': 'fruit_llm_pick_place',
            'event': event,
            'timestamp': round(time.time(), 3),
        }
        record.update(payload)
        msg.data = json.dumps(record, ensure_ascii=True)
        self._event_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = FruitLlmPickPlaceNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.running = False
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
