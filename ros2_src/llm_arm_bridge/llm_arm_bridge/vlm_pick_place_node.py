#!/usr/bin/env python3
# encoding: utf-8
"""
vlm_pick_place_node.py
======================
VLM-controlled pick-and-place using LLaVA (Vision-Language Model).

Difference from llm_pick_place_node.py:
  - Object detection is done by LLaVA (sees the camera frame directly)
    INSTEAD of OpenCV LAB color thresholding.
  - Speech understanding is still done by DeepSeek-LLM (or regex fallback).
  - Same arm motion sequences as llm_pick_place_node.py.

Pipeline:
  1. Mic (Vosk) → free-text speech
  2. DeepSeek-LLM extracts: color + place_zone
  3. Camera frame captured → base64 encoded
  4. LLaVA is asked: "Where is the {color} block? Give pixel x,y of its center."
  5. Pixel (x,y) → world XYZ via camera intrinsics + transform.yaml
  6. Arm executes pick-and-place

ROS topics:
  SUB  /asr_node/voice_words          (String)
  SUB  /depth_cam/rgb/image_raw       (Image)
  SUB  /depth_cam/depth/camera_info   (CameraInfo)
  PUB  /arm_status                    (String)
"""

import base64
import json
import os
import queue
import re
import sys
import threading
import time
import urllib.request

import cv2
import numpy as np
import rclpy
import yaml
from cv_bridge import CvBridge
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

# SDK
sys.path.insert(0, '/home/jetson/Documents/ros2_ws/ros2_ws/install/sdk/lib/python3.10/site-packages')
from sdk import common

# Hardware
try:
    from servo_controller_msgs.msg import ServosPosition
    from kinematics_msgs.srv import SetRobotPose
    from kinematics.kinematics_control import set_pose_target
    from servo_controller.bus_servo_control import set_servo_position
    HW_OK = True
except ImportError as _e:
    HW_OK = False
    print(f'[VlmPickPlace] WARNING: {_e}')

# ── Config ────────────────────────────────────────────────────────────────────
CFG_DIR        = '/home/jetson/Documents/ros2_ws/ros2_ws/src/app/config'
TRANSFORM_YAML = os.path.join(CFG_DIR, 'transform.yaml')
LAB_YAML       = os.path.join(CFG_DIR, 'lab_config.yaml')   # kept for OpenCV fallback

OLLAMA_URL     = 'http://localhost:11434/api/generate'
VLM_MODEL      = os.environ.get('VLM_MODEL', 'moondream')        # vision model
LLM_MODEL      = os.environ.get('LLM_MODEL', 'deepseek-llm:7b') # speech→intent model

# Arm constants (identical to llm_pick_place_node.py)
PICK_PITCH    = 80
GRIPPER_OPEN  = 200
GRIPPER_CLOSE = 600

SCAN_POSE  = ((1, 500), (2, 560), (3, 130), (4, 115), (5, 500), (10, GRIPPER_OPEN))
CARRY_POSE = ((1, 500), (2, 610), (3, 70),  (4, 140), (5, 500))

PLACE_POSITIONS = {
    'left':   [-0.089,  0.237, 0.030],
    'center': [-0.016,  0.241, 0.030],
    'right':  [ 0.054,  0.243, 0.030],
}

POSE_OFFSET = [-0.012,  0.010, 0.002]
POSE_SCALE  = [ 1.02,   1.15,  1.0  ]

MIN_CONTOUR_AREA = 500
STABLE_FRAMES    = 15   # fewer than LLM node — VLM is heavier, need fewer retries

# ── LLM system prompt (speech → intent) ──────────────────────────────────────
SPEECH_SYSTEM_PROMPT = """You are a robot arm controller. Extract pick-and-place intent from speech.

Output ONLY valid JSON. No explanation, no extra text.

Format: {"color": "<red|blue|green|null>", "place": "<left|center|right|null>"}

Special commands:
- {"action": "home"}         — "go home", "stop", "reset", "return"
- {"action": "open_gripper"} — "open", "open gripper", "release"
- {"action": "close_gripper"}— "close", "close gripper", "grip"

COLOR synonyms — red: rouge/crimson/scarlet  blue: bleu/azure/cobalt/navy  green: vert/lime/olive/emerald
PLACE synonyms — left: left side/on the left  center: middle/centre  right: right side/on the right

Examples:
"grab the red block put it on the left"  -> {"color": "red",   "place": "left"}
"pick the blue one"                      -> {"color": "blue",  "place": null}
"move green cube to center"              -> {"color": "green", "place": "center"}
"go home"                                -> {"action": "home"}
"""

# ── VLM prompt (camera frame → pixel location) ───────────────────────────────
# moondream returns normalized 0-1 floats OR pixel ints — we handle both
VLM_DETECT_PROMPT = """Look at this image. Is there a {color} colored block or cube visible?

If YES, respond with ONLY this exact JSON (no extra text):
{{"found": true, "x": <center_x>, "y": <center_y>}}
where x and y are pixel coordinates (integers) of the block center in the {width}x{height} image.

If NO {color} block is visible, respond with ONLY:
{{"found": false}}
"""

# ── Regex fallback for speech (instant) ──────────────────────────────────────
import re as _re

_COLOR_RE = _re.compile(
    r'\b(red|rouge|crimson|scarlet|blue|bleu|azure|cobalt|navy|green|vert|lime|olive|emerald)\b',
    _re.IGNORECASE)
_PLACE_RE = _re.compile(r'\b(left|right|center|centre|middle)\b', _re.IGNORECASE)
_HOME_RE  = _re.compile(r'\b(home|stop|reset|return|park|base)\b', _re.IGNORECASE)
_OPEN_RE  = _re.compile(r'\b(open|release|let go)\b', _re.IGNORECASE)
_CLOSE_RE = _re.compile(r'\b(close|grip|clamp|hold)\b', _re.IGNORECASE)

_COLOR_MAP = {
    'red': 'red', 'rouge': 'red', 'crimson': 'red', 'scarlet': 'red',
    'blue': 'blue', 'bleu': 'blue', 'azure': 'blue', 'cobalt': 'blue', 'navy': 'blue',
    'green': 'green', 'vert': 'green', 'lime': 'green', 'olive': 'green', 'emerald': 'green',
}
_PLACE_MAP = {'left': 'left', 'right': 'right', 'center': 'center',
              'centre': 'center', 'middle': 'center'}


def _regex_parse(text: str) -> dict:
    t = text.lower()
    if _HOME_RE.search(t):
        return {'action': 'home'}
    if _OPEN_RE.search(t) and 'gripper' in t:
        return {'action': 'open_gripper'}
    if _CLOSE_RE.search(t) and 'gripper' in t:
        return {'action': 'close_gripper'}
    cm = _COLOR_RE.search(t)
    pm = _PLACE_RE.search(t)
    color = _COLOR_MAP.get(cm.group(1).lower()) if cm else None
    place = _PLACE_MAP.get(pm.group(1).lower()) if pm else None
    if color or place:
        return {'color': color, 'place': place}
    return {}


def _parse_speech_with_llm(user_text: str) -> dict:
    """Two-stage: regex instant + DeepSeek-LLM for complex phrasing."""
    regex_result = _regex_parse(user_text)

    payload = json.dumps({
        'model':  LLM_MODEL,
        'prompt': user_text,
        'system': SPEECH_SYSTEM_PROMPT,
        'stream': False,
        'options': {'temperature': 0.0, 'num_predict': 80},
    }).encode()

    llm_result = {}
    for attempt in range(2):
        try:
            req = urllib.request.Request(
                OLLAMA_URL, data=payload,
                headers={'Content-Type': 'application/json'}, method='POST')
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read())
            raw = body.get('response', '').strip()
            start, end = raw.find('{'), raw.rfind('}')
            if start != -1 and end != -1:
                parsed = json.loads(raw[start:end + 1])
                color  = parsed.get('color')
                place  = parsed.get('place')
                action = parsed.get('action')
                if action or (color in ('red', 'blue', 'green', None) and
                              place in ('left', 'center', 'right', None)):
                    llm_result = parsed
                    break
        except Exception as e:
            print(f'[LLM speech] attempt {attempt + 1} error: {e}')

    merged = {**regex_result, **llm_result}
    if merged.get('action'):
        return {'action': merged['action']}
    color = llm_result.get('color') or regex_result.get('color')
    place = llm_result.get('place') or regex_result.get('place')
    if color or place:
        return {'color': color, 'place': place}
    return {}


def _vlm_detect_block(bgr: np.ndarray, color: str) -> tuple:
    """
    Send camera frame to LLaVA and ask where the {color} block is.
    Returns (cx, cy) pixel coordinates or None if not found.
    Uses OpenCV LAB as fast fallback if VLM fails/times-out.
    """
    h, w = bgr.shape[:2]

    # Encode frame as JPEG base64
    _, jpeg = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
    b64 = base64.b64encode(jpeg.tobytes()).decode('utf-8')

    prompt = VLM_DETECT_PROMPT.format(color=color, width=w, height=h)

    payload = json.dumps({
        'model':  VLM_MODEL,
        'prompt': prompt,
        'images': [b64],
        'stream': False,
        'options': {'temperature': 0.0, 'num_predict': 80},
    }).encode()

    try:
        req = urllib.request.Request(
            OLLAMA_URL, data=payload,
            headers={'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(req, timeout=180) as resp:  # CPU is slow
            body   = json.loads(resp.read())
        raw    = body.get('response', '').strip()
        print(f'[VLM detect] raw response: {raw!r}')
        start  = raw.find('{')
        end    = raw.rfind('}')
        if start != -1 and end != -1:
            result = json.loads(raw[start:end + 1])
            if result.get('found') is False:
                return None
            rx = result.get('x', 0)
            ry = result.get('y', 0)
            # moondream may return normalized 0-1 floats or pixel ints
            # detect: if both values are <= 1.5 treat as normalized
            if isinstance(rx, float) and rx <= 1.5 and isinstance(ry, float) and ry <= 1.5:
                cx = int(rx * w)
                cy = int(ry * h)
            else:
                cx = int(rx)
                cy = int(ry)
            # Sanity check: pixel inside frame
            if 0 < cx < w and 0 < cy < h:
                return (cx, cy)
    except Exception as e:
        print(f'[VLM detect] error: {e}')

    return None


# ══════════════════════════════════════════════════════════════════════════════
class VlmPickPlaceNode(Node):

    def __init__(self):
        super().__init__('vlm_pick_place',
                         allow_undeclared_parameters=True,
                         automatically_declare_parameters_from_overrides=True)
        self.bridge       = CvBridge()
        self.image_queue  = queue.Queue(maxsize=4)
        self.running      = True
        self._busy        = False
        self._abort       = False
        self._cmd_lock    = threading.Lock()
        self._pending_cmd = None

        self.K                 = None
        self.extristric        = None
        self.white_area_center = None

        # ── Load transform.yaml ───────────────────────────────────────────────
        try:
            with open(TRANSFORM_YAML) as f:
                cfg = yaml.safe_load(f)
            ext = np.array(cfg['extristric'])
            wap = np.array(cfg['white_area_pose_world'])
            tvec, rmat = common.extristric_plane_shift(
                np.array(ext[:1]).reshape((3, 1)), np.array(ext[1:]), 0.030)
            self.extristric        = (tvec, rmat)
            self.white_area_center = wap.reshape(4, 4)
            self.get_logger().info('[VlmPickPlace] transform.yaml loaded OK')
        except Exception as e:
            self.get_logger().error(f'[VlmPickPlace] transform.yaml: {e}')

        # ── Load LAB ranges (kept for OpenCV fallback) ────────────────────────
        self._lab_ranges = {}
        try:
            lab = yaml.safe_load(open(LAB_YAML))
            for col, bounds in lab['/**']['ros__parameters']['color_range_list'].items():
                self._lab_ranges[col] = (
                    np.array(bounds['min'], dtype=np.uint8),
                    np.array(bounds['max'], dtype=np.uint8))
            self.get_logger().info(f'[VlmPickPlace] LAB fallback loaded: {list(self._lab_ranges)}')
        except Exception as e:
            self.get_logger().warn(f'[VlmPickPlace] lab_config unavailable: {e}')

        # ── ROS pubs / subs ───────────────────────────────────────────────────
        cb = ReentrantCallbackGroup()
        self.create_subscription(Image,      '/depth_cam/rgb/image_raw',     self._image_cb,    1,  callback_group=cb)
        self.create_subscription(CameraInfo, '/depth_cam/depth/camera_info', self._cam_info_cb, 1,  callback_group=cb)
        self.create_subscription(String,     '/asr_node/voice_words',        self._voice_cb,    10, callback_group=cb)

        self._status_pub = self.create_publisher(String, '/arm_status', 10)
        self._event_pub = self.create_publisher(String, '/experiment_event', 50)

        if HW_OK:
            self._joints_pub = self.create_publisher(ServosPosition, '/servo_controller', 1)
            self._kin_client = self.create_client(SetRobotPose, '/kinematics/set_pose_target')
            self.get_logger().info('[VlmPickPlace] Waiting for kinematics...')
            if self._kin_client.wait_for_service(timeout_sec=10.0):
                self.get_logger().info('[VlmPickPlace] Kinematics ready OK')
            else:
                self.get_logger().warn('[VlmPickPlace] Kinematics not found - DRY-RUN')
                self._kin_client = None
            set_servo_position(self._joints_pub, 1.0, SCAN_POSE)
            time.sleep(1.2)

        threading.Thread(target=self._main_loop, daemon=True).start()
        self.get_logger().info(
            f'\033[1;35m[VlmPickPlace] Ready — VLM={VLM_MODEL}  LLM={LLM_MODEL}\033[0m')

    # ── ROS callbacks ─────────────────────────────────────────────────────────
    def _image_cb(self, ros_image):
        try:
            bgr = np.array(self.bridge.imgmsg_to_cv2(ros_image, 'bgr8'), dtype=np.uint8)
        except Exception:
            return
        if self.image_queue.full():
            self.image_queue.get()
        self.image_queue.put(bgr)

    def _cam_info_cb(self, msg):
        if self.K is None:
            self.K = np.matrix(msg.k).reshape(1, -1, 3)
            self.get_logger().info('[VlmPickPlace] Camera intrinsics OK')

    def _voice_cb(self, msg: String):
        text = msg.data.strip()
        if not text:
            return
        IGNORE = ('no_result', '[unk]', 'speak_now', 'wake-up-success')
        if any(tok in text for tok in IGNORE):
            return
        self.get_logger().info(f'\033[1;34m[VLM] Received speech: "{text}"\033[0m')
        self._emit_event('speech_received', raw_text=text)
        threading.Thread(target=self._process_speech, args=(text,), daemon=True).start()

    # ── Speech → intent (LLM) ─────────────────────────────────────────────────
    def _process_speech(self, text: str):
        if self._busy:
            self.get_logger().warn('[VLM] Busy — ignoring new command')
            return

        self.get_logger().info(f'\033[1;35m[VLM] Parsing speech with {LLM_MODEL}...\033[0m')
        t0     = time.time()
        result = _parse_speech_with_llm(text)
        self.get_logger().info(
            f'\033[1;35m[VLM] Intent ({time.time()-t0:.1f}s): {result}\033[0m')
        self._emit_event(
            'intent_result',
            raw_text=text,
            parsed_action=result.get('action'),
            parsed_color=result.get('color'),
            parsed_place=result.get('place'),
            latency_sec=round(time.time() - t0, 3),
        )

        action = result.get('action', '')
        color  = result.get('color') or None
        place  = result.get('place') or None

        if color  not in ('red', 'blue', 'green'):
            color = None
        if place  not in ('left', 'center', 'right'):
            place = None

        if action == 'home':
            with self._cmd_lock: self._pending_cmd = 'home'
            return
        if action == 'open_gripper':
            with self._cmd_lock: self._pending_cmd = 'open_gripper'
            return
        if action == 'close_gripper':
            with self._cmd_lock: self._pending_cmd = 'close_gripper'
            return
        if color is None:
            self.get_logger().warn(f'[VLM] No color extracted from: "{text}"')
            self._emit_event('intent_failed', raw_text=text)
            self._pub_status('not_understood')
            return

        with self._cmd_lock:
            self._pending_cmd = (color, place)
        self.get_logger().info(
            f'\033[1;32m[VLM] Queued: pick {color}'
            f'{" place " + place if place else ""}\033[0m')
        self._emit_event('task_queued', color=color, place=place)

    # ── Main loop (display + dispatch) ────────────────────────────────────────
    def _main_loop(self):
        CBGR = {'red': (0, 0, 255), 'blue': (255, 0, 0), 'green': (0, 200, 0)}
        while self.running and rclpy.ok():
            try:
                bgr = self.image_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            result = bgr.copy()
            h, w   = bgr.shape[:2]

            # Draw OpenCV detections as visual reference (not used for picking)
            for color in ('red', 'blue', 'green'):
                det = self._opencv_detect(bgr, color)
                if det:
                    cx, cy, contour = det
                    col = CBGR[color]
                    cv2.drawContours(result, [contour], -1, col, 2)
                    cv2.circle(result, (cx, cy), 6, col, -1)
                    cv2.putText(result, f'{color}({cx},{cy})',
                                (cx+8, cy-8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)

            if self._busy:
                cv2.putText(result, 'WORKING...', (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)
            else:
                cv2.putText(result,
                            f'VLM READY  [{VLM_MODEL}]  speak: "grab red block put it left"',
                            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 180), 1)

            if self.K is None:
                cv2.putText(result, 'Waiting for camera info...', (10, h - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            cv2.imshow('VLM Pick & Place', result)
            cv2.waitKey(1)

            with self._cmd_lock:
                cmd = self._pending_cmd
                self._pending_cmd = None

            if cmd and not self._busy:
                self._abort = False
                threading.Thread(target=self._dispatch, args=(cmd,), daemon=True).start()
            elif cmd:
                self.get_logger().warn('[VLM] Still busy — command dropped')

    # ── Dispatch ──────────────────────────────────────────────────────────────
    def _dispatch(self, cmd):
        self._busy  = True
        self._abort = False
        try:
            if cmd == 'home':
                self._go_scan()
            elif cmd == 'open_gripper':
                self._set_gripper(GRIPPER_OPEN)
            elif cmd == 'close_gripper':
                self._set_gripper(GRIPPER_CLOSE)
            elif isinstance(cmd, tuple):
                color, place = cmd
                self._pick_and_place(color, place)
        except Exception as exc:
            self.get_logger().error(f'[Task] Exception: {exc}')
        finally:
            self._busy = False
            self._pub_status('done')  # always unblocks mic

    # ── Full pick-and-place task ───────────────────────────────────────────────
    def _pick_and_place(self, color: str, place_zone: str):
        task_t0 = time.time()
        self.get_logger().info(
            f'\033[1;32m[Task] START  pick {color}'
            f'{" → place " + place_zone if place_zone else ""}\033[0m')
        self._pub_status(f'picking_{color}')
        self._emit_event('task_started', color=color, place=place_zone)

        # 1. Go to scan position
        self.get_logger().info('[Task] 1. Scan position')
        if HW_OK:
            set_servo_position(self._joints_pub, 1.0, SCAN_POSE)
            time.sleep(1.5)

        # 2. Detect with VLM (multiple attempts for stability)
        self.get_logger().info(
            f'\033[1;35m[Task] 2. Detecting {color} with VLM ({VLM_MODEL})...\033[0m')
        detected = self._vlm_wait_stable(color)
        if detected is None:
            self.get_logger().error(f'[Task] {color} block not found — abort')
            self._emit_event('object_grounding_result', color=color, success=False, detector='vlm')
            self._pub_status('no_detection')
            self._go_scan()
            self._emit_event(
                'task_completed',
                color=color,
                place=place_zone,
                success=False,
                duration_sec=round(time.time() - task_t0, 3),
            )
            return

        self.get_logger().info(
            f'[Task] {color} world pose: {[round(v,4) for v in detected]}')
        self._emit_event(
            'object_grounding_result',
            color=color,
            success=True,
            detector='vlm',
            world_pose=[round(v, 4) for v in detected],
        )

        # 3. Pick
        pick_ok = self._do_pick(detected)
        self._emit_event('grasp_result', color=color, success=bool(pick_ok))
        if not pick_ok:
            self._go_scan()
            self._emit_event(
                'task_completed',
                color=color,
                place=place_zone,
                success=False,
                duration_sec=round(time.time() - task_t0, 3),
            )
            return

        # 4. Place
        if place_zone and place_zone in PLACE_POSITIONS:
            self._pub_status(f'placing_{place_zone}')
            self.get_logger().info(f'[Task] 4. Placing at {place_zone}...')
            place_ok = self._do_place(PLACE_POSITIONS[place_zone])
            self._emit_event('placement_result', place=place_zone, success=bool(place_ok))
            if not place_ok:
                self._go_scan()
                self._emit_event(
                    'task_completed',
                    color=color,
                    place=place_zone,
                    success=False,
                    duration_sec=round(time.time() - task_t0, 3),
                )
                return
        else:
            self._set_gripper(GRIPPER_OPEN)

        # 5. Return to scan
        self.get_logger().info('[Task] 5. Back to scan position')
        self._go_scan()
        self.get_logger().info(
            f'\033[1;32m[Task] DONE  pick {color} place {place_zone or "-"}\033[0m')
        self._emit_event(
            'task_completed',
            color=color,
            place=place_zone,
            success=True,
            duration_sec=round(time.time() - task_t0, 3),
        )

    # ── VLM-based detection with stability check ──────────────────────────────
    def _vlm_wait_stable(self, color: str, max_attempts: int = 10):
        """
        Ask LLaVA to locate the block in multiple frames.
        When stable pixel coords are found, convert to world coords.
        Falls back to OpenCV if VLM cannot find the block.
        """
        poses      = []
        STABLE_MIN = 3   # need 3 consistent results

        for attempt in range(1, max_attempts + 1):
            if self._abort:
                return None

            # Get fresh frame
            try:
                bgr = self.image_queue.get(timeout=2.0)
            except queue.Empty:
                continue

            self.get_logger().info(
                f'[VLM detect] attempt {attempt}/{max_attempts} — asking {VLM_MODEL}...')

            t0 = time.time()
            px = _vlm_detect_block(bgr, color)
            elapsed = time.time() - t0

            if px is None:
                self.get_logger().warn(
                    f'[VLM detect] {color} not found ({elapsed:.1f}s) — trying OpenCV fallback')
                px = self._opencv_detect_center(bgr, color)
                if px is None:
                    poses = []
                    continue

            cx, cy = px
            self.get_logger().info(
                f'[VLM detect] {color} at pixel ({cx},{cy})  [{elapsed:.1f}s]')

            pose_t = self._pixel_to_world(cx, cy)
            if pose_t is None:
                self.get_logger().warn('[VLM detect] pixel→world failed (no camera info yet)')
                continue

            poses.append(pose_t)

            if len(poses) >= STABLE_MIN:
                # Check consistency of last STABLE_MIN poses
                recent  = poses[-STABLE_MIN:]
                dists   = [np.linalg.norm(np.array(recent[i]) - np.array(recent[0]))
                           for i in range(1, len(recent))]
                if all(d < 0.015 for d in dists):
                    # Return average pose
                    avg = np.mean(recent, axis=0).tolist()
                    self.get_logger().info(
                        f'[VLM detect] ✅ Stable! avg world pose: {[round(v,4) for v in avg]}')
                    return avg
                else:
                    self.get_logger().info(
                        f'[VLM detect] poses not stable yet (max_dist={max(dists):.3f}m)')

            time.sleep(0.1)

        # All attempts exhausted
        self.get_logger().error(f'[VLM detect] Could not stabilise {color} after {max_attempts} attempts')
        return None

    # ── OpenCV detection (fallback + live display) ────────────────────────────
    def _opencv_detect(self, bgr, color):
        """Return (cx, cy, contour) or None — used for display overlay."""
        if color not in self._lab_ranges:
            return None
        lo, hi = self._lab_ranges[color]
        lab  = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        mask = cv2.inRange(lab, lo, hi)
        k    = np.ones((5, 5), np.uint8)
        mask = cv2.erode(mask, k, iterations=1)
        mask = cv2.dilate(mask, k, iterations=2)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        valid = [c for c in cnts if cv2.contourArea(c) >= MIN_CONTOUR_AREA]
        if not valid:
            return None
        largest = max(valid, key=cv2.contourArea)
        M = cv2.moments(largest)
        if M['m00'] == 0:
            return None
        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])
        return (cx, cy, largest)

    def _opencv_detect_center(self, bgr, color):
        """Return (cx, cy) pixel or None — used as VLM fallback."""
        det = self._opencv_detect(bgr, color)
        return (det[0], det[1]) if det else None

    # ── Pixel → World conversion ──────────────────────────────────────────────
    def _pixel_to_world(self, cx, cy):
        if self.K is None or self.extristric is None:
            return None
        tvec, rmat = self.extristric
        proj = np.row_stack((np.column_stack((rmat, tvec)), np.array([[0, 0, 0, 1]])))
        world_pose = common.pixels_to_world([[cx, cy]], self.K, proj)[0]
        world_pose[1] = -world_pose[1]
        world_pose[2] = 0.02
        world_pose = np.matmul(self.white_area_center,
                               common.xyz_euler_to_mat(world_pose, (0, 0, 0)))
        world_pose[2] = 0.02
        pose_t, _ = common.mat_to_xyz_euler(world_pose)
        for i in range(3):
            pose_t[i] = (pose_t[i] + POSE_OFFSET[i]) * POSE_SCALE[i]
        return pose_t

    # ── Pick sequence ─────────────────────────────────────────────────────────
    def _do_pick(self, pose_t):
        if not HW_OK or self._kin_client is None:
            self.get_logger().info('[Pick] DRY-RUN')
            return True
        pose = list(pose_t)

        self.get_logger().info('[Pick] 3a. Above block (z+0.03)')
        above = list(pose); above[2] += 0.03
        res = self._ik(above)
        if not res: return False
        d = res.pulse
        set_servo_position(self._joints_pub, 1.0, ((1,d[0]),(2,d[1]),(3,d[2]),(4,d[3])))
        time.sleep(1.2)

        self.get_logger().info('[Pick] 3b. Lower to block')
        res = self._ik(pose)
        if not res: return False
        d = res.pulse
        set_servo_position(self._joints_pub, 1.0, ((1,d[0]),(2,d[1]),(3,d[2]),(4,d[3])))
        time.sleep(1.2)

        self.get_logger().info('[Pick] 3c. Close gripper')
        set_servo_position(self._joints_pub, 1.0, ((10, GRIPPER_CLOSE),))
        time.sleep(1.0)

        self.get_logger().info('[Pick] 3d. Lift (z+0.08)')
        lift = list(pose); lift[2] += 0.08
        res = self._ik(lift, yaw_range=[-180.0, 180.0])
        if not res: return False
        d = res.pulse
        set_servo_position(self._joints_pub, 1.0, ((2,d[1]),(3,d[2]),(4,d[3])))
        time.sleep(1.2)

        self.get_logger().info('[Pick] 3e. Carry pose')
        set_servo_position(self._joints_pub, 1.5, CARRY_POSE)
        time.sleep(1.8)
        return True

    # ── Place sequence ────────────────────────────────────────────────────────
    def _do_place(self, position):
        if not HW_OK or self._kin_client is None:
            self.get_logger().info(f'[Place] DRY-RUN at {position}')
            return True
        pos = list(position)

        self.get_logger().info('[Place] 4a. Above drop zone (z+0.03)')
        above = list(pos); above[2] += 0.03
        res = self._ik(above)
        if not (res and res.pulse):
            return False
        d = res.pulse
        set_servo_position(self._joints_pub, 1.0, ((1, d[0]),))
        time.sleep(1.0)
        set_servo_position(self._joints_pub, 1.0, ((2,d[1]),(3,d[2]),(4,d[3])))
        time.sleep(1.0)

        self.get_logger().info('[Place] 4b. Lower to drop position')
        res = self._ik(pos)
        if not (res and res.pulse):
            return False
        d = res.pulse
        set_servo_position(self._joints_pub, 2.0, ((1,d[0]),(2,d[1]),(3,d[2]),(4,d[3])))
        time.sleep(2.2)

        self.get_logger().info('[Place] 4c. Open gripper')
        set_servo_position(self._joints_pub, 1.0, ((10, GRIPPER_OPEN),))
        time.sleep(1.0)

        self.get_logger().info('[Place] 4d. Lift arm')
        set_servo_position(self._joints_pub, 1.0,
                           ((2,610),(3,70),(4,140),(5,500),(10,GRIPPER_OPEN)))
        time.sleep(1.2)

        self.get_logger().info('[Place] 4e. Return base')
        set_servo_position(self._joints_pub, 1.0, ((1, 500),))
        time.sleep(1.2)
        return True

    # ── IK helper ─────────────────────────────────────────────────────────────
    def _ik(self, xyz, yaw_range=None):
        if yaw_range is None:
            yaw_range = [-90.0, 90.0]
        msg    = set_pose_target(xyz, PICK_PITCH, yaw_range, 1.0)
        future = self._kin_client.call_async(msg)
        deadline = time.time() + 8.0
        while time.time() < deadline:
            if future.done(): break
            time.sleep(0.005)
        if not future.done():
            self.get_logger().error('[IK] timeout')
            return None
        res = future.result()
        if not res or not res.pulse:
            self.get_logger().error('[IK] no solution')
            return None
        return res

    # ── Utilities ─────────────────────────────────────────────────────────────
    def _go_scan(self):
        if HW_OK:
            set_servo_position(self._joints_pub, 1.5, SCAN_POSE)
            time.sleep(2.0)

    def _set_gripper(self, value):
        if HW_OK:
            set_servo_position(self._joints_pub, 0.5, ((10, value),))
            time.sleep(0.6)

    def _pub_status(self, s):
        m = String(); m.data = s
        self._status_pub.publish(m)

    def _emit_event(self, event, **payload):
        msg = String()
        record = {
            'node': 'vlm_pick_place',
            'event': event,
            'timestamp': round(time.time(), 3),
        }
        record.update(payload)
        msg.data = json.dumps(record, ensure_ascii=True)
        self._event_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = VlmPickPlaceNode()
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
