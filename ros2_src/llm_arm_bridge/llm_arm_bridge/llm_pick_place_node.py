#!/usr/bin/env python3
# encoding: utf-8
"""
llm_pick_place_node.py
======================
LLM-controlled pick-and-place.

Unlike voice_pick_place_node.py (which requires exact phrases like "pick red place left"),
this node accepts FREE-FORM natural language, e.g.:
  "can you grab the red block and put it on the left side?"
  "pick up the banana and drop it over there on the right"
  "move the strawberry to center please"

Flow:
  1.  Mic always open (free-text Vosk, no grammar constraint)
  2.  Spoken text sent to local Ollama LLM (tinyllama / qwen2)
  3.  LLM extracts: fruit/color intent + place zone (left/center/right)
  4.  Same pick-and-place sequences as voice_pick_place_node.py

Arm sequences mirror color_sorting_node.py EXACTLY (same as voice_pick_place).

ROS topics:
  SUB  /asr_node/voice_words   (String)  — raw ASR text from vosk_asr_node
  PUB  /arm_status             (String)  — 'done' | 'not_understood'
"""

import json
import os
import queue
import sys
import threading
import time
import urllib.request
import urllib.error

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
    print(f'[LlmPickPlace] WARNING: {_e}')

# ── Config ────────────────────────────────────────────────────────────────────
CFG_DIR        = '/home/jetson/Documents/ros2_ws/ros2_ws/src/app/config'
TRANSFORM_YAML = os.path.join(CFG_DIR, 'transform.yaml')
LAB_YAML       = os.path.join(CFG_DIR, 'lab_config.yaml')

OLLAMA_URL     = 'http://localhost:11434/api/generate'
LLM_MODEL      = os.environ.get('LLM_MODEL', 'deepseek-llm:7b')

# Arm constants (identical to voice_pick_place_node.py)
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
STABLE_FRAMES    = 30
DETECTABLE_COLORS = ('red', 'blue', 'green', 'yellow')
SUPPORTED_OBJECTS = ('apple', 'banana', 'strawberry')
DEFAULT_OBJECT_COLORS = {
    'apple': 'red',
    'banana': 'yellow',
    'strawberry': 'red',
}

# ── LLM system prompt ─────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a robot arm controller. Your job is to extract a pick-and-place command from natural speech.

Output ONLY valid JSON. No explanation, no extra text, no markdown.

JSON format:
{"color": "<red|blue|green|yellow|null>", "object": "<apple|banana|strawberry|null>", "place": "<left|center|right|null>"}

COLOR rules — map ANY of these to red/blue/green/yellow/null:
- red:   "red", "rouge", "crimson", "scarlet", "the red one", "red block", "red object", "red cube", "the red thing", "red colored"
- blue:  "blue", "bleu", "azure", "cobalt", "the blue one", "blue block", "blue object", "blue cube", "the blue thing", "navy"
- green: "green", "vert", "lime", "olive", "the green one", "green block", "green object", "green cube", "the green thing", "emerald"
- yellow: "yellow", "gold", "golden", "amber", "the yellow one", "yellow object", "yellow fruit"
- null:  color not mentioned at all

OBJECT rules:
- apple: detect when user says "apple" or "apples"
- banana: detect when user says "banana" or "bananas"
- strawberry: detect when user says "strawberry", "strawberries", or "berry"
- if object is named without a color, infer default color:
  apple -> red, banana -> yellow, strawberry -> red

PLACE rules — map ANY of these to left/center/right/null:
- left:   "left", "left side", "left zone", "left area", "on the left", "to the left", "left position", "leftmost", "left spot"
- center: "center", "centre", "middle", "central", "in the middle", "in the center", "centered", "the middle spot", "middle area"
- right:  "right", "right side", "right zone", "right area", "on the right", "to the right", "right position", "rightmost", "right spot"
- null:   place not mentioned (pick only, no drop location)

ACTION rules — special commands:
- {"action": "home"}          — when user says: "go home", "home", "stop", "reset", "return", "park", "go back", "base position", "starting position"
- {"action": "open_gripper"}  — when user says: "open", "open gripper", "release", "let go", "drop it", "release gripper"
- {"action": "close_gripper"} — when user says: "close", "close gripper", "grab it", "grip", "hold it", "clamp"

PICK/GRAB synonyms (all mean pick):
"pick", "pick up", "grab", "take", "get", "lift", "fetch", "retrieve", "collect", "seize", "hold", "grasp", "catch"

PLACE/DROP synonyms (all mean place):
"place", "put", "drop", "move", "bring", "set", "deliver", "transfer", "position", "lay", "deposit", "release at"

EXAMPLES (learn from these):
"grab the red block and put it on the left"          -> {"color": "red", "object": null, "place": "left"}
"pick up the blue one"                               -> {"color": "blue", "object": null, "place": null}
"move the green cube to the center"                  -> {"color": "green", "object": null, "place": "center"}
"take red and drop it on the right side"             -> {"color": "red", "object": null, "place": "right"}
"fetch the banana and deliver it to the middle"      -> {"color": "yellow", "object": "banana", "place": "center"}
"get the strawberry and put it left"                 -> {"color": "red", "object": "strawberry", "place": "left"}
"pick up the apple"                                  -> {"color": "red", "object": "apple", "place": null}
"yellow right"                                       -> {"color": "yellow", "object": null, "place": "right"}
"red"                                                -> {"color": "red", "object": null, "place": null}
"go home"                                            -> {"action": "home"}
"stop"                                               -> {"action": "home"}
"open gripper"                                       -> {"action": "open_gripper"}
"close gripper"                                      -> {"action": "close_gripper"}
"release"                                            -> {"action": "open_gripper"}
"""

# ── Fast regex-based fallback parser (no LLM needed for simple commands) ──────
import re as _re

_COLOR_RE = _re.compile(
    r'\b(red|rouge|crimson|scarlet|blue|bleu|azure|cobalt|navy|green|vert|lime|olive|emerald|yellow|gold|golden|amber)\b',
    _re.IGNORECASE)
_OBJECT_RE = _re.compile(
    r'\b(apple|apples|banana|bananas|strawberry|strawberries|berry|berries)\b',
    _re.IGNORECASE)
_PLACE_RE = _re.compile(
    r'\b(left|right|center|centre|middle)\b',
    _re.IGNORECASE)
_HOME_RE  = _re.compile(
    r'\b(home|stop|reset|return|park|base)\b',
    _re.IGNORECASE)
_OPEN_RE  = _re.compile(
    r'\b(open|release|let go)\b',
    _re.IGNORECASE)
_CLOSE_RE = _re.compile(
    r'\b(close|grip|clamp|hold)\b',
    _re.IGNORECASE)

_COLOR_MAP = {
    'red': 'red', 'rouge': 'red', 'crimson': 'red', 'scarlet': 'red',
    'blue': 'blue', 'bleu': 'blue', 'azure': 'blue', 'cobalt': 'blue', 'navy': 'blue',
    'green': 'green', 'vert': 'green', 'lime': 'green', 'olive': 'green', 'emerald': 'green',
    'yellow': 'yellow', 'gold': 'yellow', 'golden': 'yellow', 'amber': 'yellow',
}
_OBJECT_MAP = {
    'apple': 'apple', 'apples': 'apple',
    'banana': 'banana', 'bananas': 'banana',
    'strawberry': 'strawberry', 'strawberries': 'strawberry',
    'berry': 'strawberry', 'berries': 'strawberry',
}
_PLACE_MAP = {
    'left': 'left', 'right': 'right',
    'center': 'center', 'centre': 'center', 'middle': 'center',
}


def _regex_parse(text: str) -> dict:
    """Fast keyword-based parser — runs instantly, no LLM required."""
    t = text.lower()
    if _HOME_RE.search(t):
        return {'action': 'home'}
    if _OPEN_RE.search(t) and 'gripper' in t:
        return {'action': 'open_gripper'}
    if _CLOSE_RE.search(t) and 'gripper' in t:
        return {'action': 'close_gripper'}
    cm = _COLOR_RE.search(t)
    om = _OBJECT_RE.search(t)
    pm = _PLACE_RE.search(t)
    color = _COLOR_MAP.get(cm.group(1).lower()) if cm else None
    obj = _OBJECT_MAP.get(om.group(1).lower()) if om else None
    if obj and color is None:
        color = DEFAULT_OBJECT_COLORS.get(obj)
    place = _PLACE_MAP.get(pm.group(1).lower()) if pm else None
    if color or obj or place:
        return {'color': color, 'object': obj, 'place': place}
    return {}


def _ask_llm(user_text: str) -> dict:
    """
    Two-stage understanding:
    1. Fast regex parse (instant) — handles obvious keywords
    2. LLM parse (Ollama) — handles complex/ambiguous natural language
    Both results are merged: regex fills gaps LLM may miss.
    """
    # Stage 1: fast regex fallback — always try this first
    regex_result = _regex_parse(user_text)

    # Stage 2: LLM for deeper understanding
    payload = json.dumps({
        'model':  LLM_MODEL,
        'prompt': user_text,
        'system': SYSTEM_PROMPT,
        'stream': False,
        'options': {'temperature': 0.0, 'num_predict': 80},
    }).encode()

    llm_result = {}
    for attempt in range(2):  # retry once if LLM returns empty
        try:
            req = urllib.request.Request(
                OLLAMA_URL,
                data=payload,
                headers={'Content-Type': 'application/json'},
                method='POST')
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read())
            raw = body.get('response', '').strip()
            # Extract JSON — LLM may wrap it in prose
            start = raw.find('{')
            end   = raw.rfind('}')
            if start != -1 and end != -1:
                parsed = json.loads(raw[start:end + 1])
                # Validate fields
                color = parsed.get('color')
                obj = parsed.get('object')
                place = parsed.get('place')
                action = parsed.get('action')
                if color in (*DETECTABLE_COLORS, None) and \
                   obj in (*SUPPORTED_OBJECTS, None) and \
                   place in ('left', 'center', 'right', None):
                    llm_result = parsed
                    break
        except Exception as e:
            print(f'[LLM] Attempt {attempt + 1} error: {e}')

    # Merge: LLM takes priority, regex fills any gaps
    merged = {**regex_result, **llm_result}

    # If action detected, return action only
    if merged.get('action'):
        return {'action': merged['action']}

    # Return color/place — prefer LLM, fallback to regex
    color = llm_result.get('color') or regex_result.get('color')
    obj = llm_result.get('object') or regex_result.get('object')
    if obj and color is None:
        color = DEFAULT_OBJECT_COLORS.get(obj)
    place = llm_result.get('place') or regex_result.get('place')
    if color or obj or place:
        return {'color': color, 'object': obj, 'place': place}

    return {}


class LlmPickPlaceNode(Node):

    def __init__(self):
        super().__init__('llm_pick_place',
                         allow_undeclared_parameters=True,
                         automatically_declare_parameters_from_overrides=True)
        self.bridge       = CvBridge()
        self.image_queue  = queue.Queue(maxsize=2)
        self.running      = True
        self._busy        = False
        self._abort       = False
        self._cmd_lock    = threading.Lock()
        self._pending_cmd = None   # (color, place, object_name) | 'home' | 'open_gripper' | 'close_gripper'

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
            self.get_logger().info('[LlmPickPlace] transform.yaml loaded OK')
        except Exception as e:
            self.get_logger().error(f'[LlmPickPlace] transform.yaml: {e}')

        # ── Load LAB ranges ───────────────────────────────────────────────────
        self._lab_ranges = {}
        try:
            lab = yaml.safe_load(open(LAB_YAML))
            for col, bounds in lab['/**']['ros__parameters']['color_range_list'].items():
                self._lab_ranges[col] = (
                    np.array(bounds['min'], dtype=np.uint8),
                    np.array(bounds['max'], dtype=np.uint8))
            self.get_logger().info(f'[LlmPickPlace] LAB ranges: {list(self._lab_ranges)}')
        except Exception as e:
            self.get_logger().error(f'[LlmPickPlace] lab_config: {e}')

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
            self.get_logger().info('[LlmPickPlace] Waiting for kinematics...')
            if self._kin_client.wait_for_service(timeout_sec=10.0):
                self.get_logger().info('[LlmPickPlace] Kinematics ready OK')
            else:
                self.get_logger().warn('[LlmPickPlace] Kinematics not found - DRY-RUN')
                self._kin_client = None
            set_servo_position(self._joints_pub, 1.0, SCAN_POSE)
            time.sleep(1.2)

        threading.Thread(target=self._main_loop, daemon=True).start()
        self.get_logger().info(
            '\033[1;32m[LlmPickPlace] Ready — waiting for speech input.\033[0m')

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
            self.get_logger().info('[LlmPickPlace] Camera intrinsics OK')

    def _voice_cb(self, msg: String):
        text = msg.data.strip()
        if not text:
            return
        IGNORE = ('no_result', '[unk]', 'speak_now', 'wake-up-success')
        if any(tok in text for tok in IGNORE):
            return

        self.get_logger().info(
            f'\033[1;34m[LLM] Received speech: "{text}"\033[0m')
        self._emit_event('speech_received', raw_text=text)

        # Run LLM parse in a background thread so ROS callbacks stay responsive
        threading.Thread(target=self._process_with_llm, args=(text,), daemon=True).start()

    # ── LLM processing ────────────────────────────────────────────────────────
    def _process_with_llm(self, text: str):
        self.get_logger().info(f'\033[1;35m[LLM] Asking {LLM_MODEL}...\033[0m')
        t0     = time.time()
        result = _ask_llm(text)
        elapsed = time.time() - t0
        self.get_logger().info(
            f'\033[1;35m[LLM] Response ({elapsed:.1f}s): {result}\033[0m')
        self._emit_event(
            'intent_result',
            raw_text=text,
            parsed_action=result.get('action'),
            parsed_color=result.get('color'),
            parsed_object=result.get('object'),
            parsed_place=result.get('place'),
            latency_sec=round(elapsed, 3),
        )

        action = result.get('action', '')
        color  = result.get('color')   or None
        obj    = result.get('object')  or None
        place  = result.get('place')   or None

        # Normalise
        if color not in DETECTABLE_COLORS:
            color = None
        if obj not in SUPPORTED_OBJECTS:
            obj = None
        if obj and color is None:
            color = DEFAULT_OBJECT_COLORS.get(obj)
        if place  not in ('left', 'center', 'right'):
            place = None

        if action in ('home',):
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

        if color is None:
            self.get_logger().warn(
                f'[LLM] Could not extract command from: "{text}"')
            self._emit_event('intent_failed', raw_text=text)
            self._pub_status('not_understood')
            return

        with self._cmd_lock:
            self._pending_cmd = (color, place, obj)
        target_desc = obj or color
        self.get_logger().info(
            f'\033[1;32m[LLM] Queued: pick {target_desc}'
            f' (detect as {color})'
            f'{" place " + place if place else ""}\033[0m')
        self._emit_event('task_queued', color=color, object_name=obj, place=place)

    # ── Main execution loop (mirrors voice_pick_place_node _main_loop) ────────
    def _main_loop(self):
        CBGR = {'red': (0, 0, 255), 'blue': (255, 0, 0), 'green': (0, 200, 0), 'yellow': (0, 215, 255)}
        while self.running and rclpy.ok():
            try:
                bgr = self.image_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            # ── Draw detected color blobs on live frame ───────────────────────
            result = bgr.copy()
            h, w = bgr.shape[:2]
            for color in DETECTABLE_COLORS:
                det = self._detect_color(bgr, color)
                if det:
                    cx, cy, contour, _ = det
                    col = CBGR[color]
                    cv2.drawContours(result, [contour], -1, col, 2)
                    cv2.circle(result, (cx, cy), 6, col, -1)
                    cv2.putText(result, f'{color}({cx},{cy})',
                                (cx+8, cy-8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
            if self._busy:
                cv2.putText(result, 'WORKING...', (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)
            else:
                cv2.putText(result, 'READY  say: "pick banana" or "place strawberry on left"',
                            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1)
            if self.K is None:
                cv2.putText(result, 'Waiting for camera...', (10, h - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            cv2.imshow('LLM Pick & Place', result)
            cv2.waitKey(1)

            # ── Dispatch pending command in a worker thread ───────────────────
            with self._cmd_lock:
                cmd = self._pending_cmd
                self._pending_cmd = None
            if cmd and not self._busy:
                self._abort = False
                threading.Thread(target=self._dispatch, args=(cmd,), daemon=True).start()
            elif cmd:
                self.get_logger().warn('[LLM] Still busy, command ignored')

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
                color, place, object_name = cmd
                self._pick_and_place(color, place, object_name)
        except Exception as exc:
            self.get_logger().error(f'[Task] Exception: {exc}')
        finally:
            # Always signal 'done' so the ASR mic re-opens exactly once
            self._busy = False
            self._pub_status('done')

    # ── Full task (mirrors voice_pick_place_node.py exactly) ─────────────────
    def _pick_and_place(self, color, place_zone, object_name=None):
        task_t0 = time.time()
        target_desc = object_name or color
        self.get_logger().info(
            f'\033[1;32m[Task] START  pick {target_desc}'
            f' (detect as {color})'
            f'{" -> place " + place_zone if place_zone else ""}\033[0m')
        self._pub_status(f'picking_{color}')
        self._emit_event('task_started', color=color, object_name=object_name, place=place_zone)

        self.get_logger().info('[Task] 1. Scan position')
        if HW_OK:
            set_servo_position(self._joints_pub, 1.0, SCAN_POSE)
            time.sleep(1.5)

        self.get_logger().info(f'[Task] 2. Detecting {target_desc} via {color}...')
        detected = self._wait_stable(color)
        if detected is None:
            self.get_logger().error(f'[Task] No stable {target_desc} found — abort')
            self._emit_event('object_grounding_result', color=color, object_name=object_name, success=False)
            self._pub_status('no_detection')
            self._go_scan()
            self._emit_event(
                'task_completed',
                color=color,
                object_name=object_name,
                place=place_zone,
                success=False,
                duration_sec=round(time.time() - task_t0, 3),
            )
            return   # _dispatch finally will still publish 'done'
        self.get_logger().info(f'[Task] {target_desc} at {[round(v,4) for v in detected]}')
        self._emit_event(
            'object_grounding_result',
            color=color,
            object_name=object_name,
            success=True,
            world_pose=[round(v, 4) for v in detected],
        )

        pick_ok = self._do_pick(detected)
        self._emit_event('grasp_result', color=color, object_name=object_name, success=bool(pick_ok))
        if not pick_ok:
            self._go_scan()
            self._emit_event(
                'task_completed',
                color=color,
                object_name=object_name,
                place=place_zone,
                success=False,
                duration_sec=round(time.time() - task_t0, 3),
            )
            return   # _dispatch finally will still publish 'done'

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
                    object_name=object_name,
                    place=place_zone,
                    success=False,
                    duration_sec=round(time.time() - task_t0, 3),
                )
                return
        else:
            self._set_gripper(GRIPPER_OPEN)

        self.get_logger().info('[Task] 5. Back to scan position')
        self._go_scan()
        self.get_logger().info(
            f'\033[1;32m[Task] DONE  pick {target_desc} place {place_zone or "-"}\033[0m')
        self._emit_event(
            'task_completed',
            color=color,
            object_name=object_name,
            place=place_zone,
            success=True,
            duration_sec=round(time.time() - task_t0, 3),
        )
        # 'done' is published by _dispatch's finally block

    # ── Detection loop ────────────────────────────────────────────────────────
    def _wait_stable(self, color):
        stable_count = 0
        prev_pose    = None
        for attempt in range(1, 301):
            if self._abort:
                return None
            try:
                bgr = self.image_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            det = self._detect_color(bgr, color)
            if det is None:
                stable_count = 0
                prev_pose    = None
                if attempt % 30 == 0:
                    self.get_logger().info(f'[Detect] no {color} (try {attempt})')
                time.sleep(0.05)
                continue
            cx, cy, _, _ = det
            pose_t = self._pixel_to_world(cx, cy)
            if pose_t is None:
                time.sleep(0.05)
                continue
            if prev_pose is None:
                prev_pose    = pose_t
                stable_count = 1
            else:
                diff = np.linalg.norm(np.array(pose_t) - np.array(prev_pose))
                if diff < 0.01:
                    stable_count += 1
                else:
                    stable_count = 0
                    prev_pose    = pose_t
            if attempt % 10 == 0:
                self.get_logger().info(
                    f'[Detect] {color} ({cx},{cy}) stable {stable_count}/{STABLE_FRAMES}')
            if stable_count >= STABLE_FRAMES:
                return pose_t
            time.sleep(0.03)
        return None

    def _detect_color(self, bgr, color):
        """Return (cx, cy, contour, area) or None."""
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
        return (cx, cy, largest, cv2.contourArea(largest))

    # ── Pick (mirrors color_sorting_node.py pick()) ───────────────────────────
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

    # ── Place (mirrors color_sorting_node.py place()) ─────────────────────────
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

    def _detect_color_pose(self, bgr, color):
        """Detect block centre in world coords using LAB + pixels_to_world."""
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
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) < MIN_CONTOUR_AREA:
            return None
        M  = cv2.moments(c)
        if M['m00'] == 0:
            return None
        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])
        return self._pixel_to_world(cx, cy)

    def _pixel_to_world(self, cx, cy):
        """Mirrors voice_pick_place_node.py pixel->world conversion exactly."""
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

    # ── IK helper (mirrors voice_pick_place_node.py _ik) ─────────────────────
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
            'node': 'llm_pick_place',
            'event': event,
            'timestamp': round(time.time(), 3),
        }
        record.update(payload)
        msg.data = json.dumps(record, ensure_ascii=True)
        self._event_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = LlmPickPlaceNode()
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
