#!/usr/bin/env python3
# encoding: utf-8
"""
voice_pick_place_node.py
========================
Voice-controlled pick-and-place.

Pick sequence  : mirrors color_sorting_node.py pick() EXACTLY
Place sequence : mirrors color_sorting_node.py place() EXACTLY
Positions      : from positions.yaml  (color_sortting section)
Detection      : LAB + pixels_to_world + offset/scale (same as color_sorting_node)

Voice commands (after "hello hi wonder"):
  "pick red"              -> scan, detect red, pick, return to scan
  "pick red place left"   -> pick red, place at left zone, return to scan
  "pick red place right"
  "pick red place center"
  (blue / green variants)
  "go home"    -> scan position
  "open gripper" / "close gripper"
  "stop"       -> abort current task

Place zones (positions.yaml color_sortting):
  left   = target_3 = [-0.089,  0.237, 0.030]
  center = target_2 = [-0.016,  0.241, 0.030]
  right  = target_1 = [ 0.054,  0.243, 0.030]
"""

import os, sys, time, queue, threading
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
    print(f'[VoicePickPlace] WARNING: {_e}')

# Config
CFG_DIR        = '/home/jetson/Documents/ros2_ws/ros2_ws/src/app/config'
TRANSFORM_YAML = os.path.join(CFG_DIR, 'transform.yaml')
LAB_YAML       = os.path.join(CFG_DIR, 'lab_config.yaml')
POSITIONS_YAML = os.path.join(CFG_DIR, 'positions.yaml')

# Arm constants (from color_sorting_node.py)
PICK_PITCH    = 80
GRIPPER_OPEN  = 200
GRIPPER_CLOSE = 600

# Scan pose: arm looking down at table, gripper open
# (same as init_process in color_sorting_node.py)
SCAN_POSE = ((1, 500), (2, 560), (3, 130), (4, 115), (5, 500), (10, GRIPPER_OPEN))

# Intermediate carry pose after pick, before place (from color_sorting_node.py pick())
CARRY_POSE = ((1, 500), (2, 610), (3, 70), (4, 140), (5, 500))

# Place zones from positions.yaml color_sortting
PLACE_POSITIONS = {
    'left':   [-0.089,  0.237, 0.030],   # target_3
    'center': [-0.016,  0.241, 0.030],   # target_2
    'right':  [ 0.054,  0.243, 0.030],   # target_1
}

# Offset + scale from positions.yaml color_sortting (applied to detected pose)
POSE_OFFSET = [-0.012,  0.010, 0.002]
POSE_SCALE  = [ 1.02,   1.15,  1.0  ]

MIN_CONTOUR_AREA = 500
STABLE_FRAMES    = 30


def _parse_voice(text):
    """Return (color, place_zone|None) or None."""
    t = text.lower()
    color = next((c for c in ('red', 'blue', 'green') if c in t), None)
    if color is None:
        return None
    place = None
    for z in ('left', 'right', 'center', 'centre'):
        if z in t:
            place = 'center' if z == 'centre' else z
            break
    return (color, place)


class VoicePickPlaceNode(Node):

    def __init__(self):
        super().__init__('voice_pick_place',
                         allow_undeclared_parameters=True,
                         automatically_declare_parameters_from_overrides=True)
        self.bridge       = CvBridge()
        self.image_queue  = queue.Queue(maxsize=2)
        self.running      = True
        self._busy        = False
        self._abort       = False
        self._cmd_lock    = threading.Lock()
        self._pending_cmd = None

        self.K                 = None
        self.extristric        = None
        self.white_area_center = None

        # Load transform.yaml
        try:
            with open(TRANSFORM_YAML) as f:
                cfg = yaml.safe_load(f)
            ext = np.array(cfg['extristric'])
            wap = np.array(cfg['white_area_pose_world'])
            tvec, rmat = common.extristric_plane_shift(
                np.array(ext[:1]).reshape((3, 1)), np.array(ext[1:]), 0.030)
            self.extristric        = (tvec, rmat)
            self.white_area_center = wap.reshape(4, 4)
            self.get_logger().info('[VoicePickPlace] transform.yaml loaded OK')
        except Exception as e:
            self.get_logger().error(f'[VoicePickPlace] transform.yaml: {e}')

        # Load LAB ranges
        self._lab_ranges = {}
        try:
            lab = yaml.safe_load(open(LAB_YAML))
            for col, bounds in lab['/**']['ros__parameters']['color_range_list'].items():
                self._lab_ranges[col] = (
                    np.array(bounds['min'], dtype=np.uint8),
                    np.array(bounds['max'], dtype=np.uint8))
            self.get_logger().info(f'[VoicePickPlace] LAB ranges: {list(self._lab_ranges)}')
        except Exception as e:
            self.get_logger().error(f'[VoicePickPlace] lab_config: {e}')
            self._lab_ranges = {
                'red':   (np.array([20, 150, 100]), np.array([255, 255, 255])),
                'green': (np.array([30,   0,   0]), np.array([255, 120, 255])),
                'blue':  (np.array([11, 105,  59]), np.array([172, 178, 119])),
            }

        cb = ReentrantCallbackGroup()
        self.create_subscription(Image,      '/depth_cam/rgb/image_raw',      self._image_cb,      1,  callback_group=cb)
        self.create_subscription(CameraInfo, '/depth_cam/depth/camera_info',  self._cam_info_cb,   1,  callback_group=cb)
        self.create_subscription(String,     '/asr_node/voice_words',         self._voice_cb,      10, callback_group=cb)

        self._status_pub = self.create_publisher(String, '/arm_status', 10)

        if HW_OK:
            self._joints_pub = self.create_publisher(ServosPosition, '/servo_controller', 1)
            self._kin_client = self.create_client(SetRobotPose, '/kinematics/set_pose_target')
            self.get_logger().info('[VoicePickPlace] Waiting for kinematics...')
            if self._kin_client.wait_for_service(timeout_sec=10.0):
                self.get_logger().info('[VoicePickPlace] Kinematics ready OK')
            else:
                self.get_logger().warn('[VoicePickPlace] Kinematics not found - DRY-RUN')
                self._kin_client = None
            # Start at scan pose
            set_servo_position(self._joints_pub, 1.0, SCAN_POSE)
            time.sleep(1.2)

        threading.Thread(target=self._main_loop, daemon=True).start()
        self.get_logger().info('[VoicePickPlace] Ready. Say "hello hi wonder" then your command.')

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
            self.get_logger().info('[VoicePickPlace] Camera intrinsics OK')

    def _voice_cb(self, msg: String):
        text = msg.data.strip()
        if not text:
            return
        IGNORE = ('no_result', '[unk]', 'wake-up-success', '休眠', 'no result')
        if any(tok in text for tok in IGNORE) or '唤醒成功' in text:
            if '唤醒' in text or 'wake-up-success' in text:
                self.get_logger().info(
                    '\033[1;33m[Voice] Awake! Say your command now '
                    '(e.g. "pick red place left")\033[0m')
            return
        if text == 'speak_now':
            self.get_logger().info(
                '\033[1;33m[Voice] Say your command! e.g. "pick red", "pick blue place left"\033[0m')
            return

        t = text.lower()
        self.get_logger().info(f'[Voice] heard: "{text}"')
        with self._cmd_lock:
            if 'stop' in t or 'abort' in t:
                self._abort = True
                self._pending_cmd = None
                return
            if 'home' in t or 'scan' in t:
                self._pending_cmd = 'home'
                return
            if 'open' in t and 'gripper' in t:
                self._pending_cmd = 'open_gripper'
                return
            if 'close' in t and 'gripper' in t:
                self._pending_cmd = 'close_gripper'
                return
            parsed = _parse_voice(t)
            if parsed:
                self._pending_cmd = parsed
                color, place = parsed
                self.get_logger().info(
                    f'\033[1;32m[Voice] Queued: pick {color}'
                    f'{" place " + place if place else ""}\033[0m')
            else:
                self.get_logger().warn(f'[Voice] Not understood: "{text}"')
                self._pub_status('not_understood')

    # ── Vision helpers ────────────────────────────────────────────────────────
    def _detect_color(self, bgr, color):
        if color not in self._lab_ranges:
            return None
        lo, hi = self._lab_ranges[color]
        lab  = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        mask = cv2.inRange(lab, lo, hi)
        k    = np.ones((5, 5), np.uint8)
        mask = cv2.erode(mask, k, iterations=1)
        mask = cv2.dilate(mask, k, iterations=2)
        ctrs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = [c for c in ctrs if cv2.contourArea(c) > MIN_CONTOUR_AREA]
        if not valid:
            return None
        largest = max(valid, key=cv2.contourArea)
        M = cv2.moments(largest)
        if M['m00'] == 0:
            return None
        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])
        return (cx, cy, largest, cv2.contourArea(largest))

    def _pixel_to_world(self, cx, cy):
        """
        Mirrors color_sorting_node.py get_color_callback pixel->world conversion
        including offset+scale from positions.yaml color_sortting.
        """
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
        # Apply offset + scale (color_sortting from positions.yaml)
        for i in range(3):
            pose_t[i] = (pose_t[i] + POSE_OFFSET[i]) * POSE_SCALE[i]
        return pose_t

    # ── Main vision loop ──────────────────────────────────────────────────────
    def _main_loop(self):
        CBGR = {'red': (0, 0, 255), 'blue': (255, 0, 0), 'green': (0, 200, 0)}
        while self.running and rclpy.ok():
            try:
                bgr = self.image_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            result = bgr.copy()
            h, w = bgr.shape[:2]
            for color in ('red', 'blue', 'green'):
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
                cv2.putText(result, 'READY  say: pick red/blue/green [place left/right/center]',
                            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            if self.K is None:
                cv2.putText(result, 'Waiting for camera...', (10, h-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            cv2.imshow('Voice Pick & Place', result)
            cv2.waitKey(1)

            with self._cmd_lock:
                cmd = self._pending_cmd
                self._pending_cmd = None
            if cmd and not self._busy:
                self._abort = False
                threading.Thread(target=self._dispatch, args=(cmd,), daemon=True).start()
            elif cmd:
                self.get_logger().warn('[VoicePickPlace] Still busy, command ignored')

    # ── Dispatcher ────────────────────────────────────────────────────────────
    def _dispatch(self, cmd):
        self._busy = True
        try:
            if cmd == 'home':
                self._go_scan()
            elif cmd == 'open_gripper':
                self._set_gripper(GRIPPER_OPEN)
            elif cmd == 'close_gripper':
                self._set_gripper(GRIPPER_CLOSE)
            elif isinstance(cmd, tuple):
                color, place_zone = cmd
                self._pick_and_place(color, place_zone)
        except Exception as e:
            self.get_logger().error(f'[VoicePickPlace] {e}')
        finally:
            self._busy = False
            self._pub_status('idle')

    # ── Full task ─────────────────────────────────────────────────────────────
    def _pick_and_place(self, color, place_zone):
        self.get_logger().info(
            f'\033[1;32m[Task] START  pick {color}'
            f'{" -> place " + place_zone if place_zone else ""}\033[0m')
        self._pub_status(f'picking_{color}')

        # 1. Go to scan position
        self.get_logger().info('[Task] 1. Scan position')
        if HW_OK:
            set_servo_position(self._joints_pub, 1.0, SCAN_POSE)
            time.sleep(1.5)

        # 2. Detect
        self.get_logger().info(f'[Task] 2. Detecting {color}...')
        detected = self._wait_stable(color)
        if detected is None:
            self.get_logger().error(f'[Task] No stable {color} found — abort')
            self._pub_status('no_detection')
            self._go_scan()
            return
        self.get_logger().info(f'[Task] {color} at {[round(v,4) for v in detected]}')

        # 3. Pick
        if not self._do_pick(detected):
            self._go_scan()
            return

        # 4. Place (if requested)
        if place_zone and place_zone in PLACE_POSITIONS:
            self._pub_status(f'placing_{place_zone}')
            self.get_logger().info(f'[Task] 4. Placing at {place_zone}...')
            self._do_place(PLACE_POSITIONS[place_zone])
        else:
            # Just open gripper at current position
            self._set_gripper(GRIPPER_OPEN)

        # 5. Return to scan
        self.get_logger().info('[Task] 5. Back to scan position')
        self._go_scan()
        self.get_logger().info(
            f'\033[1;32m[Task] DONE  pick {color} place {place_zone or "-"}\033[0m')
        self._pub_status('done')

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

    # ── Pick (mirrors color_sorting_node.py pick()) ───────────────────────────
    def _do_pick(self, pose_t):
        """
        Exact mirror of color_sorting_node.py pick():
          1. Above block (pose z+0.03) -> servos 1,2,3,4
          2. Lower to block (pose z)   -> servos 1,2,3,4
          3. Close gripper
          4. Lift (pose z+0.08)        -> servos 2,3,4 only
          5. Carry pose (arm raised, base centred)
        """
        if not HW_OK or self._kin_client is None:
            self.get_logger().info('[Pick] DRY-RUN')
            return True

        pose = list(pose_t)

        # 3a — move above
        self.get_logger().info('[Pick] 3a. Above block (z+0.03)')
        above = list(pose); above[2] += 0.03
        res = self._ik(above)
        if not res: return False
        d = res.pulse
        set_servo_position(self._joints_pub, 1.0,
                           ((1, d[0]), (2, d[1]), (3, d[2]), (4, d[3])))
        time.sleep(1.2)

        # 3b — lower to block
        self.get_logger().info('[Pick] 3b. Lower to block')
        res = self._ik(pose)
        if not res: return False
        d = res.pulse
        set_servo_position(self._joints_pub, 1.0,
                           ((1, d[0]), (2, d[1]), (3, d[2]), (4, d[3])))
        time.sleep(1.2)

        # 3c — close gripper
        self.get_logger().info('[Pick] 3c. Close gripper')
        set_servo_position(self._joints_pub, 1.0, ((10, GRIPPER_CLOSE),))
        time.sleep(1.0)

        # 3d — lift
        self.get_logger().info('[Pick] 3d. Lift (z+0.08)')
        lift = list(pose); lift[2] += 0.08
        res = self._ik(lift, yaw_range=[-180.0, 180.0])
        if not res: return False
        d = res.pulse
        set_servo_position(self._joints_pub, 1.0,
                           ((2, d[1]), (3, d[2]), (4, d[3])))
        time.sleep(1.2)

        # 3e — carry pose
        self.get_logger().info('[Pick] 3e. Carry pose')
        set_servo_position(self._joints_pub, 1.5, CARRY_POSE)
        time.sleep(1.8)
        return True

    # ── Place (mirrors color_sorting_node.py place()) ────────────────────────
    def _do_place(self, position):
        """
        Exact mirror of color_sorting_node.py place():
          1. Above drop zone (z+0.03) -> servo 1, then 2,3,4
          2. Lower to table  (z)      -> servos 1,2,3,4
          3. Open gripper
          4. Lift arm up
          5. Return base to 500
        """
        if not HW_OK or self._kin_client is None:
            self.get_logger().info(f'[Place] DRY-RUN at {position}')
            return

        pos = list(position)

        # 4a — move above drop zone
        self.get_logger().info('[Place] 4a. Above drop zone (z+0.03)')
        above = list(pos); above[2] += 0.03
        res = self._ik(above)
        if res and res.pulse:
            d = res.pulse
            set_servo_position(self._joints_pub, 1.0, ((1, d[0]),))
            time.sleep(1.0)
            set_servo_position(self._joints_pub, 1.0,
                               ((2, d[1]), (3, d[2]), (4, d[3])))
            time.sleep(1.0)

        # 4b — lower
        self.get_logger().info('[Place] 4b. Lower to drop position')
        res = self._ik(pos)
        if res and res.pulse:
            d = res.pulse
            set_servo_position(self._joints_pub, 2.0,
                               ((1, d[0]), (2, d[1]), (3, d[2]), (4, d[3])))
            time.sleep(2.2)

        # 4c — open gripper
        self.get_logger().info('[Place] 4c. Open gripper')
        set_servo_position(self._joints_pub, 1.0, ((10, GRIPPER_OPEN),))
        time.sleep(1.0)

        # 4d — lift arm
        self.get_logger().info('[Place] 4d. Lift arm')
        set_servo_position(self._joints_pub, 1.0,
                           ((2, 610), (3, 70), (4, 140), (5, 500), (10, GRIPPER_OPEN)))
        time.sleep(1.2)

        # 4e — return base
        self.get_logger().info('[Place] 4e. Return base to centre')
        set_servo_position(self._joints_pub, 1.0, ((1, 500),))
        time.sleep(1.2)

    # ── IK helper (mirrors color_sorting_node.py send_request) ───────────────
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


def main(args=None):
    rclpy.init(args=args)
    node = VoicePickPlaceNode()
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
