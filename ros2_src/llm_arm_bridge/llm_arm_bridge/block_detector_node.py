#!/usr/bin/env python3
# encoding: utf-8
"""
block_detector_node.py

Real-time color block detector — mirrors the proven approach from
hand_gesture_pick_place.py (simple YAML calibration, raw K, full-image LAB detection).

Subscribes : /depth_cam/rgb/image_raw     (sensor_msgs/Image)
             /depth_cam/depth/camera_info (sensor_msgs/CameraInfo)

Services   : /get_block_position/red   }  std_srvs/Trigger
             /get_block_position/blue  }  response.success = found
             /get_block_position/green }  response.message = "[x,y,z]" or "[]"

Publishes  : /detected_block_positions (std_msgs/String  JSON)
             ~/image_result            (sensor_msgs/Image  debug view)
"""

import json
import math
import os
import sys
import threading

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
from std_srvs.srv import Trigger

# ── SDK (same as hand_gesture_pick_place.py) ──────────────────────────────────
sys.path.insert(0, '/home/jetson/Documents/ros2_ws/ros2_ws/install/sdk/lib/python3.10/site-packages')
try:
    from sdk import common
    SDK_OK = True
except ImportError:
    SDK_OK = False

# ── Config paths ──────────────────────────────────────────────────────────────
CFG_DIR        = '/home/jetson/Documents/ros2_ws/ros2_ws/src/app/config'
TRANSFORM_YAML = os.path.join(CFG_DIR, 'transform.yaml')
LAB_YAML       = os.path.join(CFG_DIR, 'lab_config.yaml')
POSITIONS_YAML = os.path.join(CFG_DIR, 'positions.yaml')

# ── Tuning ────────────────────────────────────────────────────────────────────
MIN_AREA               = 500
MAX_AREA               = 7000
DETECTION_STABLE_FRAMES = 6   # consecutive frames before position is accepted


class BlockDetectorNode(Node):

    def __init__(self):
        super().__init__('block_detector')
        self._lock  = threading.Lock()
        self.bridge = CvBridge()

        # Camera intrinsic — filled once from /camera_info
        self.K = None

        # Calibration — loaded at __init__ from YAML (same as hand_gesture_pick_place)
        self.extristric        = None
        self.white_area_center = None

        # Detection state
        self.detections    = {'red': None, 'blue': None, 'green': None}
        self._stable_count = {'red': 0,    'blue': 0,    'green': 0}
        self._pending      = {'red': None, 'blue': None, 'green': None}

        # ── Load YAML calibration (identical to hand_gesture_pick_place) ──────
        if not SDK_OK:
            self.get_logger().error('[BlockDetector] sdk.common not available — detection disabled.')
        else:
            try:
                with open(TRANSFORM_YAML, 'r') as f:
                    config = yaml.safe_load(f)
                extristric_raw        = np.array(config['extristric'])
                white_area_pose_world = np.array(config['white_area_pose_world'])
                tvec = extristric_raw[:1]
                rmat = extristric_raw[1:]
                tvec, rmat = common.extristric_plane_shift(
                    np.array(tvec).reshape((3, 1)), np.array(rmat), 0.030)
                self.extristric        = (tvec, rmat)
                self.white_area_center = white_area_pose_world.reshape(4, 4)
                self.get_logger().info('[BlockDetector] Calibration loaded from YAML \u2713')
            except Exception as e:
                self.get_logger().error(f'[BlockDetector] Failed to load transform.yaml: {e}')

        # ── Load LAB color ranges ─────────────────────────────────────────────
        try:
            lab_cfg = yaml.safe_load(open(LAB_YAML))
            self._color_ranges = lab_cfg['/**']['ros__parameters']['color_range_list']
        except Exception as e:
            self.get_logger().error(f'[BlockDetector] lab_config.yaml: {e}')
            self._color_ranges = {}

        # ── Load offset / scale corrections ───────────────────────────────────
        try:
            pos_cfg      = yaml.safe_load(open(POSITIONS_YAML))
            self._offset = tuple(pos_cfg['color_sortting']['offset'])
            self._scale  = tuple(pos_cfg['color_sortting']['scale'])
        except Exception as e:
            self.get_logger().warn(f'[BlockDetector] positions.yaml: {e} — using identity')
            self._offset = (0.0, 0.0, 0.0)
            self._scale  = (1.0, 1.0, 1.0)

        # ── ROS interfaces ────────────────────────────────────────────────────
        cb = ReentrantCallbackGroup()

        self.create_subscription(
            CameraInfo, '/depth_cam/depth/camera_info',
            self._camera_info_cb, 1, callback_group=cb)

        self.create_subscription(
            Image, '/depth_cam/rgb/image_raw',
            self._image_cb, 1, callback_group=cb)

        self._pos_pub = self.create_publisher(String, '/detected_block_positions', 1)
        self._dbg_pub = self.create_publisher(Image, '~/image_result', 1)

        for color in ('red', 'blue', 'green'):
            self.create_service(
                Trigger, f'/get_block_position/{color}',
                lambda req, res, c=color: self._color_srv(req, res, c),
                callback_group=cb)

        self.get_logger().info(
            '\033[1;32m[BlockDetector] Ready — waiting for camera...\033[0m')

    # ── Service handler ───────────────────────────────────────────────────────

    def _color_srv(self, request, response, color):
        with self._lock:
            pos = self.detections.get(color)
        if pos is not None:
            response.success = True
            response.message = json.dumps(pos)
        else:
            response.success = False
            response.message = '[]'
        return response

    # ── Camera info — store raw K (identical to hand_gesture_pick_place) ──────

    def _camera_info_cb(self, msg):
        with self._lock:
            if self.K is not None:
                return
            self.K = np.matrix(msg.k).reshape(1, -1, 3)
        self.get_logger().info(
            '\033[1;32m[BlockDetector] Camera intrinsics loaded \u2713 — detecting blocks.\033[0m')

    # ── Pixel-to-world (exact copy of hand_gesture_pick_place.pixel_to_world) ─

    def _pixel_to_world(self, cx, cy):
        tvec, rmat = self.extristric
        proj = np.row_stack((
            np.column_stack((rmat, tvec)),
            np.array([[0, 0, 0, 1]])
        ))
        world_pose = common.pixels_to_world([[cx, cy]], self.K, proj)[0]
        world_pose[1] = -world_pose[1]
        world_pose[2] = 0.01
        world_pose = np.matmul(
            self.white_area_center,
            common.xyz_euler_to_mat(world_pose, (0, 0, 0))
        )
        world_pose[2] = 0.01
        pose_t, _ = common.mat_to_xyz_euler(world_pose)

        # offset / scale from positions.yaml
        for i in range(3):
            pose_t[i] = (pose_t[i] + self._offset[i]) * self._scale[i]

        # gravity droop compensation (same as object_sortting)
        pose_t[2] += (math.sqrt(pose_t[1]**2 + pose_t[0]**2) - 0.15) / 0.20 * 0.025

        return list(pose_t[:3])

    # ── Image callback ────────────────────────────────────────────────────────

    def _image_cb(self, ros_image):
        if not SDK_OK:
            return

        with self._lock:
            if self.K is None or self.extristric is None or self.white_area_center is None:
                return

        try:
            bgr = self.bridge.imgmsg_to_cv2(ros_image, 'bgr8')
        except Exception as e:
            self.get_logger().warn(f'[BlockDetector] imgmsg_to_cv2: {e}')
            return

        result_img = bgr.copy()
        image_lab  = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)

        COLOR_BGR = {'red': (0, 0, 255), 'green': (0, 255, 0), 'blue': (255, 0, 0)}
        found_this_frame = {'red': None, 'blue': None, 'green': None}

        for color in ('red', 'green', 'blue'):
            cr = self._color_ranges.get(color)
            if cr is None:
                continue

            mask = cv2.inRange(image_lab, tuple(cr['min']), tuple(cr['max']))
            k3   = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            mask = cv2.erode(mask, k3, iterations=1)
            mask = cv2.dilate(mask, k3, iterations=2)

            contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]

            best_area, best_center = 0, None
            for c in contours:
                area = math.fabs(cv2.contourArea(c))
                if MIN_AREA <= area <= MAX_AREA and area > best_area:
                    best_area = area
                    (px, py), _ = cv2.minEnclosingCircle(c)
                    best_center = (px, py)
                    cv2.drawContours(result_img, [c], -1, COLOR_BGR[color], 2)

            if best_center is not None:
                cv2.circle(result_img,
                           (int(best_center[0]), int(best_center[1])),
                           8, COLOR_BGR[color], -1)
                cv2.putText(result_img, color,
                            (int(best_center[0]) + 10, int(best_center[1])),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_BGR[color], 2)
                found_this_frame[color] = best_center

        with self._lock:
            for color in ('red', 'green', 'blue'):
                fc = found_this_frame[color]
                if fc is not None:
                    prev = self._pending[color]
                    if (prev is not None
                            and abs(prev[0] - fc[0]) < 20
                            and abs(prev[1] - fc[1]) < 20):
                        self._stable_count[color] += 1
                    else:
                        self._stable_count[color] = 1
                    self._pending[color] = fc
                    if self._stable_count[color] >= DETECTION_STABLE_FRAMES:
                        try:
                            pos = self._pixel_to_world(fc[0], fc[1])
                            if self.detections[color] != pos:
                                self.get_logger().info(
                                    f'[BlockDetector] {color} @ '
                                    f'{[round(v, 4) for v in pos]}')
                            self.detections[color] = pos
                        except Exception as e:
                            self.get_logger().warn(
                                f'[BlockDetector] pixel_to_world error: {e}')
                else:
                    self._stable_count[color] = 0
                    self._pending[color]       = None
                    self.detections[color]     = None

            payload = {k: v for k, v in self.detections.items() if v is not None}

        self._pos_pub.publish(String(data=json.dumps(payload)))
        try:
            self._dbg_pub.publish(self.bridge.cv2_to_imgmsg(result_img, 'bgr8'))
        except Exception:
            pass

        # Show live window — same as hand_gesture_pick_place.py
        try:
            cv2.imshow('Block Detector', result_img)
            cv2.waitKey(1)
        except Exception:
            pass


def main(args=None):
    rclpy.init(args=args)
    node = BlockDetectorNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
