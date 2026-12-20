#!/usr/bin/env python3
import json
import math
import select
import sys
import termios
import threading
import time
import tty
from threading import Lock

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from servo_controller_msgs.msg import ServosPosition
from kinematics_msgs.srv import GetRobotPose, SetRobotPose
from kinematics.kinematics_control import set_pose_target
from kinematics.transform import qua2rpy
from servo_controller.bus_servo_control import set_servo_position


HOME_POSE = [0.11, 0.0, 0.07]
HOME_PITCH = 85.0
GRIPPER_OPEN = 200
GRIPPER_CLOSE = 600
HOME_SERVO_POSE = ((1, 500), (2, 560), (3, 130), (4, 115), (5, 500))
WORKSPACE_LIMITS = {
    'x': (-0.16, 0.22),
    'y': (-0.08, 0.34),
    'z': (0.01, 0.12),
}
ZONE_TARGETS = {
    'left':   [-0.085, 0.245, 0.055],
    'center': [-0.01,  0.245, 0.055],
    'right':  [0.055,  0.245, 0.055],
}


HELP_TEXT = """
Keyboard Teleop
---------------
w/s : x +/- step
a/d : y +/- step
r/f : z +/- step
i/k : pitch +/- step
1/2/3 : move to left/center/right zone
o   : open gripper
c   : close gripper
h   : home pose
p   : print current state
q   : quit
"""


class VlaKeyboardTeleopNode(Node):
    def __init__(self):
        super().__init__('vla_keyboard_teleop')
        self.action_pub = self.create_publisher(String, '/vla/action', 20)
        self.joints_pub = self.create_publisher(ServosPosition, '/servo_controller', 1)
        self.kin_client = self.create_client(SetRobotPose, '/kinematics/set_pose_target')
        self.pose_client = self.create_client(GetRobotPose, '/kinematics/get_current_pose')

        self.declare_parameter('step_xyz', 0.005)
        self.declare_parameter('step_pitch', 2.0)
        self.declare_parameter('home_x', HOME_POSE[0])
        self.declare_parameter('home_y', HOME_POSE[1])
        self.declare_parameter('home_z', HOME_POSE[2])
        self.declare_parameter('home_pitch', HOME_PITCH)

        self.step_xyz = float(self.get_parameter('step_xyz').value)
        self.step_pitch = float(self.get_parameter('step_pitch').value)
        self.pose = [
            float(self.get_parameter('home_x').value),
            float(self.get_parameter('home_y').value),
            float(self.get_parameter('home_z').value),
        ]
        self.pitch = float(self.get_parameter('home_pitch').value)
        self.gripper = GRIPPER_OPEN
        self.running = True
        self.motion_lock = Lock()
        self.pose_initialized = False

        self.get_logger().info('Waiting for /kinematics/set_pose_target ...')
        self.kin_client.wait_for_service()
        self.get_logger().info('Waiting for /kinematics/get_current_pose ...')
        self.pose_client.wait_for_service()
        self._go_home()
        self.get_logger().info(HELP_TEXT)

    def _publish_action(self, action_type, **payload):
        msg = String()
        data = {
            'timestamp': round(time.time(), 3),
            'action_type': action_type,
            **payload,
        }
        msg.data = json.dumps(data, ensure_ascii=True)
        self.action_pub.publish(msg)

    def _wait_for_future(self, future, timeout_sec=3.0):
        deadline = time.time() + timeout_sec
        while time.time() < deadline and not future.done():
            time.sleep(0.01)
        if not future.done():
            return None
        return future.result()

    def _sync_from_robot(self):
        result = self._wait_for_future(self.pose_client.call_async(GetRobotPose.Request()), timeout_sec=1.5)
        if result is None or not result.success:
            return False

        pose = [
            float(result.pose.position.x),
            float(result.pose.position.y),
            float(result.pose.position.z),
        ]
        try:
            _, pitch, _ = qua2rpy(result.pose.orientation)
        except ValueError:
            q = result.pose.orientation
            sinp = 2.0 * (q.w * q.y - q.x * q.z)
            sinp = max(-1.0, min(1.0, sinp))
            pitch = math.degrees(math.asin(sinp))
        pitch = max(-90.0, min(90.0, float(pitch)))

        # Ignore obviously unsafe/invalid sync values returned right after startup.
        if not self._pose_is_safe(pose):
            self.get_logger().warn(
                f'Ignoring unsafe robot pose sync: pose={tuple(round(v, 4) for v in pose)} pitch={pitch:.2f}'
            )
            return False

        self.pose = pose
        self.pitch = pitch
        self.pose_initialized = True
        return True

    def _pitch_range_for_target(self, target_pitch):
        low = max(-90.0, target_pitch - 8.0)
        high = min(90.0, target_pitch + 8.0)
        if low > high:
            low, high = high, low
        return [low, high]

    def _pose_is_safe(self, pose):
        return (
            WORKSPACE_LIMITS['x'][0] <= pose[0] <= WORKSPACE_LIMITS['x'][1]
            and WORKSPACE_LIMITS['y'][0] <= pose[1] <= WORKSPACE_LIMITS['y'][1]
            and WORKSPACE_LIMITS['z'][0] <= pose[2] <= WORKSPACE_LIMITS['z'][1]
        )

    def _clamp_target(self, target):
        return [
            max(WORKSPACE_LIMITS['x'][0], min(WORKSPACE_LIMITS['x'][1], target[0])),
            max(WORKSPACE_LIMITS['y'][0], min(WORKSPACE_LIMITS['y'][1], target[1])),
            max(WORKSPACE_LIMITS['z'][0], min(WORKSPACE_LIMITS['z'][1], target[2])),
        ]

    def _move_pose(self, dx=0.0, dy=0.0, dz=0.0, dpitch=0.0):
        if not self.motion_lock.acquire(blocking=False):
            return
        try:
            if not self.pose_initialized:
                self._sync_from_robot()
            elif dpitch != 0.0:
                # Pitch changes are more sensitive, so resync before solving them.
                self._sync_from_robot()

            target = self._clamp_target([
                self.pose[0] + dx,
                self.pose[1] + dy,
                self.pose[2] + dz,
            ])
            pitch = self.pitch + dpitch
            request = set_pose_target(target, pitch, self._pitch_range_for_target(pitch), 1.0)
            result = self._wait_for_future(self.kin_client.call_async(request))
            if result is None or not result.pulse:
                self.get_logger().warn(f'IK failed for target={target}, pitch={pitch}')
                return

            servo_data = result.pulse
            set_servo_position(
                self.joints_pub,
                0.2,
                ((1, servo_data[0]), (2, servo_data[1]), (3, servo_data[2]), (4, servo_data[3])),
            )
            time.sleep(0.22)

            self.pose = target
            self.pitch = pitch
            self._publish_action(
                'cartesian_delta',
                dx=round(dx, 4),
                dy=round(dy, 4),
                dz=round(dz, 4),
                dpitch=round(dpitch, 3),
                target_pose=[round(v, 4) for v in self.pose],
                target_pitch=round(self.pitch, 3),
            )
        finally:
            self.motion_lock.release()

    def _move_to_named_zone(self, zone_name):
        if not self.motion_lock.acquire(blocking=False):
            return
        try:
            target = self._clamp_target(ZONE_TARGETS[zone_name])
            pitch = HOME_PITCH
            request = set_pose_target(target, pitch, self._pitch_range_for_target(pitch), 1.0)
            result = self._wait_for_future(self.kin_client.call_async(request))
            if result is None or not result.pulse:
                self.get_logger().warn(f'IK failed for zone={zone_name}, target={target}, pitch={pitch}')
                return

            servo_data = result.pulse
            set_servo_position(
                self.joints_pub,
                0.8,
                ((1, servo_data[0]), (2, servo_data[1]), (3, servo_data[2]), (4, servo_data[3])),
            )
            time.sleep(0.9)
            self.pose = target
            self.pitch = pitch
            self.pose_initialized = True
            self._publish_action(
                'named_zone',
                zone=zone_name,
                target_pose=[round(v, 4) for v in self.pose],
                target_pitch=round(self.pitch, 3),
            )
        finally:
            self.motion_lock.release()

    def _set_gripper(self, value):
        self.gripper = value
        set_servo_position(self.joints_pub, 0.5, ((10, value),))
        self._publish_action('gripper', value=value)

    def _go_home(self):
        home = [
            float(self.get_parameter('home_x').value),
            float(self.get_parameter('home_y').value),
            float(self.get_parameter('home_z').value),
        ]
        pitch = float(self.get_parameter('home_pitch').value)
        request = set_pose_target(home, pitch, self._pitch_range_for_target(pitch), 1.0)
        result = self._wait_for_future(self.kin_client.call_async(request))
        if result and result.pulse:
            servo_data = result.pulse
            set_servo_position(
                self.joints_pub,
                0.8,
                ((1, servo_data[0]), (2, servo_data[1]), (3, servo_data[2]), (4, servo_data[3])),
            )
            time.sleep(0.9)
            self.pose = home
            self.pitch = pitch
            self.pose_initialized = True
            self._publish_action('home', target_pose=[round(v, 4) for v in self.pose], target_pitch=self.pitch)
        else:
            # Fall back to the known-safe scan-style servo posture used elsewhere in the workspace.
            set_servo_position(self.joints_pub, 1.0, HOME_SERVO_POSE)
            time.sleep(1.1)
            self.pose = home
            self.pitch = pitch
            self.pose_initialized = True
            self.get_logger().warn('IK home failed, using servo-based home fallback')
            self._publish_action('home_fallback', target_pose=[round(v, 4) for v in self.pose], target_pitch=self.pitch)
        self._set_gripper(GRIPPER_OPEN)

    def _print_state(self):
        self._sync_from_robot()
        self.get_logger().info(
            f'pose={tuple(round(v, 4) for v in self.pose)} pitch={self.pitch:.2f} gripper={self.gripper}'
        )

    def run(self):
        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            while self.running and rclpy.ok():
                ready, _, _ = select.select([sys.stdin], [], [], 0.1)
                if not ready:
                    continue
                key = sys.stdin.read(1)
                if key == 'q':
                    self.running = False
                    break
                if key == 'w':
                    self._move_pose(dx=self.step_xyz)
                elif key == 's':
                    self._move_pose(dx=-self.step_xyz)
                elif key == 'a':
                    self._move_pose(dy=self.step_xyz)
                elif key == 'd':
                    self._move_pose(dy=-self.step_xyz)
                elif key == 'r':
                    self._move_pose(dz=self.step_xyz)
                elif key == 'f':
                    self._move_pose(dz=-self.step_xyz)
                elif key == 'i':
                    self._move_pose(dpitch=self.step_pitch)
                elif key == 'k':
                    self._move_pose(dpitch=-self.step_pitch)
                elif key == '1':
                    self._move_to_named_zone('left')
                elif key == '2':
                    self._move_to_named_zone('center')
                elif key == '3':
                    self._move_to_named_zone('right')
                elif key == 'o':
                    self._set_gripper(GRIPPER_OPEN)
                elif key == 'c':
                    self._set_gripper(GRIPPER_CLOSE)
                elif key == 'h':
                    self._go_home()
                elif key == 'p':
                    self._print_state()
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def main(args=None):
    rclpy.init(args=args)
    node = VlaKeyboardTeleopNode()
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()
    try:
        node.run()
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
