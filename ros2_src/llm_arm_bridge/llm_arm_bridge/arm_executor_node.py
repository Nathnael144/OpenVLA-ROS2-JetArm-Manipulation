#!/usr/bin/env python3
# encoding: utf-8
"""
Arm Executor Node
------------------
Subscribes to /arm_task (JSON array of command strings from llm_arm_node).
Translates each command into real JetArm servo + kinematics actions.

Supported commands:
  HOME          — return arm to safe resting position
  OPEN_GRIPPER  — open gripper (servo 10 → 200)
  CLOSE_GRIPPER — close gripper (servo 10 → 600)
  PICK_RED      — move to red-zone pick position and grasp
  PICK_BLUE     — move to blue-zone pick position and grasp
  PLACE_LEFT    — carry to left drop zone and release
  PLACE_RIGHT   — carry to right drop zone and release
  PLACE_CENTER  — carry to center drop zone and release

Interfaces used (same as existing color_sorting_node.py):
  Publisher : /servo_controller   (servo_controller_msgs/ServosPosition)
  Service   : /kinematics/set_pose_target  (kinematics_msgs/SetRobotPose)
"""

import json
import time
import threading
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger
from rclpy.callback_groups import ReentrantCallbackGroup

# These packages are already in the workspace
try:
    from servo_controller_msgs.msg import ServosPosition
    from kinematics_msgs.srv import SetRobotPose
    from kinematics.kinematics_control import set_pose_target
    from servo_controller.bus_servo_control import set_servo_position
    HW_AVAILABLE = True
except ImportError:
    HW_AVAILABLE = False


# ─── Arm positions (metres, from color_sorting_node.py) ──────────────────────
HOME_SERVOS   = ((1, 500), (2, 560), (3, 130), (4, 115), (5, 500), (10, 200))
PICK_PITCH    = 80          # degrees
GRIPPER_OPEN  = 200
GRIPPER_CLOSE = 600

# Fallback pick-up positions — used ONLY when block_detector cannot find the block
PICK_POSITIONS_FALLBACK = {
    'PICK_RED':   [0.055,  0.20,  0.015],
    'PICK_BLUE':  [-0.085, 0.20,  0.015],
    'PICK_GREEN': [-0.01,  0.20,  0.015],
}

# Block detector service names (from block_detector_node.py)
DETECTOR_SERVICES = {
    'PICK_RED':   '/get_block_position/red',
    'PICK_BLUE':  '/get_block_position/blue',
    'PICK_GREEN': '/get_block_position/green',
}

# Drop / place positions (from TARGET_POSITION in color_sorting_node.py)
PLACE_POSITIONS = {
    'PLACE_LEFT':   [-0.085, 0.245, 0.015],
    'PLACE_CENTER': [-0.01,  0.245, 0.015],
    'PLACE_RIGHT':  [0.055,  0.245, 0.015],
}
# ─────────────────────────────────────────────────────────────────────────────


class ArmExecutorNode(Node):
    def __init__(self):
        super().__init__('arm_executor')

        self._lock = threading.Lock()
        self._busy = False

        cb_group = ReentrantCallbackGroup()

        self._sub = self.create_subscription(
            String, '/arm_task', self._on_task, 10,
            callback_group=cb_group)

        self._status_pub = self.create_publisher(String, '/arm_status', 10)

        if HW_AVAILABLE:
            self._joints_pub = self.create_publisher(ServosPosition, '/servo_controller', 1)
            self._kin_client = self.create_client(SetRobotPose, '/kinematics/set_pose_target')

            self.get_logger().info('Waiting for kinematics service...')
            kin_ok = self._kin_client.wait_for_service(timeout_sec=5.0)
            if kin_ok:
                self.get_logger().info('Kinematics service ready.')
            else:
                self.get_logger().warn(
                    'Kinematics service NOT found — arm will run in DRY-RUN mode.')
                self._kin_client = None
        else:
            self._joints_pub  = None
            self._kin_client  = None
            self.get_logger().warn(
                'Hardware packages not found — running in DRY-RUN (simulation) mode.')

        # ── Block detector clients (optional — live position lookup) ──────────
        self._detector_clients = {}
        for cmd, srv_name in DETECTOR_SERVICES.items():
            client = self.create_client(Trigger, srv_name, callback_group=cb_group)
            # Store immediately — cmd_pick will wait up to 4s for the service at pick time
            self._detector_clients[cmd] = client
            if client.wait_for_service(timeout_sec=5.0):
                self.get_logger().info(f'Block detector available for {cmd} ✓')
            else:
                self.get_logger().warn(
                    f'Block detector not ready yet for {cmd} — will retry at pick time.')

        self.get_logger().info('Arm Executor ready. Listening on /arm_task')

    # ── helpers ──────────────────────────────────────────────────────────────

    def _pub_status(self, msg: str):
        self._status_pub.publish(String(data=msg))
        self.get_logger().info(f'[status] {msg}')

    def _send_request(self, client, msg):
        future = client.call_async(msg)
        while rclpy.ok():
            if future.done():
                return future.result()
            time.sleep(0.01)

    def _move_to_pose(self, position: list, pitch: float = PICK_PITCH) -> list | None:
        """Call kinematics service and return servo pulse list, or None in dry-run."""
        if self._kin_client is None:
            self.get_logger().info(f'[DRY-RUN] move to {position}')
            return None
        msg = set_pose_target(position, pitch, [-90.0, 90.0], 1.0)
        res = self._send_request(self._kin_client, msg)
        return res.pulse if res else None

    def _drive_servos(self, duration: float, positions: tuple):
        if self._joints_pub is None:
            self.get_logger().info(f'[DRY-RUN] servos {positions} dur={duration}')
            return
        set_servo_position(self._joints_pub, duration, positions)

    # ── command primitives ────────────────────────────────────────────────────

    def cmd_home(self):
        self._pub_status('EXECUTING: HOME')
        self._drive_servos(1.5, HOME_SERVOS)
        time.sleep(1.5)
        self._pub_status('DONE: HOME')

    def cmd_open_gripper(self):
        self._pub_status('EXECUTING: OPEN_GRIPPER')
        self._drive_servos(0.5, ((10, GRIPPER_OPEN),))
        time.sleep(0.6)
        self._pub_status('DONE: OPEN_GRIPPER')

    def cmd_close_gripper(self):
        self._pub_status('EXECUTING: CLOSE_GRIPPER')
        self._drive_servos(0.5, ((10, GRIPPER_CLOSE),))
        time.sleep(0.6)
        self._pub_status('DONE: CLOSE_GRIPPER')

    def cmd_pick(self, cmd: str):
        # ── 1. Get real block position from detector (or fallback) ────────────
        pos = None
        if cmd in self._detector_clients:
            try:
                future = self._detector_clients[cmd].call_async(Trigger.Request())
                deadline = time.time() + 4.0
                while not future.done() and time.time() < deadline:
                    time.sleep(0.05)
                if future.done() and future.result() and future.result().success:
                    pos = json.loads(future.result().message)
                    self.get_logger().info(
                        f'[Detector] Live position for {cmd}: {pos}')
                else:
                    self.get_logger().warn(
                        f'[Detector] {cmd} not found in camera — using fallback position.')
            except Exception as e:
                self.get_logger().warn(f'[Detector] Service call failed: {e}')

        if pos is None:
            pos = list(PICK_POSITIONS_FALLBACK[cmd])
            self.get_logger().info(f'[Fallback] Using hardcoded position for {cmd}: {pos}')

        self._pub_status(f'EXECUTING: PICK ({cmd})')

        # 1. Open gripper
        self._drive_servos(0.5, ((10, GRIPPER_OPEN),))
        time.sleep(0.6)

        # 2. Move above pick position
        above = pos[:2] + [pos[2] + 0.04]
        pulse = self._move_to_pose(above)
        if pulse:
            self._drive_servos(1.0, tuple(zip([1, 2, 3, 4], pulse[:4])))
            time.sleep(1.2)

        # 3. Descend to pick position
        pulse = self._move_to_pose(pos)
        if pulse:
            self._drive_servos(1.0, tuple(zip([1, 2, 3, 4], pulse[:4])))
            time.sleep(1.2)

        # 4. Close gripper
        self._drive_servos(0.5, ((10, GRIPPER_CLOSE),))
        time.sleep(0.8)

        # 5. Lift back up
        pulse = self._move_to_pose(above)
        if pulse:
            self._drive_servos(1.0, tuple(zip([1, 2, 3, 4], pulse[:4])))
            time.sleep(1.2)

        self._pub_status(f'DONE: PICK ({cmd})')

    def cmd_place(self, cmd: str):
        pos = list(PLACE_POSITIONS[cmd])
        self._pub_status(f'EXECUTING: PLACE ({cmd})')

        above = pos[:2] + [pos[2] + 0.04]

        # 1. Move above place position
        pulse = self._move_to_pose(above)
        if pulse:
            self._drive_servos(1.0, ((1, pulse[0]),))
            time.sleep(1.0)
            self._drive_servos(1.0, tuple(zip([2, 3, 4], pulse[1:4])))
            time.sleep(1.2)

        # 2. Descend
        pulse = self._move_to_pose(pos)
        if pulse:
            self._drive_servos(1.5, tuple(zip([1, 2, 3, 4], pulse[:4])))
            time.sleep(1.6)

        # 3. Open gripper (release)
        self._drive_servos(0.5, ((10, GRIPPER_OPEN),))
        time.sleep(0.8)

        # 4. Return to home
        self.cmd_home()
        self._pub_status(f'DONE: PLACE ({cmd})')

    # ── dispatcher ────────────────────────────────────────────────────────────

    def _execute_plan(self, commands: list[str]):
        with self._lock:
            self._busy = True
        success = True
        try:
            for cmd in commands:
                cmd = cmd.upper().strip()
                self.get_logger().info(f'Executing: {cmd}')

                if cmd == 'HOME':
                    self.cmd_home()
                elif cmd == 'OPEN_GRIPPER':
                    self.cmd_open_gripper()
                elif cmd == 'CLOSE_GRIPPER':
                    self.cmd_close_gripper()
                elif cmd in PICK_POSITIONS_FALLBACK:
                    self.cmd_pick(cmd)
                elif cmd in PLACE_POSITIONS:
                    self.cmd_place(cmd)
                else:
                    self.get_logger().warn(f'Unknown command: {cmd}')
        except Exception as exc:
            self.get_logger().error(f'Plan execution error: {exc}')
            self._pub_status('FAIL')
            success = False
        finally:
            with self._lock:
                self._busy = False
            if success:
                self._pub_status('PLAN COMPLETE')

    def _on_task(self, msg: String):
        if self._busy:
            self.get_logger().warn('Arm is busy — ignoring new task.')
            self._pub_status('BUSY — task ignored')
            return

        try:
            commands = json.loads(msg.data)
            if not isinstance(commands, list):
                raise ValueError('Expected JSON array')
        except Exception as e:
            self.get_logger().error(f'Invalid /arm_task message: {e}')
            return

        self.get_logger().info(f'Received plan: {commands}')
        threading.Thread(target=self._execute_plan, args=(commands,), daemon=True).start()


def main(args=None):
    rclpy.init(args=args)
    node = ArmExecutorNode()
    try:
        rclpy.spin(node)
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
