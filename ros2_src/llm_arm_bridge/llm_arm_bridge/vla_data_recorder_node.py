#!/usr/bin/env python3
import csv
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger


class VlaDataRecorderNode(Node):
    def __init__(self):
        super().__init__('vla_data_recorder')
        self.declare_parameter('output_dir', '/tmp/jetarm_vla_dataset')
        self.declare_parameter('image_topic', '/depth_cam/rgb/image_raw')
        self.declare_parameter('camera_info_topic', '/depth_cam/depth/camera_info')
        self.declare_parameter('record_depth', False)
        self.declare_parameter('depth_topic', '/depth_cam/depth/image_raw')
        self.declare_parameter('joint_topic', '/joint_states')
        self.declare_parameter('summary_csv', '')

        self.output_dir = Path(str(self.get_parameter('output_dir').value))
        self.image_topic = str(self.get_parameter('image_topic').value)
        self.camera_info_topic = str(self.get_parameter('camera_info_topic').value)
        self.record_depth = bool(self.get_parameter('record_depth').value)
        self.depth_topic = str(self.get_parameter('depth_topic').value)
        self.joint_topic = str(self.get_parameter('joint_topic').value)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        summary_csv = str(self.get_parameter('summary_csv').value).strip()
        self.summary_csv = Path(summary_csv) if summary_csv else self.output_dir / 'episode_summary.csv'

        self.bridge = CvBridge()
        self.current_instruction = ''
        self.latest_image = None
        self.latest_depth = None
        self.latest_camera_info = None
        self.latest_joint_state = None
        self.recording = False
        self.episode_dir = None
        self.episode_started_at = None
        self.episode_steps = []
        self.step_index = 0

        self.create_subscription(Image, self.image_topic, self._image_cb, 1)
        self.create_subscription(CameraInfo, self.camera_info_topic, self._camera_info_cb, 10)
        if self.record_depth:
            self.create_subscription(Image, self.depth_topic, self._depth_cb, 1)
        self.create_subscription(JointState, self.joint_topic, self._joint_cb, 10)
        self.create_subscription(String, '/vla/instruction', self._instruction_cb, 10)
        self.create_subscription(String, '/vla/action', self._action_cb, 20)

        self.create_service(Trigger, '~/start_episode', self._start_episode)
        self.create_service(SetBool, '~/stop_episode', self._stop_episode)

        self.get_logger().info(f'VLA recorder writing to {self.output_dir}')

    def _image_cb(self, msg):
        try:
            self.latest_image = np.array(self.bridge.imgmsg_to_cv2(msg, 'bgr8'), dtype=np.uint8)
        except Exception as exc:
            self.get_logger().warn(f'image conversion failed: {exc}')

    def _depth_cb(self, msg):
        try:
            self.latest_depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        except Exception as exc:
            self.get_logger().warn(f'depth conversion failed: {exc}')

    def _camera_info_cb(self, msg):
        self.latest_camera_info = {
            'width': int(msg.width),
            'height': int(msg.height),
            'k': [float(v) for v in msg.k],
            'd': [float(v) for v in msg.d],
            'r': [float(v) for v in msg.r],
            'p': [float(v) for v in msg.p],
            'distortion_model': msg.distortion_model,
            'header_frame_id': msg.header.frame_id,
        }

    def _joint_cb(self, msg):
        self.latest_joint_state = {
            'name': list(msg.name),
            'position': [float(v) for v in msg.position],
            'velocity': [float(v) for v in msg.velocity],
            'effort': [float(v) for v in msg.effort],
        }

    def _instruction_cb(self, msg):
        self.current_instruction = msg.data.strip()
        self.get_logger().info(f'Current instruction: {self.current_instruction}')

    def _start_episode(self, request, response):
        if self.recording:
            response.success = False
            response.message = 'Already recording'
            return response
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        self.episode_dir = self.output_dir / f'episode_{timestamp}'
        (self.episode_dir / 'frames').mkdir(parents=True, exist_ok=True)
        self.episode_steps = []
        self.step_index = 0
        self.episode_started_at = round(time.time(), 3)
        self.recording = True
        response.success = True
        response.message = str(self.episode_dir)
        self.get_logger().info(f'Started episode: {self.episode_dir}')
        return response

    def _stop_episode(self, request, response):
        if not self.recording or self.episode_dir is None:
            response.success = False
            response.message = 'No active episode'
            return response

        summary = {
            'instruction': self.current_instruction,
            'success': bool(request.data),
            'num_steps': len(self.episode_steps),
            'record_depth': self.record_depth,
            'started_at': self.episode_started_at,
            'ended_at': round(time.time(), 3),
            'steps': self.episode_steps,
        }
        episode_json = self.episode_dir / 'episode.json'
        tmp_episode_json = self.episode_dir / 'episode.json.tmp'
        with open(tmp_episode_json, 'w', encoding='utf-8') as handle:
            json.dump(summary, handle, indent=2)
        os.replace(tmp_episode_json, episode_json)
        self._append_summary_row(summary, episode_json)

        response.success = True
        response.message = str(self.episode_dir)
        self.get_logger().info(
            f'Stopped episode: {self.episode_dir} success={request.data} steps={len(self.episode_steps)}'
        )
        self.recording = False
        self.episode_dir = None
        self.episode_started_at = None
        self.episode_steps = []
        self.step_index = 0
        return response

    def _append_summary_row(self, summary, episode_json):
        self.summary_csv.parent.mkdir(parents=True, exist_ok=True)
        first_step = self.episode_steps[0] if self.episode_steps else {}
        last_step = self.episode_steps[-1] if self.episode_steps else {}
        row = {
            'episode': episode_json.parent.name,
            'episode_json': str(episode_json),
            'instruction': summary['instruction'],
            'success': int(bool(summary['success'])),
            'num_steps': int(summary['num_steps']),
            'frame_count': int(summary['num_steps']),
            'depth_count': int(sum(1 for step in self.episode_steps if step.get('depth_path'))),
            'has_camera_info': int(any(step.get('camera_info') for step in self.episode_steps)),
            'record_depth': int(bool(summary['record_depth'])),
            'started_at': summary['started_at'] if summary['started_at'] is not None else '',
            'ended_at': summary['ended_at'],
            'first_action': first_step.get('action', {}).get('action_type', ''),
            'last_action': last_step.get('action', {}).get('action_type', ''),
        }
        fieldnames = list(row.keys())
        write_header = not self.summary_csv.exists() or self.summary_csv.stat().st_size == 0
        with open(self.summary_csv, 'a', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def _action_cb(self, msg):
        if not self.recording or self.episode_dir is None:
            return
        if self.latest_image is None or self.latest_joint_state is None or self.latest_camera_info is None:
            return

        try:
            action = json.loads(msg.data)
        except json.JSONDecodeError:
            action = {'raw': msg.data}

        frame_name = f'frame_{self.step_index:06d}.jpg'
        frame_path = self.episode_dir / 'frames' / frame_name
        cv2.imwrite(str(frame_path), self.latest_image)

        depth_relpath = None
        if self.record_depth and self.latest_depth is not None:
            depth_name = f'depth_{self.step_index:06d}.png'
            depth_path = self.episode_dir / 'depth' / depth_name
            depth_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(depth_path), self.latest_depth)
            depth_relpath = f'depth/{depth_name}'

        step = {
            'step_index': self.step_index,
            'timestamp': round(time.time(), 3),
            'instruction': self.current_instruction,
            'image_path': f'frames/{frame_name}',
            'depth_path': depth_relpath,
            'camera_info': self.latest_camera_info,
            'joint_state': self.latest_joint_state,
            'action': action,
        }
        self.episode_steps.append(step)
        self.step_index += 1


def main(args=None):
    rclpy.init(args=args)
    node = VlaDataRecorderNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
