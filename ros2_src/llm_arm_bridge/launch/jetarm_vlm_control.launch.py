#!/usr/bin/env python3
"""
jetarm_vlm_control.launch.py

Full VLM-controlled JetArm pipeline:
  1. Depth camera
  2. Arm SDK
  3. Vosk ASR (free-text mode)
  4. VLM pick-and-place node (LLaVA detects blocks, DeepSeek parses speech)

Usage:
    source /opt/ros/humble/setup.bash && source install/setup.bash
    ros2 launch llm_arm_bridge jetarm_vlm_control.launch.py

Optional env overrides:
    VLM_MODEL=llava:7b         (default)
    LLM_MODEL=deepseek-llm:7b  (default)
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    OpaqueFunction,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def launch_setup(context):
    compiled = os.environ.get('need_compile', 'False')

    if compiled == 'True':
        sdk_path         = get_package_share_directory('sdk')
        peripherals_path = get_package_share_directory('peripherals')
    else:
        sdk_path         = '/home/jetson/Documents/ros2_ws/ros2_ws/src/driver/sdk'
        peripherals_path = '/home/jetson/Documents/ros2_ws/ros2_ws/src/peripherals'

    # ── 1. Depth camera ───────────────────────────────────────────────────────
    depth_camera_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(peripherals_path, 'launch/depth_camera.launch.py')
        ),
    )

    # ── 2. Arm SDK ────────────────────────────────────────────────────────────
    sdk_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(sdk_path, 'launch/jetarm_sdk.launch.py')
        ),
    )

    # ── 3. Vosk ASR — FREE TEXT mode ─────────────────────────────────────────
    vosk_asr_node = Node(
        package='xf_mic_asr_offline',
        executable='vosk_asr_node.py',
        name='asr_node',
        output='screen',
        additional_env={'ASR_FREE_TEXT': '1'},
    )

    # ── 4. VLM pick-and-place node ────────────────────────────────────────────
    ap = '/home/jetson/Documents/ros2_ws/install/llm_arm_bridge'
    bridge_env = {
        'AMENT_PREFIX_PATH': ap + ':' + os.environ.get('AMENT_PREFIX_PATH', ''),
        'PYTHONPATH':        ap + '/lib/python3.10/site-packages:' + os.environ.get('PYTHONPATH', ''),
        'VLM_MODEL':         os.environ.get('VLM_MODEL', 'llava:7b'),
        'LLM_MODEL':         os.environ.get('LLM_MODEL', 'deepseek-llm:7b'),
    }

    vlm_node = Node(
        package='llm_arm_bridge',
        executable='vlm_pick_place_node',
        name='vlm_pick_place',
        output='screen',
        additional_env={**bridge_env, 'DISPLAY': os.environ.get('DISPLAY', ':0')},
    )

    delayed_asr = TimerAction(period=2.0, actions=[vosk_asr_node])
    delayed_vlm = TimerAction(period=6.0, actions=[vlm_node])

    return [
        depth_camera_launch,
        sdk_launch,
        delayed_asr,
        delayed_vlm,
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('vlm_model', default_value='llava:7b'),
        DeclareLaunchArgument('llm_model', default_value='deepseek-llm:7b'),
        SetEnvironmentVariable('VLM_MODEL', LaunchConfiguration('vlm_model')),
        SetEnvironmentVariable('LLM_MODEL', LaunchConfiguration('llm_model')),
        OpaqueFunction(function=launch_setup),
    ])
