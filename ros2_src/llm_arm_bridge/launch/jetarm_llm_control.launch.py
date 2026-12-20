#!/usr/bin/env python3
"""
jetarm_llm_control.launch.py
=============================
LLM-controlled JetArm pick-and-place.

Unlike jetarm_voice_control.launch.py (exact phrase matching), this pipeline
sends free-form speech through a local Ollama LLM to extract pick/place intent,
so you can say anything natural like:
  "grab the red block and drop it on the left side"

Sequence:
  t=0s  — camera + arm SDK
  t=2s  — vosk_asr_node   (free-text, no grammar constraint)
  t=6s  — llm_pick_place_node

Usage:
  source /opt/ros/humble/setup.bash && source install/setup.bash
  ros2 launch llm_arm_bridge jetarm_llm_control.launch.py

Optional:
  ros2 launch llm_arm_bridge jetarm_llm_control.launch.py llm_model:=qwen2:0.5b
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

    # ── Resolve package paths ─────────────────────────────────────────────────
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

    # ── 3. Vosk ASR — FREE TEXT mode (no grammar list) ───────────────────────
    # Launched directly to avoid mic_init.launch.py requiring /dev/ring_mic
    vosk_asr_node = Node(
        package='xf_mic_asr_offline',
        executable='vosk_asr_node.py',
        name='asr_node',
        output='screen',
        additional_env={'ASR_FREE_TEXT': '1'},
    )

    # ── 4. LLM pick-and-place node ────────────────────────────────────────────
    ap = '/home/jetson/Documents/ros2_ws/install/llm_arm_bridge'
    bridge_env = {
        'AMENT_PREFIX_PATH': ap + ':' + os.environ.get('AMENT_PREFIX_PATH', ''),
        'PYTHONPATH':        ap + '/lib/python3.10/site-packages:' + os.environ.get('PYTHONPATH', ''),
        'LLM_MODEL':         os.environ.get('LLM_MODEL', 'tinyllama:latest'),
    }

    llm_node = Node(
        package='llm_arm_bridge',
        executable='llm_pick_place_node',
        name='llm_pick_place',
        output='screen',
        additional_env={**bridge_env, 'DISPLAY': os.environ.get('DISPLAY', ':0')},
    )


    delayed_asr    = TimerAction(period=2.0, actions=[vosk_asr_node])
    delayed_llm    = TimerAction(period=6.0, actions=[llm_node])

    # ── Camera viewer ─────────────────────────────────────────────────────────────────────
    # Same pattern as original camera_topic_invoke.launch.py (non-compiled path)
    camera_script = '/home/jetson/Documents/ros2_ws/ros2_ws/src/example/example/opencv/include/camera_topic_invoke.py'
    camera_viewer_node = ExecuteProcess(
        cmd=['python3', camera_script,
             '--ros-args',
             '-p', 'image_topic:=/depth_cam/rgb/image_raw',
             '-p', 'window_name:=JetArm Camera'],
        output='screen',
        additional_env={
            'DISPLAY': ':0',
            'QT_QPA_PLATFORM': 'xcb',
        },
    )

    return [
        depth_camera_launch,
        sdk_launch,
        delayed_asr,
        delayed_llm,
        camera_viewer_node,
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('llm_model', default_value='tinyllama:latest'),
        SetEnvironmentVariable('LLM_MODEL', LaunchConfiguration('llm_model')),
        OpaqueFunction(function=launch_setup),
    ])
