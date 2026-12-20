#!/usr/bin/env python3
"""
jetarm_voice_control.launch.py

Single launch file that brings up the complete JetArm voice-control pipeline:
  1. Depth camera  (v4l2_camera → /depth_cam/rgb/image_raw)
  2. Arm SDK       (ros_robot_controller + servo_controller + kinematics)
  3. ASR           (awake_node + vosk_asr_node)
  4. Block detector (live camera-based color block position detection)
  5. Arm executor  (executes pick/place/home commands)
  6. ASR-LLM bridge (direct command map + LLM fallback + audio feedback)
  7. LLM node      (Ollama tinyllama for natural-language fallback)

Usage:
    source /opt/ros/humble/setup.bash && source install/setup.bash
    export need_compile=True
    ros2 launch llm_arm_bridge jetarm_voice_control.launch.py

Optional env overrides:
    LLM_MODEL=tinyllama:latest   (default)
    CAMERA_TYPE=USB              (default) or GEMINI
    ASR_LANGUAGE=English         (default)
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
        asr_path         = get_package_share_directory('xf_mic_asr_offline')
    else:
        sdk_path         = '/home/jetson/Documents/ros2_ws/ros2_ws/src/driver/sdk'
        peripherals_path = '/home/jetson/Documents/ros2_ws/ros2_ws/src/peripherals'
        asr_path         = '/home/jetson/Documents/ros2_ws/src/xf_mic_asr_offline'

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

    # ── 3. ASR — vosk_asr_node directly (no awake_node dependency) ───────────
    vosk_asr_node = Node(
        package='xf_mic_asr_offline',
        executable='vosk_asr_node.py',
        name='asr_node',
        output='screen',
    )

    # ── 4. Voice Pick & Place — single integrated node ───────────────────────
    # Replaces block_detector + arm_executor + asr_llm_bridge with one node
    # that mirrors hand_gesture_pick_place.py (camera, LAB detection, kinematics)
    # and is triggered by voice commands from ASR.
    ap = '/home/jetson/Documents/ros2_ws/install/llm_arm_bridge'
    bridge_env = {
        'AMENT_PREFIX_PATH': ap + ':' + os.environ.get('AMENT_PREFIX_PATH', ''),
        'PYTHONPATH': ap + '/lib/python3.10/site-packages:' + os.environ.get('PYTHONPATH', ''),
    }

    display_env = os.environ.get('DISPLAY', ':0')
    voice_pick_place_node = Node(
        package='llm_arm_bridge',
        executable='voice_pick_place_node',
        name='voice_pick_place',
        output='screen',
        additional_env={**bridge_env, 'DISPLAY': display_env},
    )

    # ── Sequencing ─────────────────────────────────────────────────────────────
    # Camera and SDK start immediately.
    # ASR starts after 2s (SDK needs a moment to bring up serial).
    # voice_pick_place starts after 6s (camera + kinematics must be ready).


    delayed_asr    = TimerAction(period=2.0, actions=[vosk_asr_node])

    delayed_bridge = TimerAction(period=6.0, actions=[
        voice_pick_place_node,
    ])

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
        delayed_bridge,
        camera_viewer_node,
    ]


def generate_launch_description():
    return LaunchDescription([
        # Allow overriding language / model from CLI
        DeclareLaunchArgument('asr_language', default_value='English'),
        DeclareLaunchArgument('llm_model',    default_value='tinyllama:latest'),
        SetEnvironmentVariable('ASR_LANGUAGE', LaunchConfiguration('asr_language')),
        SetEnvironmentVariable('LLM_MODEL',    LaunchConfiguration('llm_model')),
        OpaqueFunction(function=launch_setup),
    ])
