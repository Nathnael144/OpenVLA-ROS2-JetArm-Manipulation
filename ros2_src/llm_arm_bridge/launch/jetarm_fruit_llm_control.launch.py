#!/usr/bin/env python3
"""
jetarm_fruit_llm_control.launch.py
==================================
Voice-controlled fruit picking pipeline for JetArm.

This launch file starts:
  1. Depth camera
  2. Arm SDK
  3. Vosk ASR in free-text mode
  4. Fruit LLM/VLM pick-and-place node

Spoken commands are published on /asr_node/voice_words and consumed directly by
fruit_llm_pick_place_node.py, which extracts fruit/place intent using the LLM.
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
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
        sdk_path = get_package_share_directory('sdk')
        peripherals_path = get_package_share_directory('peripherals')
    else:
        sdk_path = '/home/jetson/Documents/ros2_ws/ros2_ws/src/driver/sdk'
        peripherals_path = '/home/jetson/Documents/ros2_ws/ros2_ws/src/peripherals'

    depth_camera_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(peripherals_path, 'launch/depth_camera.launch.py')
        ),
    )

    sdk_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(sdk_path, 'launch/jetarm_sdk.launch.py')
        ),
    )

    vosk_asr_node = Node(
        package='xf_mic_asr_offline',
        executable='vosk_asr_node.py',
        name='asr_node',
        output='screen',
        additional_env={
            'ASR_FREE_TEXT': '1',
            'ASR_TRANSCRIBE_ONLY': '1',
            'ASR_MIN_CONFIDENCE': '0.15',
            'ASR_SILENCE_AFTER': '1.8',
            'ASR_MAX_SECS': '12',
        },
    )

    ap = '/home/jetson/Documents/ros2_ws/install/llm_arm_bridge'
    bridge_env = {
        'AMENT_PREFIX_PATH': ap + ':' + os.environ.get('AMENT_PREFIX_PATH', ''),
        'PYTHONPATH': ap + '/lib/python3.10/site-packages:' + os.environ.get('PYTHONPATH', ''),
        'VLM_MODEL': os.environ.get('VLM_MODEL', 'moondream'),
        'LLM_MODEL': os.environ.get('LLM_MODEL', 'deepseek-llm:7b'),
        'FRUIT_OWL_MODEL': os.environ.get(
            'FRUIT_OWL_MODEL',
            '/home/jetson/Documents/ros2_ws/models/owlv2-base-patch16-ensemble',
        ),
        'FRUIT_YOLO_MODEL': os.environ.get(
            'FRUIT_YOLO_MODEL',
            '/home/jetson/Documents/ros2_ws/best_fixed.onnx',
        ),
    }

    fruit_node = Node(
        package='llm_arm_bridge',
        executable='fruit_llm_pick_place_node',
        name='fruit_llm_pick_place',
        output='screen',
        additional_env={**bridge_env, 'DISPLAY': os.environ.get('DISPLAY', ':0')},
    )

    delayed_asr = TimerAction(period=2.0, actions=[vosk_asr_node])
    delayed_fruit = TimerAction(period=6.0, actions=[fruit_node])

    return [
        depth_camera_launch,
        sdk_launch,
        delayed_asr,
        delayed_fruit,
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('vlm_model', default_value='moondream'),
        DeclareLaunchArgument('llm_model', default_value='deepseek-llm:7b'),
        SetEnvironmentVariable('VLM_MODEL', LaunchConfiguration('vlm_model')),
        SetEnvironmentVariable('LLM_MODEL', LaunchConfiguration('llm_model')),
        OpaqueFunction(function=launch_setup),
    ])
