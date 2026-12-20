from setuptools import find_packages, setup

package_name = 'llm_arm_bridge'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', [
            'launch/jetarm_voice_control.launch.py',
            'launch/jetarm_llm_control.launch.py',
            'launch/jetarm_vlm_control.launch.py',
            'launch/jetarm_fruit_llm_control.launch.py',
        ]),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='jetson',
    maintainer_email='jetson@example.com',
    description='ROS2 LLM bridge and arm executor for JetArm',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'llm_arm_node = llm_arm_bridge.llm_arm_node:main',
            'arm_executor_node = llm_arm_bridge.arm_executor_node:main',
            'voice_node = llm_arm_bridge.voice_node:main',
            'asr_llm_bridge_node = llm_arm_bridge.asr_llm_bridge_node:main',
            'block_detector_node = llm_arm_bridge.block_detector_node:main',
            'voice_pick_place_node = llm_arm_bridge.voice_pick_place_node:main',
            'llm_pick_place_node = llm_arm_bridge.llm_pick_place_node:main',
            'fruit_llm_pick_place_node = llm_arm_bridge.fruit_llm_pick_place_node:main',
            'vlm_pick_place_node = llm_arm_bridge.vlm_pick_place_node:main',
            'vla_keyboard_teleop_node = llm_arm_bridge.vla_keyboard_teleop_node:main',
            'vla_data_recorder_node = llm_arm_bridge.vla_data_recorder_node:main',
            'vla_instruction_cli = llm_arm_bridge.vla_instruction_cli:main',
        ],
    },
)
