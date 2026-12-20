# Integrated LLM–VLM–VLA Pipeline for Language-Conditioned Manipulation on a 6-DOF Robotic Arm

**Author:** Nathnael Biresaw Mengist (MSc Researcher, Electronics & Control Systems, Kazakh-British Technical University — KBTU)  
**Hardware & Software Stack:** 6-DOF Hiwonder JetArm · NVIDIA Jetson Orin · STM32F407 · ROS 2 (DDS) · DeepSeek-7B · Moondream VLM · OpenVLA · PyTorch

---

## Overview

This repository contains the **ROS 2 bridge nodes, real-robot demonstration collection suite, Open X Embodiment adaptation tools, and Vision-Language-Action (VLA) training & closed-loop inference pipeline** for deploying natural-language robotic manipulation on an edge-powered **6-DOF Hiwonder JetArm** (**NVIDIA Jetson Orin**).

Instead of relying purely on open-loop action prediction, this architecture couples high-level reasoning, open-vocabulary visual grounding, and learned VLA action generation with **closed-loop ROS 2 visual verification**:

1. **Task Decomposition (`DeepSeek-7B` LLM):** Parses free-form natural-language instructions (e.g., *"pick the green block and place it in the left zone"*) into structured manipulation sub-goals (`ros2_src/llm_arm_bridge/llm_arm_bridge/llm_pick_place_node.py`).
2. **Open-Vocabulary Visual Grounding (`Moondream` VLM):** Grounds target objects, colors, and spatial placement zones from live RGB-D camera streams (`vlm_pick_place_node.py`, `block_detector_node.py`).
3. **VLA Action Policy & Real-Robot Dataset Pipeline (`OpenVLA` & Supervised VLA Baseline):** Collects, validates, balances, and exports step-level multi-view demonstrations (`101` validated real-robot episodes + Open X `bridge` / `utokyo_xarm` intermediate adaptation) for action-vector prediction and closed-loop execution (`vla_pipeline/`).
4. **Closed-Loop ROS 2 Execution & Post-Place Verification:** Executes Cartesian/joint trajectories and gripper actions on the 6-DOF arm (`arm_executor_node.py`) with visual confirmation snapshots before returning home.

---

## Repository Structure

```text
OpenVLA-ROS2-JetArm-Manipulation/
├── ros2_src/
│   └── llm_arm_bridge/                     # Custom ROS 2 Python package for Jetson Orin & 6-DOF JetArm
│       ├── launch/
│       │   ├── jetarm_llm_control.launch.py
│       │   ├── jetarm_vlm_control.launch.py
│       │   ├── jetarm_fruit_llm_control.launch.py
│       │   └── jetarm_voice_control.launch.py
│       ├── llm_arm_bridge/
│       │   ├── arm_executor_node.py        # Closed-loop 6-DOF arm & gripper trajectory executor
│       │   ├── llm_arm_node.py             # LLM command parser & ROS 2 service/topic interface
│       │   ├── llm_pick_place_node.py      # DeepSeek-7B structured task decomposition node
│       │   ├── vlm_pick_place_node.py      # Moondream VLM open-vocabulary visual grounding node
│       │   ├── fruit_llm_pick_place_node.py# Multi-object semantic sorting controller
│       │   ├── block_detector_node.py      # Real-time RGB-D workspace detector
│       │   ├── vla_data_recorder_node.py   # Synchronized RGB-D + language + action episode recorder
│       │   ├── vla_keyboard_teleop_node.py # Fine/coarse Cartesian & zone-jump teleop with hold snapshots
│       │   ├── vla_instruction_cli.py      # Interactive language prompt & episode tagging CLI
│       │   └── asr_llm_bridge_node.py      # Optional voice-to-LLM instruction interface
│       ├── package.xml
│       └── setup.py
├── vla_pipeline/                           # VLA dataset validation, Open X adaptation, training & live shadow eval
│   ├── action_vector.py                    # Continuous Cartesian + discrete gripper/zone/home representation
│   ├── vla_dataset.py                      # Step-level PyTorch JSONL dataset loader
│   ├── train_vla_baseline.py               # VLA baseline trainer with discrete-event loss weighting
│   ├── infer_vla_baseline.py               # Single-frame + natural-language action inference
│   ├── shadow_live_vla.py                  # Live shadow-mode ROS 2 camera-to-action evaluation on hardware
│   ├── rebuild_informative_export.py       # Informative transition filter mitigating tiny-delta class imbalance
│   ├── analyze_live_domain_shift.py        # Offline-to-live camera & state distribution diagnostics
│   ├── dataset_schema.json                 # Step-level VLA JSON schema
│   ├── task_config.yaml                    # Workspace bounds, zones, and action scaling config
│   └── requirements-vla-baseline.txt
└── tools/
    ├── vla_dataset_tools.py                # Episode validator, balanced manifest builder & portable exporter
    └── experiment1_metrics.py              # Closed-loop manipulation success & latency evaluation metrics
```

---

## Real-Robot Data Collection & VLA Training Workflow

### 1. Collect Synchronized Real-Robot Demonstrations (ROS 2 on Jetson Orin)

```bash
colcon build --packages-select llm_arm_bridge
source install/setup.bash

# Terminal 1: Launch JetArm hardware SDK, RGB-D camera & VLA episode recorder
ros2 launch llm_arm_bridge jetarm_vlm_control.launch.py

# Terminal 2: Launch interactive language instruction & episode tagging CLI
ros2 run llm_arm_bridge vla_instruction_cli

# Terminal 3: Run Cartesian / zone teleoperation (supports fine/coarse toggle & placed-state hold frames)
ros2 run llm_arm_bridge vla_keyboard_teleop_node
```

### 2. Validate Episodes, Balance Manifests & Build Portable VLA Exports

```bash
# Validate recorded episodes and filter corrupted or zero-step runs
python3 tools/vla_dataset_tools.py validate \
  --dataset-dir /tmp/jetarm_vla_dataset \
  --out vla_pipeline/episode_validation.csv

# Build balanced train/val/test splits and export step-level JSONL records
python3 tools/vla_dataset_tools.py training-ready \
  --dataset-dir /tmp/jetarm_vla_dataset \
  --out manifests/training_ready_episodes.csv \
  --balanced-out manifests/training_ready_balanced_episodes.csv \
  --max-per-instruction 4

# Rebuild informative transition export (preserving gripper, zone, hold, and anchor motion transitions)
python3 vla_pipeline/rebuild_informative_export.py
```

### 3. Train & Run Shadow-Mode Hardware Evaluation

```bash
# Train VLA policy
python3 vla_pipeline/train_vla_baseline.py \
  --data-dir training_exports/balanced_v1_informative_portable \
  --output-dir runs/vla_informative_v1 \
  --epochs 12 --batch-size 32 --image-size 96 --device cuda

# Run live shadow-mode inference on the Jetson Orin camera stream before closed-loop actuation
python3 vla_pipeline/shadow_live_vla.py --checkpoint runs/vla_informative_v1/best_model.pt
```

---

## Companion Hardware Repository

Low-level 6-DOF JetArm ROS 2 bringup, STM32F407 servo drivers, MoveIt 2 configuration, and the 73 ms two-step gesture HRI safety pipeline are available in **[`hiwonder_jetarm_ws`](https://github.com/Nathnael144/hiwonder_jetarm_ws)**.
