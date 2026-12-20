#!/usr/bin/env python3
"""
asr_llm_bridge_node.py

Bridges Hiwonder offline ASR → direct command mapping (fast path)
OR → LLM arm pipeline (fallback for natural language).

Subscribes:  /asr_node/voice_words  (std_msgs/String)
Publishes:   /arm_task              (std_msgs/String)  ← direct path
             /user_command          (std_msgs/String)  ← LLM path
Subscribes:  /arm_status            (std_msgs/String)  → audio feedback

Flow:
  "hello hi wonder" → wake  → awake.wav
  "pick red"        → direct → PICK_RED published → perform_tasks.wav + red.wav
  "pick red place left" → direct → ["PICK_RED","PLACE_LEFT"] + color wav
  "move the red block to the right area" → LLM fallback → running.wav
  arm completes     → mission_completed.wav
  arm fails         → fail.wav
"""

import json
import os
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

# ── Audio paths ───────────────────────────────────────────────────────────────
WAV_PATH = '/home/jetson/Documents/ros2_ws/src/xf_mic_asr_offline/feedback_voice/english'

# ── ASR system messages (not voice commands) ──────────────────────────────────
SYSTEM_MSGS = {
    '唤醒成功(wake-up-success)',
    '休眠(Sleep)',
    '失败5次(Fail-5-times)',
    '失败10次(Fail-10-times)',
    'no_result',
}

# ── Direct grammar → arm_task map (no LLM latency) ───────────────────────────
#   Key: set of words that trigger this plan
#   These match the Hiwonder call_english.bnf grammar exactly
DIRECT_MAP = {
    # pick only
    ('pick', 'red'):   ['PICK_RED'],
    ('pick', 'blue'):  ['PICK_BLUE'],
    ('pick', 'green'): ['PICK_GREEN'],
    # pick+place
    ('pick', 'red',   'left'):   ['PICK_RED',   'PLACE_LEFT'],
    ('pick', 'red',   'right'):  ['PICK_RED',   'PLACE_RIGHT'],
    ('pick', 'red',   'center'): ['PICK_RED',   'PLACE_CENTER'],
    ('pick', 'blue',  'left'):   ['PICK_BLUE',  'PLACE_LEFT'],
    ('pick', 'blue',  'right'):  ['PICK_BLUE',  'PLACE_RIGHT'],
    ('pick', 'blue',  'center'): ['PICK_BLUE',  'PLACE_CENTER'],
    ('pick', 'green', 'left'):   ['PICK_GREEN', 'PLACE_LEFT'],
    ('pick', 'green', 'right'):  ['PICK_GREEN', 'PLACE_RIGHT'],
    ('pick', 'green', 'center'): ['PICK_GREEN', 'PLACE_CENTER'],
    # place only
    ('place', 'left'):   ['PLACE_LEFT'],
    ('place', 'right'):  ['PLACE_RIGHT'],
    ('place', 'center'): ['PLACE_CENTER'],
    # utility
    ('stop',):           ['HOME'],
    ('stop', 'arm'):     ['HOME'],
    ('go', 'home'):      ['HOME'],
    ('reset',):          ['HOME'],
    ('open', 'gripper'): ['OPEN_GRIPPER'],
    ('close', 'gripper'):['CLOSE_GRIPPER'],
}

# Color word → wav name (for spoken confirmation)
COLOR_WAV = {'red': 'red', 'blue': 'blue', 'green': 'green'}

# Arm status prefix → wav to play
STATUS_WAV_RULES = [
    ('PLAN COMPLETE',   'mission_completed'),
    ('DONE: PICK',      'ok'),
    ('DONE: PLACE',     'ok'),
    ('DONE: HOME',      'ok'),
    ('BUSY',            'warnning'),
    ('EXECUTING: PICK', None),          # no sound — already played at dispatch
    ('EXECUTING: PLACE',None),
    ('FAIL',            'fail'),
]


def play_wav(name: str):
    """Play a feedback wav via aplay (non-blocking)."""
    path = os.path.join(WAV_PATH, name + '.wav')
    if os.path.exists(path):
        os.system(f'aplay -q {path} 2>/dev/null &')


def _direct_match(text: str):
    """
    Try to match text against DIRECT_MAP.
    Returns (commands_list, color_str|None) or (None, None).
    Matching is order-independent keyword lookup.
    """
    words = set(text.lower().split())
    best_key = None
    best_len = 0
    for key in DIRECT_MAP:
        key_set = set(key)
        if key_set.issubset(words) and len(key) > best_len:
            best_key = key
            best_len = len(key)
    if best_key:
        color = next((w for w in best_key if w in COLOR_WAV), None)
        return DIRECT_MAP[best_key], color
    return None, None


class AsrLlmBridgeNode(Node):
    def __init__(self):
        super().__init__('asr_llm_bridge_node')

        # Direct path: publish straight to arm_task (bypass LLM)
        self.task_pub = self.create_publisher(String, '/arm_task', 10)
        # LLM path: publish to user_command → llm_arm_node → arm_task
        self.cmd_pub = self.create_publisher(String, '/user_command', 10)

        self.voice_sub = self.create_subscription(
            String, '/asr_node/voice_words', self.voice_callback, 10)
        self.status_sub = self.create_subscription(
            String, '/arm_status', self.status_callback, 10)

        self.get_logger().info('\033[1;32m[ASR Bridge] Started — direct + LLM paths active.\033[0m')
        self.get_logger().info('\033[1;33mSay "hello hi wonder" → then a command.\033[0m')
        self.get_logger().info('\033[1;33mDirect: "pick red place left" | LLM: natural phrases\033[0m')

    # ── Voice word callback ───────────────────────────────────────────────────

    def voice_callback(self, msg: String):
        text = msg.data.strip()

        # ── Wake / sleep / system events ──────────────────────────────────────
        if text == '唤醒成功(wake-up-success)':
            self.get_logger().info('\033[1;35m[ASR] Wake word! Listening...\033[0m')
            play_wav('awake')
            return

        if text in ('休眠(Sleep)', 'no_result'):
            self.get_logger().info('\033[1;34m[ASR] Sleep / no result.\033[0m')
            return

        if text in SYSTEM_MSGS:
            self.get_logger().warn(f'[ASR] System: {text}')
            return

        # Drop results that are purely [unk] noise — no real words recognised
        clean = text.replace('[unk]', '').strip()
        if not clean:
            self.get_logger().info(f'[ASR] Ignored (only noise): "{text}"')
            return

        self.get_logger().info(f'\033[1;36m[ASR] Heard: "{text}"\033[0m')

        # ── Direct path ───────────────────────────────────────────────────────
        commands, color = _direct_match(text)
        if commands:
            self.get_logger().info(
                f'\033[1;32m[Direct] → {commands}\033[0m')
            # Play color confirmation + task announcement
            if color:
                play_wav(COLOR_WAV[color])
            play_wav('perform_tasks')
            self.task_pub.publish(String(data=json.dumps(commands)))
            return

        # ── Not understood ──────────────────────────────────────────────────
        self.get_logger().warn(
            f'[ASR] Not understood: "{clean}" — say e.g. "pick red place left"')
        play_wav('fail')

    # ── Arm status → audio feedback ───────────────────────────────────────────

    def status_callback(self, msg: String):
        status = msg.data.strip()
        self.get_logger().info(f'\033[1;34m[Arm] {status}\033[0m')
        for prefix, wav in STATUS_WAV_RULES:
            if status.startswith(prefix):
                if wav:
                    play_wav(wav)
                break


def main(args=None):
    rclpy.init(args=args)
    node = AsrLlmBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
