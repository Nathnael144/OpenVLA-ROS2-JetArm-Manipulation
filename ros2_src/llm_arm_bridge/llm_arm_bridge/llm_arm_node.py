#!/usr/bin/env python3
"""
LLM Arm Bridge Node
---------------------
Subscribes to /user_command (String) with natural language.
Sends it to local Ollama (tinyllama) with a robot-arm system prompt.
Parses the response and publishes command strings to /arm_task (String).

Usage:
  ros2 topic pub /user_command std_msgs/String "data: 'pick the red block and place on the left'"
"""

import os
import re
import json
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = os.environ.get('LLM_MODEL', 'qwen2:0.5b')  # override: LLM_MODEL=deepseek-llm:7b

SYSTEM_PROMPT = (
    "You control a 6-DOF robot arm (JetArm). "
    "Available commands: PICK_RED, PICK_BLUE, PICK_GREEN, "
    "PLACE_LEFT, PLACE_RIGHT, PLACE_CENTER, "
    "OPEN_GRIPPER, CLOSE_GRIPPER, HOME. "
    "Map user intent to the FULL sequence of commands needed. "
    "A pick-and-place task ALWAYS requires both a PICK and a PLACE command. "
    "Respond ONLY with a flat JSON array of command strings in execution order. "
    'Example: ["PICK_RED", "PLACE_LEFT"]. '
    "No explanation, no extra text."
)


def _keyword_extract_from_user(text: str) -> list[str]:
    """
    Rule-based fallback: extract commands from the original user input.
    Robust to Google STT mishearings (e.g. 'pick' → 'pictures', 'brick', 'pig').
    """
    t = text.lower()
    cmds = []

    # ── Detect color ─────────────────────────────────────────────────────────
    picked_color = None
    for color, cmd in [("red", "PICK_RED"), ("blue", "PICK_BLUE"), ("green", "PICK_GREEN")]:
        if color in t:
            picked_color = (color, cmd)
            break

    # ── Detect pick intent ────────────────────────────────────────────────────
    # Includes common Google STT mishearings of "pick": pictures, pig, brick, peak
    PICK_WORDS = ("pick", "grab", "take", "get", "sort", "move",
                  "picture", "pig", "brick", "peak", "pit", "big")
    has_pick_verb = any(w in t for w in PICK_WORDS)

    # ── Detect place direction ────────────────────────────────────────────────
    PLACE_WORDS = ("place", "put", "drop", "sort", "move", "on the", "into", "to the")
    has_place_verb = any(w in t for w in PLACE_WORDS)

    place_cmd = None
    if any(w in t for w in ("left", "leftmost")):
        place_cmd = "PLACE_LEFT"
    elif any(w in t for w in ("right", "rightmost")):
        place_cmd = "PLACE_RIGHT"
    elif any(w in t for w in ("center", "middle", "centre", "bin")):
        place_cmd = "PLACE_CENTER"

    # ── Build command list ────────────────────────────────────────────────────

    if any(w in t for w in ("open gripper", "open the gripper")):
        cmds.append("OPEN_GRIPPER")

    if picked_color:
        # Add PICK if: pick verb present OR a place direction is also present
        # (if user said color + direction, pick is implied even if STT mangled the verb)
        if has_pick_verb or place_cmd:
            cmds.append(picked_color[1])

    if place_cmd and (has_place_verb or place_cmd):
        cmds.append(place_cmd)

    # ── Single-command intents ────────────────────────────────────────────────
    if not cmds:
        if any(w in t for w in ("home", "rest", "reset", "initial")):
            cmds = ["HOME"]
        elif any(w in t for w in ("open gripper", "open the gripper")):
            cmds = ["OPEN_GRIPPER"]
        elif any(w in t for w in ("close gripper", "close the gripper")):
            cmds = ["CLOSE_GRIPPER"]

    return cmds


def extract_commands(text: str, user_input: str = "") -> list[str]:
    """Extract command strings from LLM response (handles various JSON formats).
    Falls back to keyword matching on the original user input if LLM output is unclear.
    """
    known = {
        "PICK_RED", "PICK_BLUE", "PICK_GREEN",
        "PLACE_LEFT", "PLACE_RIGHT", "PLACE_CENTER",
        "OPEN_GRIPPER", "CLOSE_GRIPPER", "HOME"
    }

    # Strategy 1: find a JSON array and parse it
    try:
        raw = re.sub(r'\[\s*\[', '[', text)
        raw = re.sub(r'\]\s*\]', ']', raw)
        match = re.search(r'\[.*?\]', raw, re.DOTALL)
        if match:
            parsed = json.loads(match.group())
            result = []
            for item in parsed:
                if isinstance(item, str) and item.upper() in known:
                    result.append(item.upper())
                elif isinstance(item, dict):
                    for key in ("command", "action", "name"):
                        cmd = item.get(key, "").upper()
                        if cmd in known:
                            result.append(cmd)
                            break
            if len(result) >= 1:
                return result
    except Exception:
        pass

    # Strategy 2: keyword matching on original user input (reliable semantic fallback)
    if user_input:
        return _keyword_extract_from_user(user_input)

    return []


class LLMArmBridge(Node):
    def __init__(self):
        super().__init__('llm_arm_bridge')

        self.declare_parameter('model', MODEL)
        self.declare_parameter('ollama_url', OLLAMA_URL)
        self._model = self.get_parameter('model').get_parameter_value().string_value
        self._url = self.get_parameter('ollama_url').get_parameter_value().string_value

        self._sub = self.create_subscription(
            String, '/user_command', self._on_command, 10)
        self._pub = self.create_publisher(String, '/arm_task', 10)

        self.get_logger().info(
            f'LLM Arm Bridge ready — model: {self._model}, url: {self._url}')

    def _on_command(self, msg: String):
        user_input = msg.data.strip()
        self.get_logger().info(f'User command: "{user_input}"')

        try:
            resp = requests.post(self._url, json={
                "model": self._model,
                "system": SYSTEM_PROMPT,
                "prompt": user_input,
                "stream": False
            }, timeout=30)
            resp.raise_for_status()
            llm_text = resp.json().get("response", "")
            self.get_logger().info(f'LLM raw response: {llm_text}')

            commands = extract_commands(llm_text, user_input=user_input)
            if not commands:
                self.get_logger().warn("No valid commands found in LLM response.")
                return

            task_json = json.dumps(commands)
            self._pub.publish(String(data=task_json))
            self.get_logger().info(f'Published arm task: {task_json}')

        except requests.exceptions.Timeout:
            self.get_logger().error("Ollama request timed out (30s).")
        except Exception as e:
            self.get_logger().error(f"LLM request failed: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = LLMArmBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
