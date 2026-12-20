#!/usr/bin/env python3
"""
voice_node.py — Voice I/O for JetArm LLM pipeline
  • Microphone → Google STT → publishes to /user_command
  • Subscribes to /arm_status → espeak-ng speaks the status aloud
  • Hotword: auto-listens in a loop; says "I'm listening" before each capture
"""

import subprocess
import threading
import os
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import speech_recognition as sr

# ── TTS ──────────────────────────────────────────────────────────────────────

def speak(text: str):
    """Speak text via espeak-ng (non-blocking)."""
    subprocess.Popen(
        ['espeak-ng', '-v', 'en', '-s', '140', '-p', '50', text],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )

# Convert technical ARM status codes → readable English for TTS
STATUS_SPEECH = {
    'PLAN COMPLETE':      'Task complete.',
    'BUSY':               'Arm is busy, please wait.',
    'EXECUTING: HOME':    'Going home.',
    'DONE: HOME':         'Home position reached.',
    'EXECUTING: OPEN_GRIPPER':  'Opening gripper.',
    'EXECUTING: CLOSE_GRIPPER': 'Closing gripper.',
    'EXECUTING: PICK_RED':      'Picking up the red block.',
    'DONE: PICK_RED':           'Red block picked up.',
    'EXECUTING: PICK_BLUE':     'Picking up the blue block.',
    'DONE: PICK_BLUE':          'Blue block picked up.',
    'EXECUTING: PICK_GREEN':    'Picking up the green block.',
    'DONE: PICK_GREEN':         'Green block picked up.',
    'EXECUTING: PLACE_LEFT':    'Placing on the left.',
    'DONE: PLACE_LEFT':         'Placed on the left.',
    'EXECUTING: PLACE_RIGHT':   'Placing on the right.',
    'DONE: PLACE_RIGHT':        'Placed on the right.',
    'EXECUTING: PLACE_CENTER':  'Placing at the centre.',
    'DONE: PLACE_CENTER':       'Placed at the centre.',
}

def status_to_speech(raw: str) -> str:
    for key, speech in STATUS_SPEECH.items():
        if key in raw:
            return speech
    # Skip low-value log lines
    if raw.startswith('NEXT COMMAND:'):
        return ''
    return raw  # fall through — speak as-is


# Keywords that indicate the speech is a robot command
_ROBOT_KEYWORDS = (
    # actions
    'pick', 'grab', 'take', 'get', 'sort', 'move',
    'place', 'put', 'drop',
    'open', 'close',
    'home', 'rest', 'reset', 'initial',
    # colors
    'red', 'blue', 'green',
    # locations
    'left', 'right', 'center', 'centre', 'middle',
    # gripper
    'gripper',
)

def _is_robot_command(text: str) -> bool:
    """Return True only if the recognized text contains at least one robot keyword."""
    t = text.lower()
    return any(kw in t for kw in _ROBOT_KEYWORDS)


# ── ROS2 Node ────────────────────────────────────────────────────────────────

class VoiceNode(Node):
    def __init__(self):
        super().__init__('voice_node')

        self.cmd_pub = self.create_publisher(String, '/user_command', 10)
        self.status_sub = self.create_subscription(
            String, '/arm_status', self._on_status, 10)

        # Mic device: None = system default. Override with MIC_DEVICE_INDEX env var.
        idx = os.environ.get('MIC_DEVICE_INDEX')
        self._mic_index = int(idx) if idx else None

        self.recognizer = sr.Recognizer()
        self.recognizer.pause_threshold = 1.0
        self.recognizer.dynamic_energy_threshold = False
        self.recognizer.energy_threshold = 300   # low threshold for quiet mics

        self.get_logger().info(f'Voice node ready — mic device: {self._mic_index or "default"}')
        speak('Voice control ready. I am listening.')

        # Run microphone loop in a background thread so ROS spin is not blocked
        self._mic_thread = threading.Thread(target=self._mic_loop, daemon=True)
        self._mic_thread.start()

    # ── Status feedback ──────────────────────────────────────────────────────

    def _on_status(self, msg: String):
        status = msg.data
        self.get_logger().info(f'[arm_status] {status}')
        speech = status_to_speech(status)
        if speech:
            speak(speech)

    # ── Microphone loop ──────────────────────────────────────────────────────

    def _mic_loop(self):
        # Suppress ALSA/PortAudio stderr spam during mic init
        devnull = os.open(os.devnull, os.O_WRONLY)
        old_stderr = os.dup(2)
        os.dup2(devnull, 2)
        try:
            mic = sr.Microphone(device_index=self._mic_index)  # None = system default
        finally:
            os.dup2(old_stderr, 2)
            os.close(devnull)
            os.close(old_stderr)

        # Calibrate noise floor once at startup
        self.get_logger().info('Calibrating ambient noise — please wait 2 seconds …')
        with mic as source:
            self.recognizer.adjust_for_ambient_noise(source, duration=2)
        self.get_logger().info(
            f'Calibration done. Energy threshold: {self.recognizer.energy_threshold:.0f}')

        while rclpy.ok():
            try:
                speak('Listening.')
                with mic as source:
                    self.get_logger().info('🎙  Waiting for speech …')
                    audio = self.recognizer.listen(source, timeout=10, phrase_time_limit=8)

                self.get_logger().info('Recognising …')
                text = self.recognizer.recognize_google(audio)
                self.get_logger().info(f'Heard: "{text}"')

                # ── Keyword guard: only forward robot-relevant speech ──────────
                if not _is_robot_command(text):
                    self.get_logger().warn(f'Not a robot command — ignoring: "{text}"')
                    speak('Not a robot command. Please say a pick, place, or home command.')
                    continue
                # ─────────────────────────────────────────────────────────────

                speak(f'Got it: {text}')
                msg = String()
                msg.data = text
                self.cmd_pub.publish(msg)
                self.get_logger().info(f'Published to /user_command: "{text}"')

            except sr.WaitTimeoutError:
                self.get_logger().debug('No speech detected — retrying …')

            except sr.UnknownValueError:
                self.get_logger().warn('Could not understand audio')
                speak('Sorry, I did not understand. Please try again.')

            except sr.RequestError as e:
                self.get_logger().error(f'Google STT error: {e}')
                speak('Speech recognition service error.')

            except Exception as e:
                self.get_logger().error(f'Unexpected error: {e}')


# ── Main ─────────────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = VoiceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        speak('Voice control shutting down.')
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
