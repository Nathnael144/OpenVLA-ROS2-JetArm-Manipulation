#!/usr/bin/env python3
"""Shadow-mode live camera evaluator for the JetArm VLA baseline.

This node subscribes to the live RGB camera topic, runs the VLA model, and logs
predicted actions only. It does not publish robot commands or actuate hardware.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import cv2
import rclpy
import torch
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.vla_finetune.action_vector import ACTION_VECTOR_FIELDS, DISCRETE_FIELDS, decode_action_vector
from experiments.vla_finetune.train_vla_baseline import VLABaseline
from experiments.vla_finetune.vla_dataset import JsonlStepDataset


class LiveVlaShadowNode(Node):
    def __init__(self, args):
        super().__init__("vla_shadow_live")
        self.args = args
        self.bridge = CvBridge()
        self.device = args.device
        self.last_inference_time = 0.0
        self.frames_seen = 0
        self.predictions_logged = 0

        checkpoint = torch.load(args.checkpoint, map_location=self.device)
        self.vocab = checkpoint["vocab"]
        checkpoint_args = checkpoint.get("args", {})
        self.image_size = args.image_size or int(checkpoint_args.get("image_size", 160))
        hidden_dim = int(checkpoint_args.get("hidden_dim", 128))
        self.model = VLABaseline(vocab_size=len(self.vocab), hidden_dim=hidden_dim).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.tmp_jsonl = Path(args.tmp_jsonl)
        self.tmp_jsonl.parent.mkdir(parents=True, exist_ok=True)
        self.output_csv = Path(args.output_csv)
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        self._init_csv()

        self.create_subscription(Image, args.image_topic, self._image_cb, 1)
        self.get_logger().info("VLA shadow mode started.")
        self.get_logger().info(f"Camera topic: {args.image_topic}")
        self.get_logger().info(f"Instruction: {args.instruction}")
        self.get_logger().info(f"Checkpoint: {args.checkpoint}")
        self.get_logger().info("Safety: predictions are logged only; no robot commands are published.")

    def _init_csv(self):
        if self.output_csv.exists() and self.output_csv.stat().st_size > 0:
            return
        with open(self.output_csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self._csv_fields())
            writer.writeheader()

    @staticmethod
    def _csv_fields() -> list[str]:
        return [
            "timestamp",
            "frame_index",
            "instruction",
            "expected_stage",
            "expected_action",
            "image_path",
            "dx",
            "dy",
            "dz",
            "dpitch",
            "top_event",
            "top_event_probability",
            "gripper_open",
            "gripper_close",
            "go_home",
            "zone_left",
            "zone_center",
            "zone_right",
            "raw_vector_json",
            "decoded_action_json",
        ]

    def _write_tmp_jsonl(self, image_path: Path):
        row = {
            "episode": "live_shadow",
            "episode_json": "",
            "instruction": self.args.instruction,
            "step_index": 0,
            "image_path": str(image_path.resolve()),
            "depth_path": "",
            "action_type": "",
            "action_json": json.dumps(
                {
                    "action_type": "cartesian_delta",
                    "dx": 0.0,
                    "dy": 0.0,
                    "dz": 0.0,
                    "dpitch": 0.0,
                }
            ),
            "joint_state_json": "{}",
            "camera_info_json": "{}",
            "record_depth": 0,
        }
        self.tmp_jsonl.write_text(json.dumps(row) + "\n", encoding="utf-8")

    def _frame_output_path(self, timestamp: float) -> Path:
        if not self.args.save_frames:
            return self.tmp_jsonl.parent / "latest_shadow_frame.jpg"
        frame_dir = Path(self.args.frame_dir)
        if not frame_dir.is_absolute():
            frame_dir = self.output_csv.parent / frame_dir
        frame_dir.mkdir(parents=True, exist_ok=True)
        safe_stage = self.args.expected_stage.replace(" ", "_").replace("/", "_") or "unknown"
        return frame_dir / f"{safe_stage}_{self.predictions_logged + 1:04d}_{int(timestamp * 1000)}.jpg"

    def _predict_from_frame(self, frame_bgr, timestamp: float):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image_path = self._frame_output_path(timestamp)
        cv2.imwrite(str(image_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        self._write_tmp_jsonl(image_path)

        dataset = JsonlStepDataset(self.tmp_jsonl, vocab=self.vocab, image_size=self.image_size)
        sample = dataset[0]
        image = sample["image"].unsqueeze(0).to(self.device)
        tokens = sample["tokens"].unsqueeze(0).to(self.device)
        lengths = torch.tensor([sample["tokens"].numel()], dtype=torch.long, device=self.device)

        with torch.no_grad():
            pred = self.model(image, tokens, lengths)[0].cpu()

        raw_values = pred.tolist()
        decoded = decode_action_vector(raw_values)
        discrete_probs = torch.sigmoid(pred[4:]).tolist()
        best_index = max(range(len(discrete_probs)), key=lambda index: discrete_probs[index])
        top_event = DISCRETE_FIELDS[best_index]
        top_prob = float(discrete_probs[best_index])
        return raw_values, decoded, dict(zip(DISCRETE_FIELDS, discrete_probs)), top_event, top_prob, image_path

    def _image_cb(self, msg: Image):
        self.frames_seen += 1
        now = time.time()
        if now - self.last_inference_time < self.args.interval:
            return
        if self.args.max_predictions and self.predictions_logged >= self.args.max_predictions:
            self.get_logger().info("Reached max predictions; shutting down shadow node.")
            rclpy.shutdown()
            return

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            raw_values, decoded, discrete_probs, top_event, top_prob, image_path = self._predict_from_frame(frame, now)
        except Exception as exc:
            self.get_logger().error(f"Shadow inference failed: {exc}")
            return

        self.last_inference_time = now
        self.predictions_logged += 1
        raw_map = dict(zip(ACTION_VECTOR_FIELDS, raw_values))
        row = {
            "timestamp": round(now, 3),
            "frame_index": self.frames_seen,
            "instruction": self.args.instruction,
            "expected_stage": self.args.expected_stage,
            "expected_action": self.args.expected_action,
            "image_path": str(image_path),
            "dx": decoded["dx"],
            "dy": decoded["dy"],
            "dz": decoded["dz"],
            "dpitch": decoded["dpitch"],
            "top_event": top_event,
            "top_event_probability": top_prob,
            "gripper_open": discrete_probs["gripper_open"],
            "gripper_close": discrete_probs["gripper_close"],
            "go_home": discrete_probs["go_home"],
            "zone_left": discrete_probs["zone_left"],
            "zone_center": discrete_probs["zone_center"],
            "zone_right": discrete_probs["zone_right"],
            "raw_vector_json": json.dumps(raw_map, separators=(",", ":")),
            "decoded_action_json": json.dumps(decoded, separators=(",", ":")),
        }
        with open(self.output_csv, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self._csv_fields())
            writer.writerow(row)

        self.get_logger().info(
            "shadow prediction "
            f"{self.predictions_logged}: top={top_event} p={top_prob:.3f} "
            f"dx={decoded['dx']:.4f} dy={decoded['dy']:.4f} "
            f"dz={decoded['dz']:.4f} dpitch={decoded['dpitch']:.3f}"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run live JetArm VLA shadow-mode inference.")
    parser.add_argument(
        "--checkpoint",
        default="experiments/vla_finetune/runs/openx_vision_to_jetarm_informative_cpu/best_model.pt",
    )
    parser.add_argument("--instruction", default="pick the red block and place it in the left zone")
    parser.add_argument("--image-topic", default="/depth_cam/rgb/image_raw")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between predictions")
    parser.add_argument("--max-predictions", type=int, default=20)
    parser.add_argument("--image-size", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--expected-stage",
        default="unlabeled",
        help="Human label for the live scene, for example approach, transport, place, open, home.",
    )
    parser.add_argument(
        "--expected-action",
        default="",
        help="Optional expected next action note, for example move_toward_block or place_zone_center.",
    )
    parser.add_argument(
        "--save-frames",
        action="store_true",
        help="Save every inferred live frame next to the CSV for domain-shift debugging.",
    )
    parser.add_argument(
        "--frame-dir",
        default="frames",
        help="Frame directory. Relative paths are created next to --output-csv.",
    )
    parser.add_argument(
        "--output-csv",
        default="experiments/vla_finetune/runs/live_shadow/latest_shadow_predictions.csv",
    )
    parser.add_argument("--tmp-jsonl", default="/tmp/vla_shadow_live/latest_shadow.jsonl")
    args = parser.parse_args(argv)

    rclpy.init(args=None)
    node = LiveVlaShadowNode(args)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
