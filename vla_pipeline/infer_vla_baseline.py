#!/usr/bin/env python3
"""Run one-image + one-instruction inference for the JetArm VLA baseline."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.vla_finetune.action_vector import ACTION_VECTOR_FIELDS, decode_action_vector
from experiments.vla_finetune.train_vla_baseline import VLABaseline
from experiments.vla_finetune.vla_dataset import JsonlStepDataset


def main():
    parser = argparse.ArgumentParser(description="Run JetArm VLA baseline inference.")
    parser.add_argument("--checkpoint", required=True, help="Path to best_model.pt")
    parser.add_argument("--image-path", required=True, help="Path to the RGB image")
    parser.add_argument("--instruction", required=True, help="Natural-language instruction")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--image-size", type=int, default=160)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    vocab = checkpoint["vocab"]
    hidden_dim = checkpoint.get("args", {}).get("hidden_dim", 128)
    model = VLABaseline(vocab_size=len(vocab), hidden_dim=hidden_dim).to(args.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Reuse the dataset transform/tokenization logic with a tiny in-memory row.
    tmp_jsonl = Path("/tmp/vla_infer_single.jsonl")
    tmp_jsonl.write_text(
        json.dumps(
            {
                "episode": "inference",
                "episode_json": "",
                "instruction": args.instruction,
                "step_index": 0,
                "image_path": str(Path(args.image_path).resolve()),
                "depth_path": "",
                "action_type": "",
                "action_json": json.dumps({"action_type": "cartesian_delta", "dx": 0.0, "dy": 0.0, "dz": 0.0, "dpitch": 0.0}),
                "joint_state_json": "{}",
                "camera_info_json": "{}",
                "record_depth": 0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ds = JsonlStepDataset(tmp_jsonl, vocab=vocab, image_size=args.image_size)
    sample = ds[0]
    image = sample["image"].unsqueeze(0).to(args.device)
    tokens = sample["tokens"].unsqueeze(0).to(args.device)
    lengths = torch.tensor([sample["tokens"].numel()], dtype=torch.long, device=args.device)

    with torch.no_grad():
        pred = model(image, tokens, lengths)[0].cpu().tolist()

    field_map = {name: float(value) for name, value in zip(ACTION_VECTOR_FIELDS, pred)}
    decoded = decode_action_vector(pred)
    print(json.dumps({"raw_vector": field_map, "decoded_action": decoded}, indent=2))


if __name__ == "__main__":
    main()
