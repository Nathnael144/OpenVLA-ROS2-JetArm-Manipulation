#!/usr/bin/env python3
"""Compare live shadow frames against training-export frames.

The goal is to catch simple camera/domain mismatches before collecting more
data: brightness, color balance, contrast, blur, resolution, and nearest
training-frame similarity by low-level image statistics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def resolve_export_image(row: dict, split_jsonl: Path) -> Path:
    image_path = Path(row["image_path"])
    if image_path.is_absolute():
        return image_path
    return split_jsonl.parent / image_path


def resolve_live_image(path_text: str, csv_path: Path) -> Path:
    image_path = Path(path_text)
    if image_path.is_absolute():
        return image_path
    return csv_path.parent / image_path


def image_stats(path: Path) -> dict:
    image = Image.open(path).convert("RGB")
    arr = np.asarray(image, dtype=np.float32) / 255.0
    gray = arr.mean(axis=2)
    edges = np.asarray(image.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32) / 255.0
    return {
        "path": str(path),
        "width": int(image.width),
        "height": int(image.height),
        "mean_r": float(arr[:, :, 0].mean()),
        "mean_g": float(arr[:, :, 1].mean()),
        "mean_b": float(arr[:, :, 2].mean()),
        "std_r": float(arr[:, :, 0].std()),
        "std_g": float(arr[:, :, 1].std()),
        "std_b": float(arr[:, :, 2].std()),
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "edge_mean": float(edges.mean()),
    }


def mean_stats(rows: list[dict]) -> dict:
    numeric_keys = [
        "mean_r",
        "mean_g",
        "mean_b",
        "std_r",
        "std_g",
        "std_b",
        "brightness",
        "contrast",
        "edge_mean",
    ]
    if not rows:
        return {key: 0.0 for key in numeric_keys}
    return {key: float(np.mean([row[key] for row in rows])) for key in numeric_keys}


def stat_distance(a: dict, b: dict) -> float:
    keys = ["mean_r", "mean_g", "mean_b", "brightness", "contrast", "edge_mean"]
    return math.sqrt(sum((float(a[key]) - float(b[key])) ** 2 for key in keys))


def load_live_rows(csv_paths: list[Path]) -> list[dict]:
    rows = []
    for csv_path in csv_paths:
        with open(csv_path, "r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                path_text = row.get("image_path", "").strip()
                if not path_text:
                    continue
                image_path = resolve_live_image(path_text, csv_path)
                if image_path.exists():
                    rows.append(
                        {
                            "csv": str(csv_path),
                            "instruction": row.get("instruction", ""),
                            "expected_stage": row.get("expected_stage", ""),
                            "top_event": row.get("top_event", ""),
                            "top_event_probability": row.get("top_event_probability", ""),
                            "image_path": str(image_path),
                        }
                    )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Analyze live-vs-training image domain shift.")
    parser.add_argument(
        "--train-jsonl",
        default="experiments/vla_finetune/training_exports/balanced_v2_informative_portable/train_steps.jsonl",
    )
    parser.add_argument("--live-csv", action="append", required=True, help="Live shadow CSV with image_path column")
    parser.add_argument("--max-train-images", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--output-json",
        default="experiments/vla_finetune/runs/live_shadow/domain_shift_report.json",
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)
    train_jsonl = Path(args.train_jsonl)
    train_rows = load_jsonl(train_jsonl)
    rng.shuffle(train_rows)
    train_paths = [resolve_export_image(row, train_jsonl) for row in train_rows]
    train_paths = [path for path in train_paths if path.exists()][: args.max_train_images]

    live_rows = load_live_rows([Path(path) for path in args.live_csv])
    live_paths = [Path(row["image_path"]) for row in live_rows]
    if not live_paths:
        raise SystemExit("No live images found. Re-run shadow_live_vla.py with --save-frames first.")

    train_stats = [image_stats(path) for path in train_paths]
    live_stats = [image_stats(path) for path in live_paths]
    train_mean = mean_stats(train_stats)
    live_mean = mean_stats(live_stats)
    delta = {key: live_mean[key] - train_mean[key] for key in train_mean}

    nearest = []
    for live_meta, live_stat in zip(live_rows, live_stats):
        closest = min(train_stats, key=lambda item: stat_distance(live_stat, item)) if train_stats else {}
        nearest.append(
            {
                "live": live_meta,
                "live_stats": live_stat,
                "nearest_train_path": closest.get("path", ""),
                "distance": stat_distance(live_stat, closest) if closest else None,
            }
        )

    warnings = []
    if abs(delta["brightness"]) > 0.08:
        warnings.append("Live brightness differs strongly from training images.")
    if abs(delta["contrast"]) > 0.04:
        warnings.append("Live contrast differs strongly from training images.")
    if abs(delta["edge_mean"]) > 0.04:
        warnings.append("Live edge/blur profile differs from training images.")
    for channel in ["mean_r", "mean_g", "mean_b"]:
        if abs(delta[channel]) > 0.08:
            warnings.append(f"Live {channel} differs strongly from training images.")

    report = {
        "train_jsonl": str(train_jsonl),
        "train_image_count": len(train_stats),
        "live_csv": args.live_csv,
        "live_image_count": len(live_stats),
        "train_mean": train_mean,
        "live_mean": live_mean,
        "live_minus_train": delta,
        "warnings": warnings,
        "nearest_examples": nearest,
    }
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({"output_json": str(output_path), "warnings": warnings, "live_image_count": len(live_stats)}, indent=2))


if __name__ == "__main__":
    main()
