#!/usr/bin/env python3
"""Create a less-redundant VLA export from an existing step-level export.

This script keeps:
- all non-cartesian actions
- a small context window around those actions
- periodic cartesian anchor steps
- large cartesian moves
- the first and last frame of every episode

The goal is to reduce thousands of near-duplicate tiny deltas that encourage
the baseline to predict an average near-zero action.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import shutil


def read_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def cartesian_magnitude(action: dict) -> float:
    return (
        abs(float(action.get("dx", 0.0)))
        + abs(float(action.get("dy", 0.0)))
        + abs(float(action.get("dz", 0.0)))
        + abs(float(action.get("dpitch", 0.0)))
    )


def filter_episode_rows(
    rows: list[dict],
    *,
    stride: int,
    context: int,
    large_move_threshold: float,
    keep_first_n: int,
    keep_last_n: int,
) -> list[dict]:
    indexed = sorted(rows, key=lambda row: int(row["step_index"]))
    count = len(indexed)
    keep = set()

    for i in range(min(keep_first_n, count)):
        keep.add(i)
    for i in range(max(0, count - keep_last_n), count):
        keep.add(i)

    for i, row in enumerate(indexed):
        action = json.loads(row["action_json"])
        action_type = action.get("action_type", "")

        if i % stride == 0:
            keep.add(i)

        if action_type != "cartesian_delta":
            for j in range(max(0, i - context), min(count, i + context + 1)):
                keep.add(j)
            continue

        if cartesian_magnitude(action) >= large_move_threshold:
            keep.add(i)

    return [indexed[i] for i in sorted(keep)]


def summarize(rows: list[dict]) -> dict:
    action_counts: dict[str, int] = defaultdict(int)
    by_instruction: dict[str, int] = defaultdict(int)
    for row in rows:
        action_counts[row["action_type"]] += 1
        by_instruction[row["instruction"]] += 1
    return {
        "rows": len(rows),
        "instructions": len(by_instruction),
        "action_types": dict(sorted(action_counts.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild a more informative VLA export.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--context", type=int, default=2)
    parser.add_argument("--large-move-threshold", type=float, default=0.01)
    parser.add_argument("--keep-first-n", type=int, default=3)
    parser.add_argument("--keep-last-n", type=int, default=3)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    spec_path = input_dir / "dataset_spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    spec["source_export"] = str(input_dir)
    spec["description"] = spec.get("description", "") + " Filtered to keep more informative steps."
    spec["filtering"] = {
        "stride": args.stride,
        "context": args.context,
        "large_move_threshold": args.large_move_threshold,
        "keep_first_n": args.keep_first_n,
        "keep_last_n": args.keep_last_n,
    }

    summaries = {}
    copied_images = set()
    copied_depth = set()
    for split in ("train", "val", "test"):
        episode_csv = input_dir / f"{split}_episodes.csv"
        step_csv = input_dir / f"{split}_steps.csv"
        step_jsonl = input_dir / f"{split}_steps.jsonl"

        episode_rows: list[dict]
        with open(episode_csv, "r", encoding="utf-8", newline="") as handle:
            episode_rows = list(csv.DictReader(handle))
        step_rows = read_jsonl(step_jsonl)

        grouped: dict[str, list[dict]] = defaultdict(list)
        for row in step_rows:
            grouped[row["episode"]].append(row)

        filtered_rows: list[dict] = []
        kept_episodes = []
        for episode in episode_rows:
            episode_name = episode["episode"]
            kept = filter_episode_rows(
                grouped[episode_name],
                stride=args.stride,
                context=args.context,
                large_move_threshold=args.large_move_threshold,
                keep_first_n=args.keep_first_n,
                keep_last_n=args.keep_last_n,
            )
            if kept:
                filtered_rows.extend(kept)
                kept_episodes.append(episode)

        for row in filtered_rows:
            image_path = Path(row["image_path"])
            if not image_path.is_absolute():
                src_image = input_dir / image_path
                dst_image = output_dir / image_path
                dst_image.parent.mkdir(parents=True, exist_ok=True)
                if image_path.as_posix() not in copied_images:
                    shutil.copy2(src_image, dst_image)
                    copied_images.add(image_path.as_posix())

            depth_text = row.get("depth_path", "")
            if depth_text:
                depth_path = Path(depth_text)
                if not depth_path.is_absolute():
                    src_depth = input_dir / depth_path
                    dst_depth = output_dir / depth_path
                    dst_depth.parent.mkdir(parents=True, exist_ok=True)
                    if depth_path.as_posix() not in copied_depth:
                        shutil.copy2(src_depth, dst_depth)
                        copied_depth.add(depth_path.as_posix())

        fieldnames = list(filtered_rows[0].keys()) if filtered_rows else []
        write_csv(output_dir / f"{split}_episodes.csv", kept_episodes, list(episode_rows[0].keys()) if episode_rows else [])
        write_csv(output_dir / f"{split}_steps.csv", filtered_rows, fieldnames)
        write_jsonl(output_dir / f"{split}_steps.jsonl", filtered_rows)
        summaries[split] = {
            "original_rows": len(step_rows),
            "filtered_rows": len(filtered_rows),
            "kept_fraction": round(len(filtered_rows) / max(1, len(step_rows)), 4),
            **summarize(filtered_rows),
        }

    with open(output_dir / "dataset_spec.json", "w", encoding="utf-8") as handle:
        json.dump(spec, handle, indent=2)

    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "summary": summaries,
                "copied_images": len(copied_images),
                "copied_depth_files": len(copied_depth),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
