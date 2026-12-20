#!/usr/bin/env python3
"""
Experiment 1 utilities for the JetArm LLM/VLM paper.

Usage:
  python3 tools/experiment1_metrics.py record --out /tmp/exp1_run1.jsonl
  python3 tools/experiment1_metrics.py summarize \
      --events /tmp/exp1_run1.jsonl \
      --manifest experiments/experiment1_trials_template.csv \
      --out experiments/exp1_run1_results.csv
  python3 tools/experiment1_metrics.py aggregate \
      --results experiments/exp1_run1_results.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Any


def normalize_text(text: str) -> str:
    text = (text or "").strip().lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def parse_bool(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("", "na", "n/a", "none", "null"):
        return None
    if text in ("1", "true", "yes", "y"):
        return True
    if text in ("0", "false", "no", "n"):
        return False
    return None


def first_event(events: list[dict[str, Any]], event_name: str) -> dict[str, Any] | None:
    for event in events:
        if event.get("event") == event_name:
            return event
    return None


def load_jsonl(path: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def load_manifest(path: str) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: str, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def group_trials(records: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    event_records = [
        record for record in records
        if record.get("topic") == "/experiment_event" and isinstance(record.get("data"), dict)
    ]
    event_records.sort(key=lambda item: item["data"].get("timestamp", item.get("recorded_at", 0.0)))

    trials: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    terminal_events = {"task_completed", "intent_failed"}

    for record in event_records:
        event = record["data"]
        if event.get("event") == "speech_received":
            if current:
                trials.append(current)
            current = [event]
            continue
        if not current:
            continue
        current.append(event)
        if event.get("event") in terminal_events:
            trials.append(current)
            current = []

    if current:
        trials.append(current)
    return trials


def group_legacy_trials(records: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    legacy = [
        record for record in records
        if record.get("topic") in ("/asr_node/voice_words", "/arm_status")
    ]
    legacy.sort(key=lambda item: item.get("recorded_at", 0.0))

    trials: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []

    for record in legacy:
        topic = record.get("topic")
        data = record.get("data", {})

        if topic == "/asr_node/voice_words":
            if current:
                trials.append(current)
            current = [record]
            continue

        if not current:
            continue

        current.append(record)
        status = data.get("status")
        if status in ("done", "not_understood"):
            trials.append(current)
            current = []

    if current:
        trials.append(current)
    return trials


def resolve_metric(row: dict[str, Any], manual_key: str, auto_key: str) -> Any:
    manual = parse_bool(row.get(manual_key))
    if manual is not None:
        return manual
    return parse_bool(row.get(auto_key))


def aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def ratio(values: list[bool]) -> float | None:
        if not values:
            return None
        return 100.0 * (sum(1 for value in values if value) / len(values))

    asr_values: list[bool] = []
    intent_values: list[bool] = []
    grounding_values: list[bool] = []
    grasp_values: list[bool] = []
    placement_values: list[bool] = []
    e2e_values: list[bool] = []
    times: list[float] = []

    for row in rows:
        asr = parse_bool(row.get("asr_match"))
        if asr is not None:
            asr_values.append(asr)

        intent = parse_bool(row.get("intent_parsing_correct"))
        if intent is not None:
            intent_values.append(intent)

        grounding = resolve_metric(row, "manual_object_grounding_correct", "auto_object_grounding_success")
        if grounding is not None:
            grounding_values.append(grounding)

        grasp = resolve_metric(row, "manual_grasp_success", "auto_grasp_success")
        if grasp is not None:
            grasp_values.append(grasp)

        if (row.get("expected_place") or "").strip():
            placement = resolve_metric(row, "manual_placement_success", "auto_placement_success")
            if placement is not None:
                placement_values.append(placement)

        e2e = resolve_metric(row, "manual_end_to_end_success", "auto_end_to_end_success")
        if e2e is not None:
            e2e_values.append(e2e)

        task_time = row.get("task_time_sec")
        if task_time not in ("", None):
            try:
                times.append(float(task_time))
            except ValueError:
                pass

    summary = {
        "num_trials": len(rows),
        "ASR accuracy (%)": ratio(asr_values),
        "intent parsing accuracy (%)": ratio(intent_values),
        "object grounding accuracy (%)": ratio(grounding_values),
        "grasp success rate (%)": ratio(grasp_values),
        "placement success rate (%)": ratio(placement_values),
        "end-to-end task success rate (%)": ratio(e2e_values),
        "average task completion time (s)": round(sum(times) / len(times), 3) if times else None,
    }
    return summary


def summarize_trials(events_path: str, manifest_path: str, out_path: str) -> dict[str, Any]:
    records = load_jsonl(events_path)
    manifest_rows = load_manifest(manifest_path)
    grouped_trials = group_trials(records)
    legacy_mode = False

    if not grouped_trials:
        grouped_trials = group_legacy_trials(records)
        legacy_mode = True

    results: list[dict[str, Any]] = []
    for index, trial_events in enumerate(grouped_trials):
        manifest = manifest_rows[index] if index < len(manifest_rows) else {}
        if legacy_mode:
            speech_record = next((item for item in trial_events if item.get("topic") == "/asr_node/voice_words"), {})
            status_records = [item for item in trial_events if item.get("topic") == "/arm_status"]
            recognized_text = speech_record.get("data", {}).get("text", "")
            statuses = [item.get("data", {}).get("status") for item in status_records]
            speech = {
                "raw_text": recognized_text,
                "timestamp": speech_record.get("recorded_at"),
            }
            intent = {}
            grounding = {}
            grasp = {}
            placement = {}
            completed = {
                "success": "done" in statuses and any(str(status).startswith("picking_") for status in statuses),
                "timestamp": status_records[-1].get("recorded_at") if status_records else None,
            }
            if any(str(status).startswith("picking_") for status in statuses):
                grasp["success"] = True
            if any(str(status).startswith("placing_") for status in statuses):
                placement["success"] = True
            if "not_understood" in statuses:
                completed["success"] = False
            if speech.get("timestamp") is not None and completed.get("timestamp") is not None:
                completed["duration_sec"] = round(
                    float(completed["timestamp"]) - float(speech["timestamp"]), 3
                )
        else:
            speech = first_event(trial_events, "speech_received") or {}
            intent = first_event(trial_events, "intent_result") or {}
            grounding = first_event(trial_events, "object_grounding_result") or {}
            grasp = first_event(trial_events, "grasp_result") or {}
            placement = first_event(trial_events, "placement_result") or {}
            completed = first_event(trial_events, "task_completed") or {}

        recognized_text = speech.get("raw_text", "")
        expected_asr = manifest.get("expected_asr") or manifest.get("command_text") or ""
        expected_action = manifest.get("expected_action", "")
        expected_color = manifest.get("expected_color", "")
        expected_place = manifest.get("expected_place", "")

        parsed_action = intent.get("parsed_action") or ""
        parsed_color = intent.get("parsed_color") or ""
        parsed_place = intent.get("parsed_place") or ""

        if legacy_mode and not (parsed_action or parsed_color or parsed_place):
            text_norm = normalize_text(recognized_text)
            if "red" in text_norm:
                parsed_color = "red"
            elif "blue" in text_norm:
                parsed_color = "blue"
            elif "green" in text_norm:
                parsed_color = "green"

            if " left" in f" {text_norm} ":
                parsed_place = "left"
            elif " right" in f" {text_norm} ":
                parsed_place = "right"
            elif any(token in text_norm for token in (" center", " centre", " middle")):
                parsed_place = "center"

        asr_match = None
        if expected_asr:
            asr_match = normalize_text(recognized_text) == normalize_text(expected_asr)

        intent_correct = None
        if expected_action:
            intent_correct = parsed_action == expected_action
        elif expected_color or expected_place:
            intent_correct = (
                (parsed_color or "") == expected_color and
                (parsed_place or "") == expected_place
            )

        trial_start = speech.get("timestamp")
        trial_end = completed.get("timestamp")
        task_time = completed.get("duration_sec")
        if task_time is None and trial_start is not None and trial_end is not None:
            task_time = round(float(trial_end) - float(trial_start), 3)

        results.append({
            "trial_index": index + 1,
            "trial_id": manifest.get("trial_id", f"T{index + 1:02d}"),
            "pipeline": manifest.get("pipeline", ""),
            "command_text": manifest.get("command_text", ""),
            "expected_asr": expected_asr,
            "recognized_text": recognized_text,
            "asr_match": asr_match,
            "expected_action": expected_action,
            "expected_color": expected_color,
            "expected_place": expected_place,
            "parsed_action": parsed_action,
            "parsed_color": parsed_color,
            "parsed_place": parsed_place,
            "intent_parsing_correct": intent_correct,
            "auto_object_grounding_success": grounding.get("success"),
            "auto_grasp_success": grasp.get("success"),
            "auto_placement_success": placement.get("success"),
            "auto_end_to_end_success": completed.get("success"),
            "task_time_sec": task_time,
            "manual_object_grounding_correct": "",
            "manual_grasp_success": "",
            "manual_placement_success": "",
            "manual_end_to_end_success": "",
            "notes": "",
        })

    fieldnames = list(results[0].keys()) if results else [
        "trial_index", "trial_id", "pipeline", "command_text", "expected_asr",
        "recognized_text", "asr_match", "expected_action", "expected_color",
        "expected_place", "parsed_action", "parsed_color", "parsed_place",
        "intent_parsing_correct", "auto_object_grounding_success",
        "auto_grasp_success", "auto_placement_success", "auto_end_to_end_success",
        "task_time_sec", "manual_object_grounding_correct", "manual_grasp_success",
        "manual_placement_success", "manual_end_to_end_success", "notes",
    ]
    write_csv(out_path, results, fieldnames)

    summary = aggregate_rows(results)
    summary_path = os.path.splitext(out_path)[0] + "_summary.json"
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def aggregate_results(results_path: str) -> dict[str, Any]:
    with open(results_path, "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return aggregate_rows(rows)


@dataclass
class RecorderConfig:
    out_path: str


def record_events(config: RecorderConfig) -> None:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String

    os.makedirs(os.path.dirname(config.out_path), exist_ok=True)

    class Recorder(Node):
        def __init__(self) -> None:
            super().__init__("experiment1_recorder")
            self._out_handle = open(config.out_path, "a", encoding="utf-8")
            self.create_subscription(String, "/experiment_event", self.on_experiment_event, 100)
            self.create_subscription(String, "/asr_node/voice_words", self.on_asr, 100)
            self.create_subscription(String, "/arm_status", self.on_arm_status, 100)
            self.get_logger().info(f"Recording experiment events to {config.out_path}")

        def write_record(self, topic: str, payload: Any) -> None:
            record = {
                "topic": topic,
                "recorded_at": round(time.time(), 3),
                "data": payload,
            }
            self._out_handle.write(json.dumps(record, ensure_ascii=True) + "\n")
            self._out_handle.flush()

        def on_experiment_event(self, msg: String) -> None:
            try:
                payload = json.loads(msg.data)
            except json.JSONDecodeError:
                payload = {"raw": msg.data}
            self.write_record("/experiment_event", payload)

        def on_asr(self, msg: String) -> None:
            self.write_record("/asr_node/voice_words", {"text": msg.data})

        def on_arm_status(self, msg: String) -> None:
            self.write_record("/arm_status", {"status": msg.data})

        def destroy_node(self) -> bool:
            try:
                self._out_handle.close()
            finally:
                return super().destroy_node()

    rclpy.init()
    node = Recorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


def print_summary(summary: dict[str, Any]) -> None:
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    record_parser = subparsers.add_parser("record")
    record_parser.add_argument("--out", required=True, help="JSONL output path")

    summarize_parser = subparsers.add_parser("summarize")
    summarize_parser.add_argument("--events", required=True, help="Recorded JSONL event file")
    summarize_parser.add_argument("--manifest", required=True, help="Trial manifest CSV")
    summarize_parser.add_argument("--out", required=True, help="Per-trial results CSV")

    aggregate_parser = subparsers.add_parser("aggregate")
    aggregate_parser.add_argument("--results", required=True, help="Per-trial results CSV")

    args = parser.parse_args()
    if args.command == "record":
        record_events(RecorderConfig(out_path=args.out))
    elif args.command == "summarize":
        print_summary(summarize_trials(args.events, args.manifest, args.out))
    elif args.command == "aggregate":
        print_summary(aggregate_results(args.results))
    else:
        parser.error(f"Unknown command {args.command}")


if __name__ == "__main__":
    main()
