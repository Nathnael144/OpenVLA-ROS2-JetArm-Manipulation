#!/usr/bin/env python3
"""Action vector definition for the first JetArm VLA baseline.

The baseline predicts a fixed 10-D target vector:

0. dx_norm          normalized Cartesian x delta
1. dy_norm          normalized Cartesian y delta
2. dz_norm          normalized Cartesian z delta
3. dpitch_norm      normalized pitch delta
4. gripper_open     binary flag
5. gripper_close    binary flag
6. go_home          binary flag
7. zone_left        binary flag
8. zone_center      binary flag
9. zone_right       binary flag

Continuous dimensions are normalized into roughly [-1, 1] using simple
teleoperation-informed scales. Discrete dimensions remain 0/1.
"""

from __future__ import annotations

import json
from typing import Iterable


ACTION_VECTOR_FIELDS = (
    "dx_norm",
    "dy_norm",
    "dz_norm",
    "dpitch_norm",
    "gripper_open",
    "gripper_close",
    "go_home",
    "zone_left",
    "zone_center",
    "zone_right",
)

CONTINUOUS_FIELDS = ACTION_VECTOR_FIELDS[:4]
DISCRETE_FIELDS = ACTION_VECTOR_FIELDS[4:]

ACTION_NORMALIZATION = {
    "dx": 0.02,
    "dy": 0.02,
    "dz": 0.02,
    "dpitch": 5.0,
}

ACTION_VECTOR_DIM = len(ACTION_VECTOR_FIELDS)


def _clip_unit(value: float) -> float:
    return max(-1.0, min(1.0, float(value)))


def normalize_delta(value: float, scale: float) -> float:
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    return _clip_unit(float(value) / scale)


def denormalize_delta(value: float, scale: float) -> float:
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    return float(value) * scale


def parse_action(action: str | dict) -> dict:
    if isinstance(action, dict):
        return action
    if isinstance(action, str):
        return json.loads(action)
    raise TypeError(f"Unsupported action type: {type(action)!r}")


def encode_action_vector(action: str | dict) -> list[float]:
    """Convert a raw teleop action payload into the 10-D baseline target."""
    payload = parse_action(action)
    action_type = payload.get("action_type", "")
    vector = [0.0] * ACTION_VECTOR_DIM

    if action_type == "cartesian_delta":
        vector[0] = normalize_delta(payload.get("dx", 0.0), ACTION_NORMALIZATION["dx"])
        vector[1] = normalize_delta(payload.get("dy", 0.0), ACTION_NORMALIZATION["dy"])
        vector[2] = normalize_delta(payload.get("dz", 0.0), ACTION_NORMALIZATION["dz"])
        vector[3] = normalize_delta(payload.get("dpitch", 0.0), ACTION_NORMALIZATION["dpitch"])
    elif action_type == "gripper":
        value = int(payload.get("value", 0))
        # Current teleop conventions: ~200=open, ~600=close.
        if value <= 300:
            vector[4] = 1.0
        else:
            vector[5] = 1.0
    elif action_type in {"home", "home_fallback"}:
        vector[6] = 1.0
    elif action_type == "named_zone":
        zone = str(payload.get("zone", "")).lower().strip()
        if zone == "left":
            vector[7] = 1.0
        elif zone == "center":
            vector[8] = 1.0
        elif zone == "right":
            vector[9] = 1.0

    return vector


def decode_action_vector(vector: Iterable[float]) -> dict:
    values = list(float(v) for v in vector)
    if len(values) != ACTION_VECTOR_DIM:
        raise ValueError(f"Expected {ACTION_VECTOR_DIM} values, got {len(values)}")

    decoded = {
        "dx": denormalize_delta(values[0], ACTION_NORMALIZATION["dx"]),
        "dy": denormalize_delta(values[1], ACTION_NORMALIZATION["dy"]),
        "dz": denormalize_delta(values[2], ACTION_NORMALIZATION["dz"]),
        "dpitch": denormalize_delta(values[3], ACTION_NORMALIZATION["dpitch"]),
        "gripper_open": values[4],
        "gripper_close": values[5],
        "go_home": values[6],
        "zone_left": values[7],
        "zone_center": values[8],
        "zone_right": values[9],
    }
    return decoded
