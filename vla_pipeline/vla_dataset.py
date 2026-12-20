#!/usr/bin/env python3
"""Dataset utilities for the first JetArm VLA baseline."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset

from experiments.vla_finetune.action_vector import ACTION_VECTOR_DIM, encode_action_vector


TOKEN_RE = re.compile(r"[a-z0-9']+")

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def tokenize_instruction(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())


def build_vocab_from_jsonl(jsonl_path: str | Path, min_freq: int = 1) -> dict[str, int]:
    counter: Counter[str] = Counter()
    with open(jsonl_path, "r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            counter.update(tokenize_instruction(record.get("instruction", "")))

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for token, freq in sorted(counter.items()):
        if freq >= min_freq:
            vocab[token] = len(vocab)
    return vocab


class JsonlStepDataset(Dataset):
    def __init__(
        self,
        jsonl_path: str | Path,
        vocab: dict[str, int],
        image_size: int = 224,
    ):
        self.jsonl_path = Path(jsonl_path)
        self.vocab = vocab
        with open(self.jsonl_path, "r", encoding="utf-8") as handle:
            self.rows = [json.loads(line) for line in handle]

        self.image_size = int(image_size)
        self._norm_mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        self._norm_std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.rows)

    def _encode_instruction(self, text: str) -> list[int]:
        tokens = tokenize_instruction(text)
        return [self.vocab.get(token, self.vocab[UNK_TOKEN]) for token in tokens] or [self.vocab[UNK_TOKEN]]

    def _transform_image(self, image: Image.Image) -> torch.Tensor:
        image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        image_tensor = torch.frombuffer(image.tobytes(), dtype=torch.uint8)
        image_tensor = image_tensor.view(image.height, image.width, 3).permute(2, 0, 1).float() / 255.0
        return (image_tensor - self._norm_mean) / self._norm_std

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        image_path = Path(row["image_path"])
        if not image_path.is_absolute():
            image_path = self.jsonl_path.parent / image_path
        image = Image.open(image_path).convert("RGB")
        image_tensor = self._transform_image(image)

        token_ids = torch.tensor(self._encode_instruction(row.get("instruction", "")), dtype=torch.long)
        target = torch.tensor(encode_action_vector(row.get("action_json", "{}")), dtype=torch.float32)
        if target.numel() != ACTION_VECTOR_DIM:
            raise ValueError(f"Target size mismatch for row {index}: {target.numel()} != {ACTION_VECTOR_DIM}")

        return {
            "image": image_tensor,
            "tokens": token_ids,
            "target": target,
            "instruction": row.get("instruction", ""),
            "action_type": row.get("action_type", ""),
            "episode": row.get("episode", ""),
            "step_index": int(row.get("step_index", 0)),
        }


def collate_vla_batch(batch: list[dict]) -> dict:
    images = torch.stack([item["image"] for item in batch], dim=0)
    targets = torch.stack([item["target"] for item in batch], dim=0)
    lengths = torch.tensor([item["tokens"].numel() for item in batch], dtype=torch.long)
    max_len = int(lengths.max().item()) if len(batch) else 0
    tokens = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, item in enumerate(batch):
        tokens[i, : item["tokens"].numel()] = item["tokens"]

    return {
        "images": images,
        "tokens": tokens,
        "lengths": lengths,
        "targets": targets,
        "instructions": [item["instruction"] for item in batch],
        "action_types": [item["action_type"] for item in batch],
        "episodes": [item["episode"] for item in batch],
        "step_indices": [item["step_index"] for item in batch],
    }
