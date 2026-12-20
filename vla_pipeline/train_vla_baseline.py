#!/usr/bin/env python3
"""Starter training script for the first JetArm VLA baseline."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.vla_finetune.action_vector import ACTION_VECTOR_DIM, encode_action_vector
from experiments.vla_finetune.vla_dataset import (
    JsonlStepDataset,
    build_vocab_from_jsonl,
    collate_vla_batch,
)


class SmallVisionEncoder(nn.Module):
    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.net(images)


class TextEncoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 64, out_dim: int = 128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(tokens)
        mask = (tokens != 0).unsqueeze(-1).float()
        summed = (embedded * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        mean_pooled = summed / denom
        return self.proj(mean_pooled)


class VLABaseline(nn.Module):
    def __init__(self, vocab_size: int, hidden_dim: int = 128):
        super().__init__()
        self.vision = SmallVisionEncoder(out_dim=hidden_dim)
        self.text = TextEncoder(vocab_size=vocab_size, out_dim=hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(256, ACTION_VECTOR_DIM),
        )

    def forward(self, images: torch.Tensor, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        vision_feat = self.vision(images)
        text_feat = self.text(tokens, lengths)
        fused = torch.cat([vision_feat, text_feat], dim=1)
        return self.head(fused)


def compute_loss(pred: torch.Tensor, target: torch.Tensor, discrete_pos_weight: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
    regression_pred = pred[:, :4]
    regression_target = target[:, :4]
    discrete_pred = pred[:, 4:]
    discrete_target = target[:, 4:]

    reg_loss = nn.functional.smooth_l1_loss(regression_pred, regression_target)
    cls_loss = nn.functional.binary_cross_entropy_with_logits(
        discrete_pred,
        discrete_target,
        pos_weight=discrete_pos_weight,
    )
    total = reg_loss + cls_loss

    with torch.no_grad():
        regression_mae = (regression_pred - regression_target).abs().mean().item()
        discrete_acc = ((torch.sigmoid(discrete_pred) > 0.5) == (discrete_target > 0.5)).float().mean().item()

    return total, {
        "loss": float(total.item()),
        "reg_loss": float(reg_loss.item()),
        "cls_loss": float(cls_loss.item()),
        "reg_mae": regression_mae,
        "discrete_acc": discrete_acc,
    }


def run_epoch(model, loader, optimizer, device, train: bool, discrete_pos_weight: torch.Tensor | None = None):
    model.train(mode=train)
    metrics = {"loss": 0.0, "reg_loss": 0.0, "cls_loss": 0.0, "reg_mae": 0.0, "discrete_acc": 0.0}
    steps = 0

    for batch in loader:
        images = batch["images"].to(device)
        tokens = batch["tokens"].to(device)
        lengths = batch["lengths"].to(device)
        targets = batch["targets"].to(device)

        with torch.set_grad_enabled(train):
            preds = model(images, tokens, lengths)
            loss, batch_metrics = compute_loss(preds, targets, discrete_pos_weight=discrete_pos_weight)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        for key in metrics:
            metrics[key] += batch_metrics[key]
        steps += 1

    if steps == 0:
        return metrics
    return {key: value / steps for key, value in metrics.items()}


def build_loaders(args):
    train_jsonl = Path(args.data_dir) / "train_steps.jsonl"
    val_jsonl = Path(args.data_dir) / "val_steps.jsonl"
    test_jsonl = Path(args.data_dir) / "test_steps.jsonl"

    vocab = build_vocab_from_jsonl(train_jsonl, min_freq=args.min_token_freq)

    train_ds = JsonlStepDataset(train_jsonl, vocab=vocab, image_size=args.image_size)
    val_ds = JsonlStepDataset(val_jsonl, vocab=vocab, image_size=args.image_size)
    test_ds = JsonlStepDataset(test_jsonl, vocab=vocab, image_size=args.image_size)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_vla_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_vla_batch,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_vla_batch,
    )
    return vocab, train_loader, val_loader, test_loader


def compute_discrete_pos_weight(dataset: JsonlStepDataset, device: str) -> torch.Tensor:
    positives = torch.zeros(ACTION_VECTOR_DIM - 4, dtype=torch.float32)
    total = 0
    for row in dataset.rows:
        encoded = torch.tensor(encode_action_vector(row.get("action_json", "{}")), dtype=torch.float32)
        positives += encoded[4:]
        total += 1
    negatives = max(total, 1) - positives
    pos_weight = negatives / positives.clamp(min=1.0)
    return pos_weight.to(device)


def save_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def save_history_plots(history: list[dict], output_dir: Path):
    epochs = [entry["epoch"] for entry in history]
    metrics = [
        ("loss", "Loss"),
        ("reg_mae", "Regression MAE"),
        ("discrete_acc", "Discrete Accuracy"),
    ]
    for key, title in metrics:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(epochs, [entry["train"][key] for entry in history], label="train")
        ax.plot(epochs, [entry["val"][key] for entry in history], label="val")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(key)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"{key}.png", dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train the first JetArm VLA baseline.")
    parser.add_argument(
        "--data-dir",
        default="experiments/vla_finetune/training_exports/balanced_v1",
        help="Directory containing train/val/test JSONL exports.",
    )
    parser.add_argument("--output-dir", default="experiments/vla_finetune/runs/vla_baseline_v1")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--min-token-freq", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    vocab, train_loader, val_loader, test_loader = build_loaders(args)
    discrete_pos_weight = compute_discrete_pos_weight(train_loader.dataset, args.device)
    model = VLABaseline(vocab_size=len(vocab), hidden_dim=args.hidden_dim).to(args.device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    best_val = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer,
            args.device,
            train=True,
            discrete_pos_weight=discrete_pos_weight,
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            optimizer,
            args.device,
            train=False,
            discrete_pos_weight=discrete_pos_weight,
        )
        epoch_record = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
        }
        history.append(epoch_record)
        print(json.dumps(epoch_record), flush=True)

        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "vocab": vocab,
                    "args": vars(args),
                    "best_val_loss": best_val,
                },
                output_dir / "best_model.pt",
            )

    checkpoint = torch.load(output_dir / "best_model.pt", map_location=args.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = run_epoch(
        model,
        test_loader,
        optimizer,
        args.device,
        train=False,
        discrete_pos_weight=discrete_pos_weight,
    )

    save_json(output_dir / "history.json", {"epochs": history, "test": test_metrics})
    save_json(output_dir / "vocab.json", vocab)
    save_history_plots(history, output_dir)
    save_json(
        output_dir / "run_config.json",
        {
            "args": vars(args),
            "vocab_size": len(vocab),
            "train_batches": len(train_loader),
            "val_batches": len(val_loader),
            "test_batches": len(test_loader),
            "discrete_pos_weight": discrete_pos_weight.detach().cpu().tolist(),
            "test_metrics": test_metrics,
        },
    )
    print(json.dumps({"test": test_metrics, "output_dir": str(output_dir)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
