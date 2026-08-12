#!/usr/bin/env python3
"""Train a camera-domain LSTM from CSV logs emitted by run_astra_lstm.

The CSV must contain, at minimum, timestamp_s, track_id, position_x_m,
position_z_m, velocity_x_mps, and velocity_z_mps.  Splitting is done by
track/session group to avoid leaking adjacent frames from one walk into both
training and validation.
"""

from __future__ import print_function

import argparse
import csv
import json
import os
import random
import sys

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

try:
    from .lstm_runtime import CameraTrajectoryLSTM, DIRECTION_LABELS, direction_index_from_path
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from jetson_astra_lstm.lstm_runtime import CameraTrajectoryLSTM, DIRECTION_LABELS, direction_index_from_path


def _load_checkpoint(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


class SequenceDataset(Dataset):
    def __init__(self, x, y, labels):
        self.x = torch.as_tensor(x, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.long)

    def __len__(self):
        return int(self.x.shape[0])

    def __getitem__(self, index):
        return self.x[index], self.y[index], self.labels[index]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train Astra camera LSTM")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--history", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=5.0e-4)
    parser.add_argument("--seed", type=int, default=20260812)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args(argv)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _float(row, key):
    value = row.get(key, "")
    if value is None or str(value).strip() == "":
        return None
    return float(value)


def load_groups(path):
    groups = {}
    with open(path, "r", newline="") as handle:
        reader = csv.DictReader(handle)
        required = (
            "timestamp_s", "track_id", "position_x_m", "position_z_m",
            "velocity_x_mps", "velocity_z_mps",
        )
        missing = [key for key in required if key not in (reader.fieldnames or [])]
        if missing:
            raise ValueError("CSV is missing columns: {}".format(", ".join(missing)))
        for row in reader:
            try:
                values = [_float(row, key) for key in required]
                if any(value is None for value in values):
                    continue
                timestamp, track_id, px, pz, vx, vz = values
                session = str(row.get("session_id", "default"))
                group_id = "{}::{}".format(session, int(track_id))
                groups.setdefault(group_id, []).append(
                    (timestamp, np.asarray([px, pz, vx, vz], dtype=np.float32))
                )
            except (TypeError, ValueError):
                continue
    for key in groups:
        groups[key].sort(key=lambda item: item[0])
    return {key: value for key, value in groups.items() if len(value) >= 2}


def make_samples(groups, history, horizon, stride):
    features = []
    targets = []
    labels = []
    sample_groups = []
    total = int(history) + int(horizon)
    for group_id, rows in groups.items():
        if len(rows) < total:
            continue
        for start in range(0, len(rows) - total + 1, max(1, int(stride))):
            history_rows = rows[start:start + history]
            future_rows = rows[start + history:start + total]
            x = np.stack([item[1] for item in history_rows], axis=0)
            current_position = x[-1, :2]
            future_positions = np.stack([item[1][:2] for item in future_rows], axis=0)
            y = future_positions - current_position.reshape(1, 2)
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                continue
            features.append(x)
            targets.append(y)
            labels.append(direction_index_from_path(y))
            sample_groups.append(group_id)
    if not features:
        raise ValueError(
            "No samples. Record at least history+horizon valid frames per track."
        )
    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
        np.asarray(sample_groups),
    )


def split_groups(group_ids, seed):
    unique = np.unique(group_ids)
    if unique.size < 3:
        raise ValueError(
            "Need at least three track/session groups for leakage-free train/val/test splits."
        )
    shuffled = unique.copy()
    rng = np.random.default_rng(seed)
    rng.shuffle(shuffled)
    n_train = max(1, int(round(0.70 * shuffled.size)))
    n_val = max(1, int(round(0.15 * shuffled.size)))
    if n_train + n_val >= shuffled.size:
        n_train = max(1, shuffled.size - 2)
        n_val = 1
    train = np.isin(group_ids, shuffled[:n_train])
    val = np.isin(group_ids, shuffled[n_train:n_train + n_val])
    test = np.isin(group_ids, shuffled[n_train + n_val:])
    return {"train": train, "val": val, "test": test}


def normalization(x_train, y_train):
    x_mean = x_train.mean(axis=(0, 1), keepdims=True)
    x_std = np.maximum(x_train.std(axis=(0, 1), keepdims=True), 1.0e-6)
    y_flat = y_train.reshape(y_train.shape[0], -1)
    y_mean = y_flat.mean(axis=0, keepdims=True)
    y_std = np.maximum(y_flat.std(axis=0, keepdims=True), 1.0e-6)
    return x_mean, x_std, y_mean, y_std


def run_epoch(model, loader, device, class_weights=None, optimizer=None):
    training = optimizer is not None
    model.train(training)
    ce = nn.CrossEntropyLoss(weight=class_weights)
    total_loss = 0.0
    total_count = 0
    all_mean = []
    all_target = []
    all_labels = []
    all_logits = []
    for x_batch, y_batch, labels in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        labels = labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        mean, log_std, logits = model(x_batch)
        nll = torch.mean(
            0.5 * torch.square(y_batch - mean) * torch.exp(-2.0 * log_std)
            + log_std
        )
        huber = nn.functional.smooth_l1_loss(mean, y_batch)
        classification = ce(logits, labels)
        loss = nll + 0.25 * huber + 0.5 * classification
        if training:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        count = int(x_batch.shape[0])
        total_loss += float(loss.detach()) * count
        total_count += count
        all_mean.append(mean.detach().cpu().numpy())
        all_target.append(y_batch.detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())
        all_logits.append(logits.detach().cpu().numpy())
    return {
        "loss": total_loss / max(1, total_count),
        "mean": np.concatenate(all_mean, axis=0),
        "target": np.concatenate(all_target, axis=0),
        "labels": np.concatenate(all_labels, axis=0),
        "logits": np.concatenate(all_logits, axis=0),
    }


def ade_fde(mean_n, target_n, y_mean, y_std, horizon):
    mean = (mean_n * y_std + y_mean).reshape(-1, horizon, 2)
    target = (target_n * y_std + y_mean).reshape(-1, horizon, 2)
    error = np.linalg.norm(mean - target, axis=2)
    return float(error.mean()), float(error[:, -1].mean())


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    groups = load_groups(args.csv)
    x, y, labels, sample_groups = make_samples(
        groups,
        args.history,
        args.horizon,
        args.stride,
    )
    split = split_groups(sample_groups, args.seed)
    x_mean, x_std, y_mean, y_std = normalization(x[split["train"]], y[split["train"]])
    x_norm = (x - x_mean) / x_std
    y_flat = y.reshape(y.shape[0], -1)
    y_norm = (y_flat - y_mean) / y_std

    train_dataset = SequenceDataset(x_norm[split["train"]], y_norm[split["train"]], labels[split["train"]])
    val_dataset = SequenceDataset(x_norm[split["val"]], y_norm[split["val"]], labels[split["val"]])
    test_dataset = SequenceDataset(x_norm[split["test"]], y_norm[split["test"]], labels[split["test"]])
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)
    model = CameraTrajectoryLSTM(
        4,
        args.hidden_size,
        args.horizon,
        dropout=0.10,
        direction_classes=len(DIRECTION_LABELS),
    ).to(device)
    counts = np.bincount(labels[split["train"]], minlength=len(DIRECTION_LABELS)).astype(np.float32)
    weights = counts.sum() / (len(DIRECTION_LABELS) * np.maximum(counts, 1.0))
    class_weights = torch.as_tensor(weights, dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=1.0e-5)

    output_dir = os.path.dirname(os.path.abspath(args.output))
    if output_dir and not os.path.isdir(output_dir):
        os.makedirs(output_dir)
    best_loss = float("inf")
    best_epoch = 0
    no_improvement = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        train_result = run_epoch(model, train_loader, device, class_weights, optimizer)
        with torch.no_grad():
            val_result = run_epoch(model, val_loader, device, class_weights)
        val_loss = val_result["loss"]
        ade, fde = ade_fde(val_result["mean"], val_result["target"], y_mean, y_std, args.horizon)
        history.append({"epoch": epoch, "train_loss": train_result["loss"], "val_loss": val_loss, "val_ADE_m": ade, "val_FDE_m": fde})
        print("epoch {:03d} train={:.5f} val={:.5f} ADE={:.4f} FDE={:.4f}".format(epoch, train_result["loss"], val_loss, ade, fde))
        if val_loss < best_loss - 1.0e-7:
            best_loss = val_loss
            best_epoch = epoch
            no_improvement = 0
            torch.save(
                {
                    "model_type": "camera_multitask_v1",
                    "state_dict": model.state_dict(),
                    "config": {
                        "hidden_size": args.hidden_size,
                        "dropout": 0.10,
                        "history_steps": args.history,
                        "horizon_steps": args.horizon,
                        "sample_time_s": 0.05,
                    },
                    "history_steps": args.history,
                    "horizon_steps": args.horizon,
                    "sample_time_s": 0.05,
                    "x_mean": x_mean,
                    "x_std": x_std,
                    "y_mean": y_mean,
                    "y_std": y_std,
                    "direction_labels": list(DIRECTION_LABELS),
                },
                args.output,
            )
        else:
            no_improvement += 1
        if no_improvement >= args.patience:
            break

    checkpoint = _load_checkpoint(args.output, device)
    model.load_state_dict(checkpoint["state_dict"])
    with torch.no_grad():
        test_result = run_epoch(model, test_loader, device, class_weights)
    test_ade, test_fde = ade_fde(test_result["mean"], test_result["target"], y_mean, y_std, args.horizon)
    report = {
        "samples": int(x.shape[0]),
        "groups": int(np.unique(sample_groups).size),
        "split_samples": {key: int(mask.sum()) for key, mask in split.items()},
        "best_epoch": int(best_epoch),
        "test_ADE_m": test_ade,
        "test_FDE_m": test_fde,
        "direction_labels": list(DIRECTION_LABELS),
        "class_counts_train": counts.astype(int).tolist(),
        "history": history,
        "checkpoint": os.path.abspath(args.output),
    }
    report_path = os.path.splitext(args.output)[0] + ".json"
    with open(report_path, "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({"test_ADE_m": test_ade, "test_FDE_m": test_fde, "checkpoint": args.output}, indent=2))


if __name__ == "__main__":
    main()
