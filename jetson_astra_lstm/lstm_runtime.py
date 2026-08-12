"""PyTorch runtime for camera-trained and existing probabilistic LSTM models."""

from __future__ import print_function

import math

import numpy as np
import torch
from torch import nn


DIRECTION_LABELS = (
    "stationary",
    "left",
    "right",
    "approaching",
    "receding",
)


def _load_checkpoint(path, device):
    """Load checkpoints across PyTorch versions before/after 2.6."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        # ``weights_only`` was added after the Jetson Nano wheels commonly in
        # use.  This fallback is for a local checkpoint supplied by the user.
        return torch.load(path, map_location=device)


class CameraTrajectoryLSTM(nn.Module):
    """Compact multitask LSTM used by ``train_camera_lstm.py``."""

    def __init__(self, input_size, hidden_size, horizon, dropout=0.0,
                 direction_classes=5):
        super(CameraTrajectoryLSTM, self).__init__()
        self.horizon = int(horizon)
        self.lstm = nn.LSTM(
            input_size=int(input_size),
            hidden_size=int(hidden_size),
            num_layers=1,
            batch_first=True,
        )
        self.shared = nn.Sequential(
            nn.Linear(int(hidden_size), int(hidden_size)),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
        )
        self.mean_head = nn.Linear(int(hidden_size), 2 * self.horizon)
        self.log_std_head = nn.Linear(int(hidden_size), 2 * self.horizon)
        self.direction_head = nn.Linear(int(hidden_size), int(direction_classes))

    def forward(self, inputs, min_log_std=-4.0, max_log_std=1.0):
        sequence, _ = self.lstm(inputs)
        feature = self.shared(sequence[:, -1, :])
        mean = self.mean_head(feature)
        log_std = torch.clamp(
            self.log_std_head(feature),
            min=float(min_log_std),
            max=float(max_log_std),
        )
        logits = self.direction_head(feature)
        return mean, log_std, logits


class LegacyProbabilisticTrajectoryLSTM(nn.Module):
    """Architecture used by the repository's existing probabilistic model."""

    def __init__(self, input_size, hidden_size, horizon, dropout=0.10):
        super(LegacyProbabilisticTrajectoryLSTM, self).__init__()
        self.horizon = int(horizon)
        self.lstm = nn.LSTM(
            input_size=int(input_size),
            hidden_size=int(hidden_size),
            num_layers=1,
            batch_first=True,
        )
        self.shared = nn.Sequential(
            nn.Linear(int(hidden_size), int(hidden_size)),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
        )
        self.mean_head = nn.Linear(int(hidden_size), 2 * self.horizon)
        self.log_std_head = nn.Linear(int(hidden_size), 2 * self.horizon)
        self.maneuver_head = nn.Linear(int(hidden_size), 2)

    def forward(self, inputs, min_log_std=-4.0, max_log_std=1.0):
        sequence, _ = self.lstm(inputs)
        feature = self.shared(sequence[:, -1, :])
        mean = self.mean_head(feature)
        log_std = torch.clamp(
            self.log_std_head(feature),
            min=float(min_log_std),
            max=float(max_log_std),
        )
        logits = self.maneuver_head(feature)
        return mean, log_std, logits


def direction_index_from_path(path_xz, threshold_m=0.015):
    """Map a predicted x/z path to the five camera-relative direction labels."""
    path = np.asarray(path_xz, dtype=np.float32).reshape(-1, 2)
    if path.shape[0] == 0:
        return 0
    if path.shape[0] == 1:
        delta = path[0]
    else:
        count = min(3, path.shape[0] - 1)
        delta = np.diff(path[-(count + 1):], axis=0).mean(axis=0)
        if float(np.linalg.norm(delta)) < float(threshold_m):
            delta = path[-1]
    lateral = float(delta[0])
    longitudinal = float(delta[1])
    magnitude = float(np.linalg.norm(delta))
    if magnitude < float(threshold_m):
        return 0
    if abs(lateral) >= 1.25 * abs(longitudinal):
        return 2 if lateral > 0.0 else 1
    return 3 if longitudinal < 0.0 else 4


def direction_angle_deg(path_xz):
    path = np.asarray(path_xz, dtype=np.float32).reshape(-1, 2)
    if path.shape[0] == 0:
        return 0.0
    if path.shape[0] == 1:
        delta = path[0]
    else:
        delta = path[-1] - path[-2]
    # Zero degrees means away from the camera, positive means right.
    return float(np.degrees(np.arctan2(float(delta[0]), float(delta[1]))))


class Prediction(object):
    def __init__(self, future_displacements, sigma, direction,
                 direction_confidence, direction_angle_deg, probabilities):
        self.future_displacements = future_displacements
        self.sigma = sigma
        self.direction = direction
        self.direction_confidence = float(direction_confidence)
        self.direction_angle_deg = float(direction_angle_deg)
        self.probabilities = probabilities


class LSTMRuntime(object):
    """Load one checkpoint and produce future x/z displacements online."""

    def __init__(self, checkpoint_path, device="auto", history_steps=None):
        self.device = self._resolve_device(device)
        checkpoint = _load_checkpoint(checkpoint_path, self.device)
        if not isinstance(checkpoint, dict):
            raise ValueError("The checkpoint must be a PyTorch dictionary.")
        state_dict = checkpoint.get("state_dict", checkpoint.get("model_state_dict"))
        if state_dict is None:
            raise KeyError("Checkpoint has no state_dict/model_state_dict.")

        config = checkpoint.get("config", {})
        if not isinstance(config, dict):
            config = {}
        x_mean = np.asarray(checkpoint.get("x_mean"), dtype=np.float32)
        x_std = np.asarray(checkpoint.get("x_std"), dtype=np.float32)
        y_mean = np.asarray(checkpoint.get("y_mean"), dtype=np.float32)
        y_std = np.asarray(checkpoint.get("y_std"), dtype=np.float32)
        if x_mean.size != 4 or x_std.size != 4:
            raise ValueError("LSTM checkpoint must contain four input statistics.")
        if y_mean.size == 0 or y_std.size != y_mean.size or y_mean.size % 2:
            raise ValueError("Invalid y_mean/y_std in LSTM checkpoint.")

        self.x_mean = x_mean.reshape(1, 1, 4)
        self.x_std = np.maximum(x_std.reshape(1, 1, 4), 1.0e-6)
        self.y_mean = y_mean.reshape(-1)
        self.y_std = np.maximum(y_std.reshape(-1), 1.0e-6)
        self.horizon_steps = int(
            checkpoint.get("horizon_steps", config.get("horizon_steps", y_mean.size // 2))
        )
        self.history_steps = int(
            history_steps if history_steps is not None else checkpoint.get(
                "history_steps", config.get("history_steps", 8)
            )
        )
        self.sample_time_s = float(
            checkpoint.get("sample_time_s", config.get("sample_time_s", 0.05))
        )
        hidden_size = int(config.get("hidden_size", checkpoint.get("hidden_size", 128)))
        dropout = float(config.get("dropout", 0.10))
        model_type = checkpoint.get("model_type", config.get("model_type", ""))
        is_camera_model = (
            model_type == "camera_multitask_v1"
            or any(key.startswith("direction_head") for key in state_dict.keys())
        )
        if is_camera_model:
            self.model = CameraTrajectoryLSTM(
                4,
                hidden_size,
                self.horizon_steps,
                dropout=dropout,
                direction_classes=len(DIRECTION_LABELS),
            )
            self.camera_model = True
        else:
            self.model = LegacyProbabilisticTrajectoryLSTM(
                4,
                hidden_size,
                self.horizon_steps,
                dropout=dropout,
            )
            self.camera_model = False
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def _resolve_device(device):
        requested = str(device).lower()
        if requested == "auto":
            requested = "cuda" if torch.cuda.is_available() else "cpu"
        if requested.startswith("cuda") and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(requested)

    def predict(self, feature_history):
        history = np.asarray(feature_history, dtype=np.float32)
        if history.ndim != 2 or history.shape[1] != 4:
            raise ValueError("Feature history must have shape [N, 4].")
        if history.shape[0] < self.history_steps:
            raise ValueError(
                "Need {} history frames, got {}.".format(
                    self.history_steps, history.shape[0]
                )
            )
        history = history[-self.history_steps:]
        if not np.isfinite(history).all():
            raise ValueError("Feature history contains NaN or Inf.")
        normalized = (history.reshape(1, self.history_steps, 4) - self.x_mean) / self.x_std
        tensor = torch.from_numpy(normalized.astype(np.float32)).to(self.device)
        with torch.no_grad():
            mean_n, log_std_n, direction_logits = self.model(tensor)
        mean_n = mean_n.detach().cpu().numpy().reshape(-1)
        log_std_n = log_std_n.detach().cpu().numpy().reshape(-1)
        future = (mean_n * self.y_std + self.y_mean).reshape(self.horizon_steps, 2)
        sigma = np.abs(np.exp(log_std_n) * self.y_std).reshape(self.horizon_steps, 2)

        if self.camera_model:
            logits = direction_logits.detach().cpu().numpy().reshape(-1)
            logits = logits - np.max(logits)
            probabilities = np.exp(logits)
            probabilities /= max(1.0e-9, float(np.sum(probabilities)))
            direction_index = int(np.argmax(probabilities))
            direction_confidence = float(probabilities[direction_index])
        else:
            direction_index = direction_index_from_path(future)
            probabilities = None
            uncertainty = float(np.mean(np.linalg.norm(sigma[-3:], axis=1)))
            displacement = float(np.linalg.norm(future[-1] - future[-2])) if future.shape[0] > 1 else float(np.linalg.norm(future[-1]))
            direction_confidence = displacement / max(1.0e-6, displacement + uncertainty)

        direction = DIRECTION_LABELS[direction_index]
        return Prediction(
            future,
            sigma,
            direction,
            np.clip(direction_confidence, 0.0, 1.0),
            direction_angle_deg(future),
            probabilities,
        )
