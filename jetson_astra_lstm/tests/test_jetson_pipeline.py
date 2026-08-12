#!/usr/bin/env python3
"""Hardware-free smoke tests for geometry, tracking, and LSTM outputs."""

from __future__ import print_function

import unittest
import tempfile

import numpy as np
import torch

from jetson_astra_lstm.detector import Detection
from jetson_astra_lstm.geometry import CameraIntrinsics
from jetson_astra_lstm.lstm_runtime import (
    CameraTrajectoryLSTM,
    DIRECTION_LABELS,
    LSTMRuntime,
    direction_index_from_path,
)
from jetson_astra_lstm.tracker import MultiObjectTracker


class PipelineSmokeTests(unittest.TestCase):
    def test_deproject_and_project(self):
        intrinsics = CameraIntrinsics(100, 80, 100.0, 100.0, 50.0, 40.0)
        point = intrinsics.deproject(60.0, 50.0, 2.0)
        self.assertTrue(np.allclose(point, [0.2, 0.2, 2.0]))
        pixel = intrinsics.project(point)
        self.assertTrue(np.allclose(pixel, [60.0, 50.0]))

    def test_tracker_estimates_lateral_speed(self):
        intrinsics = CameraIntrinsics(100, 80, 100.0, 100.0, 50.0, 40.0)
        depth = np.full((80, 100), 2000, dtype=np.uint16)
        tracker = MultiObjectTracker(
            history_steps=3,
            smooth_alpha=1.0,
            max_match_distance_px=40.0,
        )
        first = tracker.update(
            [Detection((40, 20, 20, 30), 0.9)],
            depth,
            intrinsics,
            0.0,
            (80, 100, 3),
        )
        second = tracker.update(
            [Detection((45, 20, 20, 30), 0.9)],
            depth,
            intrinsics,
            0.1,
            (80, 100, 3),
        )
        self.assertEqual(len(first), 1)
        self.assertEqual(len(second), 1)
        self.assertEqual(first[0].track_id, second[0].track_id)
        self.assertGreater(float(second[0].velocity_xyz_mps[0]), 0.1)

    def test_direction_labels(self):
        right = np.asarray([[0.02, 0.01], [0.08, 0.02]], dtype=np.float32)
        approaching = np.asarray([[0.0, -0.02], [0.0, -0.08]], dtype=np.float32)
        self.assertEqual(DIRECTION_LABELS[direction_index_from_path(right)], "right")
        self.assertEqual(DIRECTION_LABELS[direction_index_from_path(approaching)], "approaching")

    def test_camera_lstm_shape(self):
        model = CameraTrajectoryLSTM(4, 8, 5, direction_classes=5)
        mean, log_std, logits = model(torch.zeros(2, 8, 4))
        self.assertEqual(tuple(mean.shape), (2, 10))
        self.assertEqual(tuple(log_std.shape), (2, 10))
        self.assertEqual(tuple(logits.shape), (2, 5))

    def test_camera_checkpoint_round_trip(self):
        model = CameraTrajectoryLSTM(4, 8, 5, direction_classes=5)
        checkpoint = {
            "model_type": "camera_multitask_v1",
            "state_dict": model.state_dict(),
            "config": {"hidden_size": 8, "dropout": 0.0, "history_steps": 3, "horizon_steps": 5},
            "history_steps": 3,
            "horizon_steps": 5,
            "sample_time_s": 0.05,
            "x_mean": np.zeros((1, 1, 4), dtype=np.float32),
            "x_std": np.ones((1, 1, 4), dtype=np.float32),
            "y_mean": np.zeros((1, 10), dtype=np.float32),
            "y_std": np.ones((1, 10), dtype=np.float32),
        }
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = directory + "/camera.pt"
            torch.save(checkpoint, checkpoint_path)
            runtime = LSTMRuntime(checkpoint_path, device="cpu")
            prediction = runtime.predict(np.zeros((3, 4), dtype=np.float32))
        self.assertEqual(prediction.future_displacements.shape, (5, 2))
        self.assertIn(prediction.direction, DIRECTION_LABELS)


if __name__ == "__main__":
    unittest.main()
