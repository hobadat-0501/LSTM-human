#!/usr/bin/env python3
"""Run Astra S person detection, RGB-D tracking, and LSTM forecasting."""

from __future__ import print_function

import argparse
import csv
import json
import os
import sys

import numpy as np

try:
    from .astra_source import AstraSConfig, AstraSFrameSource
    from .detector import MobileNetSSDDetector
    from .geometry import CameraIntrinsics
    from .lstm_runtime import DIRECTION_LABELS, LSTMRuntime
    from .tracker import MultiObjectTracker
except ImportError:
    # Also support ``python run_astra_lstm.py`` from inside this directory.
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from jetson_astra_lstm.astra_source import AstraSConfig, AstraSFrameSource
    from jetson_astra_lstm.detector import MobileNetSSDDetector
    from jetson_astra_lstm.geometry import CameraIntrinsics
    from jetson_astra_lstm.lstm_runtime import DIRECTION_LABELS, LSTMRuntime
    from jetson_astra_lstm.tracker import MultiObjectTracker


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Astra S RGB-D person tracking + LSTM direction forecast"
    )
    parser.add_argument(
        "--model",
        default="jetson_astra_lstm/models/best_probabilistic_lstm.pt",
        help="PyTorch checkpoint; the packaged checkpoint is used by default.",
    )
    parser.add_argument(
        "--detector-prototxt",
        default="jetson_astra_lstm/weights/MobileNetSSD_deploy.prototxt",
    )
    parser.add_argument(
        "--detector-model",
        default="jetson_astra_lstm/weights/MobileNetSSD_deploy.caffemodel",
    )
    parser.add_argument("--detector-backend", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--min-confidence", type=float, default=0.45)
    parser.add_argument("--calibration", default="jetson_astra_lstm/config/astra_s_calibration.json")
    parser.add_argument("--openni-path", default=None, help="OpenNI2 redist directory, if not in the environment.")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--depth-scale-m", type=float, default=0.001)
    parser.add_argument("--max-depth-m", type=float, default=12.0)
    parser.add_argument("--anchor", choices=("center", "bottom"), default="center")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--history", type=int, default=None, help="Override checkpoint history length; normally 8.")
    parser.add_argument("--max-age", type=int, default=12)
    parser.add_argument("--csv", default="jetson_astra_lstm/logs/astra_tracks.csv")
    parser.add_argument("--display", action="store_true", help="Show annotated RGB frames.")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames; 0 means run forever.")
    return parser.parse_args(argv)


def _ensure_parent(path):
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent)


def _prediction_for_track(track, predictor):
    if not track.is_ready(predictor.history_steps):
        return None
    try:
        return predictor.predict(np.asarray(track.history, dtype=np.float32))
    except (ValueError, RuntimeError):
        return None


def _project_future(intrinsics, track, future_xz):
    if track.position_xyz_m is None:
        return []
    points = []
    for displacement in np.asarray(future_xz).reshape(-1, 2):
        point = np.asarray(
            [
                track.position_xyz_m[0] + displacement[0],
                track.position_xyz_m[1],
                track.position_xyz_m[2] + displacement[1],
            ],
            dtype=np.float32,
        )
        projected = intrinsics.project(point)
        if projected is not None:
            points.append(projected)
    return points


def _row_from_track(track, timestamp_s, prediction):
    position = track.position_xyz_m if track.position_xyz_m is not None else np.full(3, np.nan)
    velocity = track.velocity_xyz_mps
    if prediction is None:
        future = []
        direction = track.current_direction()
        confidence = 0.0
        angle = 0.0
    else:
        future = np.asarray(prediction.future_displacements).round(5).tolist()
        direction = prediction.direction
        confidence = prediction.direction_confidence
        angle = prediction.direction_angle_deg
    return {
        "timestamp_s": "{:.6f}".format(float(timestamp_s)),
        "track_id": str(track.track_id),
        "detection_confidence": "{:.4f}".format(track.score),
        "position_x_m": "{:.5f}".format(float(position[0])),
        "position_y_m": "{:.5f}".format(float(position[1])),
        "position_z_m": "{:.5f}".format(float(position[2])),
        "velocity_x_mps": "{:.5f}".format(float(velocity[0])),
        "velocity_y_mps": "{:.5f}".format(float(velocity[1])),
        "velocity_z_mps": "{:.5f}".format(float(velocity[2])),
        "speed_mps": "{:.5f}".format(track.current_speed_mps()),
        "direction": direction,
        "direction_confidence": "{:.4f}".format(float(confidence)),
        "direction_angle_deg": "{:.2f}".format(float(angle)),
        "forecast_xz_m": json.dumps(future, separators=(",", ":")),
    }


def _draw_overlay(cv2, frame, tracks, predictions, intrinsics):
    for track in tracks:
        x, y, width, height = [int(round(value)) for value in track.bbox]
        prediction = predictions.get(track.track_id)
        if prediction is None:
            direction = track.current_direction()
            forecast_points = []
            confidence = 0.0
        else:
            direction = prediction.direction
            forecast_points = _project_future(
                intrinsics,
                track,
                prediction.future_displacements,
            )
            confidence = prediction.direction_confidence

        color = (0, 220, 0) if track.position_valid else (0, 165, 255)
        cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
        if track.position_xyz_m is None:
            position_text = "z=--"
        else:
            position_text = "x={:.2f} z={:.2f}".format(
                float(track.position_xyz_m[0]),
                float(track.position_xyz_m[2]),
            )
        lines = [
            "ID {} {}".format(track.track_id, direction),
            position_text,
            "v={:.2f}m/s p={:.2f}".format(track.current_speed_mps(), confidence),
        ]
        for line_index, line in enumerate(lines):
            cv2.putText(
                frame,
                line,
                (x, max(18, y - 8 - 18 * (len(lines) - 1 - line_index))),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                1,
                cv2.LINE_AA,
            )
        if len(forecast_points) > 1:
            points = np.asarray(
                [[int(round(u)), int(round(v))] for u, v in forecast_points],
                dtype=np.int32,
            )
            cv2.polylines(frame, [points], False, (255, 80, 0), 2)
    return frame


def main(argv=None):
    args = parse_args(argv)
    if not os.path.isfile(args.model):
        raise FileNotFoundError(
            "LSTM checkpoint not found: {}. Copy a checkpoint or pass --model.".format(args.model)
        )
    if not os.path.isfile(args.calibration):
        raise FileNotFoundError(
            "Calibration file not found: {}. Run calibrate_astra.py first.".format(args.calibration)
        )
    if not os.path.isfile(args.detector_prototxt):
        raise FileNotFoundError(
            "Detector prototxt not found: {}. Run scripts/download_mobilenet_ssd.sh.".format(args.detector_prototxt)
        )
    if not os.path.isfile(args.detector_model):
        raise FileNotFoundError(
            "Detector weights not found: {}. Run scripts/download_mobilenet_ssd.sh.".format(args.detector_model)
        )

    predictor = LSTMRuntime(args.model, device=args.device, history_steps=args.history)
    history_steps = predictor.history_steps
    calibration = CameraIntrinsics.from_json(
        args.calibration,
        fallback_width=args.width,
        fallback_height=args.height,
    )
    if calibration.approximate:
        print(
            "WARNING: using approximate Astra intrinsics from {}. "
            "Run calibrate_astra.py for metric position accuracy.".format(args.calibration)
        )
    detector = MobileNetSSDDetector(
        args.detector_prototxt,
        args.detector_model,
        confidence=args.min_confidence,
        backend=args.detector_backend,
    )
    source = AstraSFrameSource(
        AstraSConfig(
            width=args.width,
            height=args.height,
            fps=args.fps,
            openni_path=args.openni_path or os.environ.get("OPENNI2_REDIST"),
            depth_scale_m=args.depth_scale_m,
        )
    )
    tracker = MultiObjectTracker(
        history_steps=history_steps,
        max_age=args.max_age,
        depth_scale_m=args.depth_scale_m,
        max_depth_m=args.max_depth_m,
        anchor=args.anchor,
    )
    _ensure_parent(args.csv)
    fieldnames = [
        "timestamp_s", "track_id", "detection_confidence",
        "position_x_m", "position_y_m", "position_z_m",
        "velocity_x_mps", "velocity_y_mps", "velocity_z_mps",
        "speed_mps", "direction", "direction_confidence",
        "direction_angle_deg", "forecast_xz_m",
    ]
    csv_handle = open(args.csv, "w", newline="")
    csv_writer = csv.DictWriter(csv_handle, fieldnames=fieldnames)
    csv_writer.writeheader()

    cv2 = None
    display = bool(args.display)
    if display:
        try:
            import cv2 as cv2_module
            cv2 = cv2_module
        except ImportError:
            display = False
            print("OpenCV GUI unavailable; continuing headless.")

    frame_count = 0
    try:
        while True:
            rgbd = source.read()
            color = rgbd.color_bgr
            intrinsics = calibration.scaled_to(color.shape[1], color.shape[0])
            detections = detector.detect(color)
            tracks = tracker.update(
                detections,
                rgbd.depth_raw,
                intrinsics,
                rgbd.timestamp_s,
                color.shape,
            )
            predictions = {}
            for track in tracks:
                prediction = _prediction_for_track(track, predictor)
                if prediction is not None:
                    predictions[track.track_id] = prediction
                csv_writer.writerow(_row_from_track(track, rgbd.timestamp_s, prediction))
            csv_handle.flush()

            if display and cv2 is not None:
                view = _draw_overlay(cv2, color, tracks, predictions, intrinsics)
                cv2.imshow("Astra S + LSTM", view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

            frame_count += 1
            if frame_count % 30 == 0:
                print(
                    "frame={} people={} detector={} model={} history={}".format(
                        frame_count,
                        len(tracks),
                        detector.backend,
                        "camera" if predictor.camera_model else "legacy",
                        history_steps,
                    )
                )
            if args.max_frames > 0 and frame_count >= args.max_frames:
                break
    finally:
        csv_handle.close()
        source.close()
        if display and cv2 is not None:
            cv2.destroyAllWindows()
    print("Saved track log: {}".format(os.path.abspath(args.csv)))


if __name__ == "__main__":
    main()
