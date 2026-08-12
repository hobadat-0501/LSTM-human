#!/usr/bin/env python3
"""Calibrate RGB intrinsics of an Astra S using a printed chessboard."""

from __future__ import print_function

import argparse
import json
import os
import sys
import time

import numpy as np

try:
    from .astra_source import AstraSConfig, AstraSFrameSource
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from jetson_astra_lstm.astra_source import AstraSConfig, AstraSFrameSource


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Calibrate Astra S RGB intrinsics")
    parser.add_argument("--output", required=True)
    parser.add_argument("--cols", type=int, default=9, help="Inner chessboard corners across")
    parser.add_argument("--rows", type=int, default=6, help="Inner chessboard corners down")
    parser.add_argument("--square-size-m", type=float, default=0.025)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--openni-path", default=None)
    parser.add_argument("--display", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for calibration.") from exc
    if args.cols < 3 or args.rows < 3 or args.square_size_m <= 0.0:
        raise ValueError("Chessboard dimensions and square size must be positive.")

    pattern = (args.cols, args.rows)
    object_points_one = np.zeros((args.cols * args.rows, 3), np.float32)
    object_points_one[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2)
    object_points_one *= float(args.square_size_m)
    object_points = []
    image_points = []
    last_capture_s = 0.0
    source = AstraSFrameSource(
        AstraSConfig(
            width=args.width,
            height=args.height,
            fps=args.fps,
            openni_path=args.openni_path or os.environ.get("OPENNI2_REDIST"),
        )
    )
    print(
        "Show a {}x{} inner-corner chessboard. Move it around the image; "
        "capturing {} views.".format(args.cols, args.rows, args.samples)
    )
    try:
        while len(object_points) < args.samples:
            frame = source.read()
            gray = cv2.cvtColor(frame.color_bgr, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(
                gray,
                pattern,
                cv2.CALIB_CB_ADAPTIVE_THRESH
                | cv2.CALIB_CB_NORMALIZE_IMAGE
                | cv2.CALIB_CB_FAST_CHECK,
            )
            view = frame.color_bgr.copy()
            if found:
                corners = cv2.cornerSubPix(
                    gray,
                    corners,
                    (11, 11),
                    (-1, -1),
                    (
                        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                        30,
                        0.001,
                    ),
                )
                cv2.drawChessboardCorners(view, pattern, corners, found)
                now = time.monotonic()
                if now - last_capture_s >= 0.75:
                    object_points.append(object_points_one.copy())
                    image_points.append(corners)
                    last_capture_s = now
                    print("captured {}/{}".format(len(object_points), args.samples))
            if args.display:
                cv2.putText(
                    view,
                    "views {}/{} - q to quit".format(len(object_points), args.samples),
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0) if found else (0, 0, 255),
                    2,
                )
                cv2.imshow("Astra S calibration", view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    raise KeyboardInterrupt
    except KeyboardInterrupt:
        print("Calibration interrupted.")
    finally:
        source.close()
        if args.display:
            cv2.destroyAllWindows()

    if len(object_points) < 3:
        raise RuntimeError("Need at least three valid chessboard views.")
    rms, matrix, distortion, _, _ = cv2.calibrateCamera(
        object_points,
        image_points,
        (args.width, args.height),
        None,
        None,
    )
    output = {
        "width": args.width,
        "height": args.height,
        "fx": float(matrix[0, 0]),
        "fy": float(matrix[1, 1]),
        "cx": float(matrix[0, 2]),
        "cy": float(matrix[1, 2]),
        "dist_coeffs": [float(value) for value in distortion.reshape(-1)],
        "rms_reprojection_error_px": float(rms),
        "approximate": False,
        "board": {
            "inner_corners_cols": args.cols,
            "inner_corners_rows": args.rows,
            "square_size_m": args.square_size_m,
            "views": len(object_points),
        },
    }
    parent = os.path.dirname(os.path.abspath(args.output))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent)
    with open(args.output, "w") as handle:
        json.dump(output, handle, indent=2)
    print(json.dumps(output, indent=2))
    print("Saved calibration: {}".format(os.path.abspath(args.output)))


if __name__ == "__main__":
    main()
