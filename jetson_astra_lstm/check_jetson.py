#!/usr/bin/env python3
"""Pre-flight check for the Astra S + LSTM Jetson deployment."""

from __future__ import print_function

import argparse
import os
import platform
import sys


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Check Jetson Astra S runtime")
    parser.add_argument("--camera", action="store_true", help="Open Astra S and read one RGB-D frame")
    parser.add_argument("--openni-path", default=None)
    parser.add_argument("--model", default="jetson_astra_lstm/models/best_probabilistic_lstm.pt")
    parser.add_argument("--prototxt", default="jetson_astra_lstm/weights/MobileNetSSD_deploy.prototxt")
    parser.add_argument("--caffemodel", default="jetson_astra_lstm/weights/MobileNetSSD_deploy.caffemodel")
    return parser.parse_args(argv)


def check_file(path, label):
    if not os.path.isfile(path):
        raise RuntimeError("{} missing: {}".format(label, path))
    size = os.path.getsize(path)
    if size <= 0:
        raise RuntimeError("{} is empty: {}".format(label, path))
    print("OK {:<16} {} ({} bytes)".format(label, path, size))


def _torch_install_hint():
    return (
        "Run bash jetson_astra_lstm/install_jetson_torch.sh, or set "
        "TORCH_INSTALL to the NVIDIA wheel matching JetPack and Python."
    )


def main(argv=None):
    args = parse_args(argv)
    failures = []
    print("Python: {}".format(sys.version.split()[0]))
    print("Machine: {} / {}".format(platform.machine(), platform.platform()))

    for path, label in (
        (args.model, "LSTM model"),
        (args.prototxt, "detector prototxt"),
        (args.caffemodel, "detector weights"),
    ):
        try:
            check_file(path, label)
        except RuntimeError as exc:
            failures.append(str(exc))
            print("FAIL {}".format(exc))

    try:
        import numpy
        print("OK numpy           {}".format(numpy.__version__))
    except ImportError as exc:
        failures.append("numpy missing: {}".format(exc))
        print("FAIL numpy missing")

    try:
        import cv2
        print("OK OpenCV          {}".format(cv2.__version__))
        if not hasattr(cv2, "dnn"):
            failures.append("OpenCV was built without dnn module")
    except ImportError as exc:
        failures.append("OpenCV missing: {}".format(exc))
        print("FAIL OpenCV missing")

    try:
        import torch
        print("OK PyTorch         {}".format(torch.__version__))
        print("   CUDA available: {}".format(torch.cuda.is_available()))
    except Exception as exc:
        failures.append("PyTorch unavailable: {} ({})".format(exc, _torch_install_hint()))
        print("FAIL PyTorch       {}".format(exc))

    try:
        from .lstm_runtime import LSTMRuntime
        runtime = LSTMRuntime(args.model, device="cpu")
        print("OK LSTM            history={} horizon={}".format(runtime.history_steps, runtime.horizon_steps))
    except Exception as exc:
        failures.append("LSTM load failed: {}".format(exc))
        print("FAIL LSTM load: {}".format(exc))

    try:
        from .detector import MobileNetSSDDetector
        detector = MobileNetSSDDetector(args.prototxt, args.caffemodel, backend="cpu")
        print("OK detector        OpenCV DNN CPU")
        del detector
    except Exception as exc:
        failures.append("detector load failed: {}".format(exc))
        print("FAIL detector load: {}".format(exc))

    if args.camera:
        try:
            from .astra_source import AstraSConfig, AstraSFrameSource
            source = AstraSFrameSource(
                AstraSConfig(
                    openni_path=args.openni_path or os.environ.get("OPENNI2_REDIST")
                )
            )
            frame = source.read()
            source.close()
            print(
                "OK Astra S         color={} depth={}".format(
                    tuple(frame.color_bgr.shape),
                    tuple(frame.depth_raw.shape),
                )
            )
        except Exception as exc:
            failures.append(
                "Astra S camera failed: {} Set OPENNI2_REDIST to the Linux "
                "ARM64 Orbbec OpenNI2/Redist directory and run "
                "bash jetson_astra_lstm/install_openni2_astra.sh --camera.".format(exc)
            )
            print("FAIL Astra S camera: {}".format(exc))
    else:
        print("SKIP Astra S       pass --camera to test USB/OpenNI2")

    if failures:
        print("\nPre-flight FAILED:")
        for failure in failures:
            print("- {}".format(failure))
        return 1
    print("\nPre-flight PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
