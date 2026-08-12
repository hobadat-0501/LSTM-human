"""Astra S RGB-D acquisition through the legacy OpenNI2 API."""

from __future__ import print_function

import time

import numpy as np


class AstraSConfig(object):
    def __init__(self, width=640, height=480, fps=30, openni_path=None,
                 depth_scale_m=0.001):
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.openni_path = openni_path
        self.depth_scale_m = float(depth_scale_m)


class RGBDFrame(object):
    def __init__(self, color_bgr, depth_raw, timestamp_s, depth_scale_m):
        self.color_bgr = color_bgr
        self.depth_raw = depth_raw
        self.timestamp_s = float(timestamp_s)
        self.depth_scale_m = float(depth_scale_m)


def _load_openni2():
    """Support both common Python binding package names."""
    try:
        from primesense import openni2
        return openni2
    except ImportError:
        try:
            from openni import openni2
            return openni2
        except ImportError as exc:
            raise RuntimeError(
                "OpenNI2 Python binding not found. Run "
                "bash jetson_astra_lstm/install_openni2_astra.sh; the native "
                "Linux ARM64 Astra SDK is still required separately."
            ) from exc


class AstraSFrameSource(object):
    """Read synchronized colour and depth frames from an Astra S camera."""

    def __init__(self, config=None):
        self.config = config or AstraSConfig()
        self.openni2 = _load_openni2()
        self._closed = False
        self._initialize()

    def _initialize(self):
        try:
            if self.config.openni_path:
                self.openni2.initialize(self.config.openni_path)
            else:
                self.openni2.initialize()
        except Exception as exc:
            path = self.config.openni_path or "<default search path>"
            raise RuntimeError(
                "OpenNI2 native runtime could not be loaded from {}: {}. "
                "Set OPENNI2_REDIST to the Redist directory containing "
                "libOpenNI2.so.".format(path, exc)
            ) from exc

        try:
            self.device = self.openni2.Device.open_any()
        except Exception as exc:
            raise RuntimeError(
                "Astra S was not detected by OpenNI2: {}. Check USB power, "
                "permissions, driver files, and the OpenNI2 SDK.".format(exc)
            ) from exc
        self.depth_stream = self.device.create_depth_stream()
        self.color_stream = self.device.create_color_stream()

        self._try_set_mode(
            self.depth_stream,
            getattr(self.openni2, "PIXEL_FORMAT_DEPTH_1_MM", None),
        )
        self._try_set_mode(
            self.color_stream,
            getattr(self.openni2, "PIXEL_FORMAT_RGB888", None),
        )

        # Registration is essential: the detector box is in the RGB image,
        # while the range value is read from the depth image.
        try:
            registration = self.openni2.IMAGE_REGISTRATION_DEPTH_TO_COLOR
            if self.device.is_image_registration_mode_supported(registration):
                self.device.set_image_registration_mode(registration)
        except Exception:
            # Some firmware exposes already-aligned streams but no registration
            # query.  The tracker handles equal-sized streams in that case.
            pass

        try:
            self.device.set_depth_color_sync_enabled(True)
        except Exception:
            pass

        self.depth_stream.start()
        self.color_stream.start()

    def _try_set_mode(self, stream, pixel_format):
        if pixel_format is None:
            return
        try:
            mode = self.openni2.VideoMode(
                pixelFormat=pixel_format,
                resolutionX=self.config.width,
                resolutionY=self.config.height,
                fps=self.config.fps,
            )
            stream.set_video_mode(mode)
        except Exception:
            # Fall back to the mode selected by the camera firmware.
            pass

    @staticmethod
    def _frame_buffer(frame, dtype, channels):
        width = int(frame.width)
        height = int(frame.height)
        buffer = frame.get_buffer_as_uint8() if dtype == np.uint8 else frame.get_buffer_as_uint16()
        array = np.frombuffer(buffer, dtype=dtype)
        expected = width * height * channels
        if array.size < expected:
            raise RuntimeError(
                "OpenNI2 returned a short frame buffer: {} < {}".format(
                    array.size, expected
                )
            )
        return array[:expected].reshape((height, width, channels) if channels > 1 else (height, width))

    def read(self):
        if self._closed:
            raise RuntimeError("Astra S source is closed.")
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("OpenCV is required to decode the Astra RGB stream.") from exc

        depth_frame = self.depth_stream.read_frame()
        color_frame = self.color_stream.read_frame()
        depth = self._frame_buffer(depth_frame, np.uint16, 1).copy()

        width = int(color_frame.width)
        height = int(color_frame.height)
        color_buffer = color_frame.get_buffer_as_uint8()
        color_flat = np.frombuffer(color_buffer, dtype=np.uint8)
        rgb_size = width * height * 3
        yuy2_size = width * height * 2
        if color_flat.size >= rgb_size:
            rgb = color_flat[:rgb_size].reshape((height, width, 3))
            color_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        elif color_flat.size >= yuy2_size:
            yuy2 = color_flat[:yuy2_size].reshape((height, width, 2))
            color_bgr = cv2.cvtColor(yuy2, cv2.COLOR_YUV2BGR_YUY2)
        else:
            raise RuntimeError("Unsupported Astra color frame buffer format.")

        timestamp_us = float(getattr(depth_frame, "timestamp", 0.0))
        timestamp_s = timestamp_us / 1.0e6 if timestamp_us > 0.0 else time.monotonic()
        return RGBDFrame(color_bgr, depth, timestamp_s, self.config.depth_scale_m)

    def close(self):
        if self._closed:
            return
        self._closed = True
        for stream in (getattr(self, "depth_stream", None), getattr(self, "color_stream", None)):
            if stream is not None:
                try:
                    stream.stop()
                except Exception:
                    pass
        try:
            self.openni2.unload()
        except Exception:
            pass
