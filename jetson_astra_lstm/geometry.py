"""Camera geometry and robust depth sampling helpers."""

from __future__ import print_function

import json
import math

import numpy as np


class CameraIntrinsics(object):
    """Pinhole intrinsics for the colour image used by the detector."""

    def __init__(self, width, height, fx, fy, cx, cy,
                 dist_coeffs=None, approximate=False):
        self.width = int(width)
        self.height = int(height)
        self.fx = float(fx)
        self.fy = float(fy)
        self.cx = float(cx)
        self.cy = float(cy)
        self.dist_coeffs = np.asarray(
            dist_coeffs if dist_coeffs is not None else [],
            dtype=np.float32,
        ).reshape(-1)
        self.approximate = bool(approximate)
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Camera dimensions must be positive.")
        if self.fx <= 0.0 or self.fy <= 0.0:
            raise ValueError("Camera focal lengths must be positive.")

    @classmethod
    def from_json(cls, path, fallback_width=640, fallback_height=480):
        with open(path, "r") as handle:
            data = json.load(handle)
        return cls(
            data.get("width", fallback_width),
            data.get("height", fallback_height),
            data["fx"],
            data["fy"],
            data.get("cx", 0.5 * data.get("width", fallback_width)),
            data.get("cy", 0.5 * data.get("height", fallback_height)),
            data.get("dist_coeffs", []),
            data.get("approximate", False),
        )

    def scaled_to(self, width, height):
        """Scale intrinsics when the stream resolution differs."""
        width = int(width)
        height = int(height)
        sx = float(width) / float(self.width)
        sy = float(height) / float(self.height)
        return CameraIntrinsics(
            width,
            height,
            self.fx * sx,
            self.fy * sy,
            self.cx * sx,
            self.cy * sy,
            self.dist_coeffs,
            self.approximate,
        )

    def deproject(self, u, v, depth_m):
        """Convert an RGB pixel and depth to camera-frame metres.

        The returned axes are x=right, y=down, z=forward.  This convention is
        also used by the tracker and by the LSTM's [x, z, vx, vz] features.
        """
        z = float(depth_m)
        if not math.isfinite(z) or z <= 0.0:
            return None
        pixel = np.asarray([[[float(u), float(v)]]], dtype=np.float32)
        if self.dist_coeffs.size > 0:
            try:
                import cv2
                matrix = np.asarray(
                    [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy]],
                    dtype=np.float32,
                )
                normalized = cv2.undistortPoints(
                    pixel,
                    matrix,
                    self.dist_coeffs.reshape(1, -1),
                ).reshape(2)
                x = float(normalized[0]) * z
                y = float(normalized[1]) * z
            except ImportError:
                x = (float(u) - self.cx) * z / self.fx
                y = (float(v) - self.cy) * z / self.fy
        else:
            x = (float(u) - self.cx) * z / self.fx
            y = (float(v) - self.cy) * z / self.fy
        return np.asarray([x, y, z], dtype=np.float32)

    def project(self, point_xyz_m):
        """Project a camera-frame point to an image pixel."""
        point = np.asarray(point_xyz_m, dtype=np.float32).reshape(3)
        if not np.isfinite(point).all() or point[2] <= 1e-6:
            return None
        if self.dist_coeffs.size > 0:
            try:
                import cv2
                matrix = np.asarray(
                    [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy]],
                    dtype=np.float32,
                )
                projected, _ = cv2.projectPoints(
                    point.reshape(1, 1, 3),
                    np.zeros(3, dtype=np.float32),
                    np.zeros(3, dtype=np.float32),
                    matrix,
                    self.dist_coeffs.reshape(1, -1),
                )
                u, v = projected.reshape(2)
            except ImportError:
                u = self.fx * float(point[0]) / float(point[2]) + self.cx
                v = self.fy * float(point[1]) / float(point[2]) + self.cy
        else:
            u = self.fx * float(point[0]) / float(point[2]) + self.cx
            v = self.fy * float(point[1]) / float(point[2]) + self.cy
        return float(u), float(v)


def sample_depth_m(depth_image, u, v, radius=5, depth_scale_m=0.001,
                   max_depth_m=12.0):
    """Return the median valid depth around a pixel, or ``None``.

    A median over a small patch is more stable than reading one structured
    light pixel, especially around clothing, hair, and depth holes.
    """
    if depth_image is None:
        return None
    image = np.asarray(depth_image)
    if image.ndim != 2 or image.size == 0:
        return None
    height, width = image.shape
    u = int(round(float(u)))
    v = int(round(float(v)))
    radius = max(0, int(radius))
    x0 = max(0, u - radius)
    x1 = min(width, u + radius + 1)
    y0 = max(0, v - radius)
    y1 = min(height, v + radius + 1)
    if x0 >= x1 or y0 >= y1:
        return None
    values = image[y0:y1, x0:x1].astype(np.float32).reshape(-1)
    values = values[np.isfinite(values)]
    values = values[values > 0.0]
    if values.size == 0:
        return None
    depth_m = float(np.median(values)) * float(depth_scale_m)
    if depth_m <= 0.0 or depth_m > float(max_depth_m):
        return None
    return depth_m
