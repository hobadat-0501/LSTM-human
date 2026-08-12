"""Small IoU/centroid tracker with RGB-D position and velocity estimates."""

from __future__ import print_function

from collections import deque

import numpy as np

from .geometry import sample_depth_m


def _bbox_iou(first, second):
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    ax1, ay1 = ax + aw, ay + ah
    bx1, by1 = bx + bw, by + bh
    x0 = max(ax, bx)
    y0 = max(ay, by)
    x1 = min(ax1, bx1)
    y1 = min(ay1, by1)
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 1e-9 else 0.0


def _bbox_center(bbox):
    x, y, width, height = bbox
    return np.asarray([x + 0.5 * width, y + 0.5 * height], dtype=np.float32)


def direction_from_velocity(velocity_xz):
    """Return a camera-relative coarse direction from [vx, vz]."""
    vector = np.asarray(velocity_xz, dtype=np.float32).reshape(2)
    lateral = float(vector[0])
    longitudinal = float(vector[1])
    magnitude = float(np.linalg.norm(vector))
    if magnitude < 0.05:
        return "stationary"
    if abs(lateral) >= 1.25 * abs(longitudinal):
        return "right" if lateral > 0.0 else "left"
    return "approaching" if longitudinal < 0.0 else "receding"


class PersonTrack(object):
    def __init__(self, track_id, detection, position_xyz_m, timestamp_s,
                 history_steps):
        self.track_id = int(track_id)
        self.bbox = detection.bbox
        self.score = float(detection.score)
        self.position_xyz_m = None
        self.velocity_xyz_mps = np.zeros(3, dtype=np.float32)
        self.position_valid = False
        self.last_timestamp_s = float(timestamp_s)
        self.hits = 0
        self.missed = 0
        self.age = 1
        self.history = deque(maxlen=int(history_steps))
        self.update_measurement(
            detection,
            position_xyz_m,
            timestamp_s,
            smooth_alpha=1.0,
            max_velocity_mps=10.0,
        )

    def update_measurement(self, detection, position_xyz_m, timestamp_s,
                           smooth_alpha, max_velocity_mps):
        timestamp_s = float(timestamp_s)
        delta_t = timestamp_s - self.last_timestamp_s
        self.bbox = detection.bbox
        self.score = float(detection.score)
        self.hits += 1
        self.missed = 0
        self.age += 1

        if position_xyz_m is not None:
            position = np.asarray(position_xyz_m, dtype=np.float32).reshape(3)
            if np.isfinite(position).all():
                if self.position_xyz_m is not None and delta_t > 1e-4:
                    raw_velocity = (position - self.position_xyz_m) / delta_t
                    if float(np.linalg.norm(raw_velocity)) <= max_velocity_mps:
                        self.velocity_xyz_mps = (
                            (1.0 - smooth_alpha) * self.velocity_xyz_mps
                            + smooth_alpha * raw_velocity
                        ).astype(np.float32)
                    else:
                        # A depth discontinuity is more likely than a person
                        # moving at an impossible speed; reset the velocity.
                        self.velocity_xyz_mps = np.zeros(3, dtype=np.float32)
                self.position_xyz_m = position
                self.position_valid = True
                self.history.append(self.feature_vector())
            else:
                self.position_valid = False
        else:
            self.position_valid = False

        self.last_timestamp_s = timestamp_s

    def mark_missed(self):
        self.missed += 1
        self.age += 1
        self.position_valid = False

    def feature_vector(self):
        if self.position_xyz_m is None:
            return np.zeros(4, dtype=np.float32)
        return np.asarray(
            [
                self.position_xyz_m[0],
                self.position_xyz_m[2],
                self.velocity_xyz_mps[0],
                self.velocity_xyz_mps[2],
            ],
            dtype=np.float32,
        )

    def is_ready(self, history_steps):
        return len(self.history) >= int(history_steps)

    def current_speed_mps(self):
        return float(np.linalg.norm(self.velocity_xyz_mps[[0, 2]]))

    def current_direction(self):
        return direction_from_velocity(self.velocity_xyz_mps[[0, 2]])


class MultiObjectTracker(object):
    """Greedy IoU/centroid tracker suitable for one Jetson Nano camera."""

    def __init__(self, history_steps=8, max_age=12, min_hits=1,
                 max_match_distance_px=180.0, smooth_alpha=0.35,
                 depth_patch_radius=5, depth_scale_m=0.001,
                 max_depth_m=12.0, anchor="center", max_velocity_mps=6.0):
        self.history_steps = int(history_steps)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self.max_match_distance_px = float(max_match_distance_px)
        self.smooth_alpha = float(smooth_alpha)
        self.depth_patch_radius = int(depth_patch_radius)
        self.depth_scale_m = float(depth_scale_m)
        self.max_depth_m = float(max_depth_m)
        self.anchor = str(anchor)
        self.max_velocity_mps = float(max_velocity_mps)
        self._tracks = []
        self._next_id = 1

    def _anchor_pixel(self, bbox):
        x, y, width, height = bbox
        if self.anchor == "bottom":
            return x + 0.5 * width, y + 0.90 * height
        return x + 0.5 * width, y + 0.50 * height

    def _measure_position(self, detection, depth_image, intrinsics,
                          color_shape):
        if depth_image is None:
            return None
        color_height, color_width = color_shape[:2]
        depth_height, depth_width = depth_image.shape[:2]
        u_color, v_color = self._anchor_pixel(detection.bbox)
        u_depth = u_color * float(depth_width) / float(color_width)
        v_depth = v_color * float(depth_height) / float(color_height)
        depth_m = sample_depth_m(
            depth_image,
            u_depth,
            v_depth,
            radius=self.depth_patch_radius,
            depth_scale_m=self.depth_scale_m,
            max_depth_m=self.max_depth_m,
        )
        if depth_m is None:
            return None
        return intrinsics.deproject(u_color, v_color, depth_m)

    def _pair_cost(self, track, detection, image_shape):
        image_height, image_width = image_shape[:2]
        center_distance = float(
            np.linalg.norm(_bbox_center(track.bbox) - _bbox_center(detection.bbox))
        )
        diagonal = max(1.0, float(np.hypot(image_width, image_height)))
        iou = _bbox_iou(track.bbox, detection.bbox)
        allowed = iou > 0.01 or center_distance <= self.max_match_distance_px
        if not allowed:
            return None
        return (1.0 - iou) + min(center_distance / diagonal, 1.0)

    def _match(self, detections, image_shape):
        candidates = []
        for track_index, track in enumerate(self._tracks):
            for detection_index, detection in enumerate(detections):
                cost = self._pair_cost(track, detection, image_shape)
                if cost is not None:
                    candidates.append((cost, track_index, detection_index))
        candidates.sort(key=lambda item: item[0])
        matched_tracks = set()
        matched_detections = set()
        matches = []
        for _, track_index, detection_index in candidates:
            if track_index in matched_tracks or detection_index in matched_detections:
                continue
            matches.append((track_index, detection_index))
            matched_tracks.add(track_index)
            matched_detections.add(detection_index)
        return matches, matched_tracks, matched_detections

    def update(self, detections, depth_image, intrinsics, timestamp_s,
               color_shape):
        detections = list(detections)
        matches, matched_tracks, matched_detections = self._match(
            detections,
            color_shape,
        )

        for track_index, detection_index in matches:
            track = self._tracks[track_index]
            detection = detections[detection_index]
            position = self._measure_position(
                detection,
                depth_image,
                intrinsics,
                color_shape,
            )
            track.update_measurement(
                detection,
                position,
                timestamp_s,
                smooth_alpha=self.smooth_alpha,
                max_velocity_mps=self.max_velocity_mps,
            )

        for index, track in enumerate(self._tracks):
            if index not in matched_tracks:
                track.mark_missed()

        for detection_index, detection in enumerate(detections):
            if detection_index in matched_detections:
                continue
            position = self._measure_position(
                detection,
                depth_image,
                intrinsics,
                color_shape,
            )
            self._tracks.append(
                PersonTrack(
                    self._next_id,
                    detection,
                    position,
                    timestamp_s,
                    self.history_steps,
                )
            )
            self._next_id += 1

        self._tracks = [
            track for track in self._tracks if track.missed <= self.max_age
        ]
        return [
            track for track in self._tracks if track.hits >= self.min_hits
        ]
