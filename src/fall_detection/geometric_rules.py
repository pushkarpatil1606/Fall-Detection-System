"""Milestone 3: explainable, geometric fall-event rules.

Inputs are the 17 COCO keypoints in original-frame pixel coordinates and a
YOLO person bounding box [x1, y1, x2, y2]. The module does not load or modify
YOLO/BAM-HRNet models. It is designed to be called once per person per frame.

The initial thresholds are engineering starting points, not clinically or
scientifically validated values. Calibrate them with labelled videos before
reporting performance.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from math import atan2, degrees, isfinite, sqrt
from time import monotonic
from typing import Deque, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

# COCO-17 order used by the supplied BAM-HRNet notebook.
NOSE = 0
LEFT_EYE = 1
RIGHT_EYE = 2
LEFT_EAR = 3
RIGHT_EAR = 4
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_ELBOW = 7
RIGHT_ELBOW = 8
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_KNEE = 13
RIGHT_KNEE = 14
LEFT_ANKLE = 15
RIGHT_ANKLE = 16


class FallStatus(str, Enum):
    """Per-frame geometric assessment; not a medical diagnosis."""

    UNKNOWN = "UNKNOWN"
    NORMAL = "NORMAL"
    HORIZONTAL_POSTURE = "HORIZONTAL_POSTURE"
    POSSIBLE_FALL = "POSSIBLE_FALL"
    FALL_DETECTED = "FALL_DETECTED"


@dataclass(frozen=True)
class GeometricRuleConfig:
    """Configurable starting thresholds for Milestone 3."""

    torso_angle_threshold_deg: float = 60.0
    bbox_aspect_ratio_threshold: float = 1.0
    downward_displacement_threshold: float = 0.25
    motion_window_seconds: float = 0.50
    min_motion_interval_seconds: float = 0.15
    fall_hold_seconds: float = 2.0
    recovery_torso_angle_deg: float = 35.0
    recovery_aspect_ratio: float = 0.80
    recovery_consecutive_frames: int = 3
    min_torso_length_pixels: float = 10.0
    history_limit: int = 120

    def __post_init__(self) -> None:
        if not 0.0 <= self.torso_angle_threshold_deg <= 90.0:
            raise ValueError("torso_angle_threshold_deg must be between 0 and 90")
        if self.bbox_aspect_ratio_threshold <= 0:
            raise ValueError("bbox_aspect_ratio_threshold must be positive")
        if self.downward_displacement_threshold <= 0:
            raise ValueError("downward_displacement_threshold must be positive")
        if self.motion_window_seconds <= 0:
            raise ValueError("motion_window_seconds must be positive")
        if not 0 <= self.min_motion_interval_seconds < self.motion_window_seconds:
            raise ValueError(
                "min_motion_interval_seconds must be >= 0 and less than motion_window_seconds"
            )
        if self.fall_hold_seconds < 0:
            raise ValueError("fall_hold_seconds cannot be negative")
        if self.recovery_consecutive_frames < 1:
            raise ValueError("recovery_consecutive_frames must be at least 1")
        if self.history_limit < 2:
            raise ValueError("history_limit must be at least 2")


@dataclass(frozen=True)
class GeometricResult:
    status: FallStatus
    torso_angle_deg: Optional[float]
    bbox_aspect_ratio: Optional[float]
    normalized_downward_displacement: Optional[float]
    angle_cue: bool
    aspect_ratio_cue: bool
    downward_motion_cue: bool
    reason: str

    @property
    def is_fall_detected(self) -> bool:
        return self.status == FallStatus.FALL_DETECTED

    def as_dict(self) -> dict:
        """Plain-Python representation convenient for logging/JSON."""
        return {
            "status": self.status.value,
            "torso_angle_deg": self.torso_angle_deg,
            "bbox_aspect_ratio": self.bbox_aspect_ratio,
            "normalized_downward_displacement": self.normalized_downward_displacement,
            "angle_cue": self.angle_cue,
            "aspect_ratio_cue": self.aspect_ratio_cue,
            "downward_motion_cue": self.downward_motion_cue,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class GeometricFeatures:
    torso_angle_deg: float
    bbox_aspect_ratio: float
    hip_center_x: float
    hip_center_y: float
    bbox_height: float
    shoulder_center_x: float
    shoulder_center_y: float


def _mean_point(points: np.ndarray, a: int, b: int) -> np.ndarray:
    return (points[a] + points[b]) / 2.0


def calculate_geometric_features(
    keypoints: Sequence[Sequence[float]],
    bbox: Sequence[float],
    min_torso_length_pixels: float = 10.0,
) -> GeometricFeatures:
    """Calculate torso inclination and bbox aspect ratio.

    Args:
        keypoints: 17 x 2 (or 17 x 3) COCO keypoints in original image pixels.
                    Any extra score column is ignored because the supplied model
                    exposes raw heatmap maxima, not calibrated probabilities.
        bbox: YOLO bbox [x1, y1, x2, y2] in original image coordinates.
        min_torso_length_pixels: reject degenerate shoulder-to-hip geometry.

    Returns:
        Features; raises ValueError when points or bbox are unusable.

    Torso angle is relative to the image vertical: 0 degrees is upright and
    90 degrees is horizontal. Image y increases downwards.
    """
    points = np.asarray(keypoints, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] != 17 or points.shape[1] < 2:
        raise ValueError("keypoints must have shape (17, 2) or (17, >=3)")
    points = points[:, :2]
    if not np.isfinite(points[[LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP]]).all():
        raise ValueError("shoulder/hip keypoints contain NaN or infinity")

    box = np.asarray(bbox, dtype=np.float64).reshape(-1)
    if box.size != 4 or not np.isfinite(box).all():
        raise ValueError("bbox must contain four finite values: [x1, y1, x2, y2]")
    x1, y1, x2, y2 = box.tolist()
    width = x2 - x1
    height = y2 - y1
    if width <= 0 or height <= 0:
        raise ValueError("bbox must have positive width and height")

    shoulder_mid = _mean_point(points, LEFT_SHOULDER, RIGHT_SHOULDER)
    hip_mid = _mean_point(points, LEFT_HIP, RIGHT_HIP)
    dx = float(hip_mid[0] - shoulder_mid[0])
    dy = float(hip_mid[1] - shoulder_mid[1])
    torso_length = sqrt(dx * dx + dy * dy)
    if torso_length < min_torso_length_pixels:
        raise ValueError(
            f"shoulder-to-hip distance ({torso_length:.1f}px) is too small"
        )

    angle = degrees(atan2(abs(dx), abs(dy)))
    angle = min(90.0, max(0.0, angle))

    return GeometricFeatures(
        torso_angle_deg=angle,
        bbox_aspect_ratio=float(width / height),
        hip_center_x=float(hip_mid[0]),
        hip_center_y=float(hip_mid[1]),
        bbox_height=float(height),
        shoulder_center_x=float(shoulder_mid[0]),
        shoulder_center_y=float(shoulder_mid[1]),
    )


@dataclass
class _FrameRecord:
    timestamp: float
    hip_y: float
    bbox_height: float


@dataclass
class _TrackState:
    history: Deque[_FrameRecord] = field(default_factory=deque)
    fall_until: Optional[float] = None
    recovery_count: int = 0
    last_timestamp: Optional[float] = None


class GeometricFallDetector:
    """Stateful geometric fall rules, tracked independently by ``track_id``.

    Recommended per-frame usage::

        result = engine.update(
            keypoints=keypoints_xy,
            bbox=[x1, y1, x2, y2],
            timestamp=frame_index / video_fps,
            track_id=person_track_id,
        )

    A track ID must refer to the same person across frames. If the detector has
    no tracking IDs yet, use ``track_id=0`` only for single-person videos. Do
    not use detection-list indices for multiple people; those indices can swap.
    """

    def __init__(self, config: Optional[GeometricRuleConfig] = None) -> None:
        self.config = config or GeometricRuleConfig()
        self._tracks: Dict[object, _TrackState] = {}

    def reset(self, track_id: Optional[object] = None) -> None:
        """Reset one track's history, or all tracks when track_id is omitted."""
        if track_id is None:
            self._tracks.clear()
        else:
            self._tracks.pop(track_id, None)

    def _measure_downward_displacement(
        self,
        state: _TrackState,
        now: float,
        hip_y: float,
    ) -> Optional[float]:
        """Largest downward hip displacement / prior bbox height in time window."""
        eligible = [
            record
            for record in state.history
            if self.config.min_motion_interval_seconds
            <= now - record.timestamp
            <= self.config.motion_window_seconds
        ]
        if not eligible:
            return None

        ratios = [
            (hip_y - record.hip_y) / record.bbox_height
            for record in eligible
            if record.bbox_height > 0
        ]
        if not ratios:
            return None
        # Only downward motion is relevant here; upward displacement becomes 0.
        return max(0.0, max(ratios))

    def update(
        self,
        keypoints: Sequence[Sequence[float]],
        bbox: Sequence[float],
        timestamp: Optional[float] = None,
        track_id: object = 0,
    ) -> GeometricResult:
        """Evaluate one person's pose in one frame."""
        now = monotonic() if timestamp is None else float(timestamp)
        if not isfinite(now):
            raise ValueError("timestamp must be finite")

        state = self._tracks.setdefault(
            track_id,
            _TrackState(history=deque(maxlen=self.config.history_limit)),
        )

        # Video timestamps must move forward. Reset the temporal evidence if a
        # caller seeks backward or reuses a timestamp sequence for another clip.
        if state.last_timestamp is not None and now < state.last_timestamp:
            state.history.clear()
            state.fall_until = None
            state.recovery_count = 0
        state.last_timestamp = now

        try:
            features = calculate_geometric_features(
                keypoints,
                bbox,
                min_torso_length_pixels=self.config.min_torso_length_pixels,
            )
        except (ValueError, TypeError):
            return GeometricResult(
                status=FallStatus.UNKNOWN,
                torso_angle_deg=None,
                bbox_aspect_ratio=None,
                normalized_downward_displacement=None,
                angle_cue=False,
                aspect_ratio_cue=False,
                downward_motion_cue=False,
                reason="Insufficient or invalid shoulder/hip geometry; no fall decision made.",
            )

        downward = self._measure_downward_displacement(
            state, now, features.hip_center_y
        )
        angle_cue = features.torso_angle_deg >= self.config.torso_angle_threshold_deg
        ratio_cue = features.bbox_aspect_ratio >= self.config.bbox_aspect_ratio_threshold
        motion_cue = (
            downward is not None
            and downward >= self.config.downward_displacement_threshold
        )

        # A single horizontal frame is not enough to declare a fall. For the
        # initial baseline, require both a horizontal-looking torso and a
        # wide/tall person box, plus recent downward displacement.
        strong_horizontal = angle_cue and ratio_cue
        new_fall_event = strong_horizontal and motion_cue

        if new_fall_event:
            state.fall_until = now + self.config.fall_hold_seconds
            state.recovery_count = 0

        upright = (
            features.torso_angle_deg <= self.config.recovery_torso_angle_deg
            and features.bbox_aspect_ratio <= self.config.recovery_aspect_ratio
        )

        if state.fall_until is not None:
            if upright:
                state.recovery_count += 1
            else:
                state.recovery_count = 0

            if state.recovery_count >= self.config.recovery_consecutive_frames:
                state.fall_until = None
                state.recovery_count = 0
            elif now <= state.fall_until:
                state.history.append(
                    _FrameRecord(now, features.hip_center_y, features.bbox_height)
                )
                return GeometricResult(
                    status=FallStatus.FALL_DETECTED,
                    torso_angle_deg=features.torso_angle_deg,
                    bbox_aspect_ratio=features.bbox_aspect_ratio,
                    normalized_downward_displacement=downward,
                    angle_cue=angle_cue,
                    aspect_ratio_cue=ratio_cue,
                    downward_motion_cue=motion_cue,
                    reason=(
                        "Horizontal torso and wide bounding box coincided with a "
                        "sudden downward hip displacement; fall alert is being held "
                        "to avoid a one-frame flicker."
                    ),
                )
            else:
                state.fall_until = None
                state.recovery_count = 0

        if new_fall_event:
            status = FallStatus.FALL_DETECTED
            reason = "Horizontal torso + wide bounding box + rapid downward displacement."
        elif motion_cue:
            status = FallStatus.POSSIBLE_FALL
            reason = "Sudden downward hip displacement detected, but horizontal-pose cues are incomplete."
        elif angle_cue or ratio_cue:
            status = FallStatus.HORIZONTAL_POSTURE
            cues = []
            if angle_cue:
                cues.append("torso inclination is high")
            if ratio_cue:
                cues.append("person bounding box is wide")
            reason = "; ".join(cues) + "; temporal fall evidence is not present."
        else:
            status = FallStatus.NORMAL
            reason = "No configured geometric fall cues were met."

        state.history.append(
            _FrameRecord(now, features.hip_center_y, features.bbox_height)
        )

        # Prune old frames beyond the configured motion window while retaining
        # enough samples to find a valid earlier observation.
        while state.history and now - state.history[0].timestamp > self.config.motion_window_seconds:
            state.history.popleft()

        return GeometricResult(
            status=status,
            torso_angle_deg=features.torso_angle_deg,
            bbox_aspect_ratio=features.bbox_aspect_ratio,
            normalized_downward_displacement=downward,
            angle_cue=angle_cue,
            aspect_ratio_cue=ratio_cue,
            downward_motion_cue=motion_cue,
            reason=reason,
        )
