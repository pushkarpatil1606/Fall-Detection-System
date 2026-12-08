# Milestone 3 — Geometric Rules (initial implementation)

This module adds explainable, rule-based geometric fall-event cues on top of
existing person detection and BAM-HRNet keypoint output. It does **not** modify
or retrain either model.

## Expected input

- `keypoints`: 17 COCO points in the original video frame, shape `(17, 2)` or
  `(17, >=3)`, ordered as in the notebook: nose, eyes, ears, shoulders, elbows,
  wrists, hips, knees, ankles.
- `bbox`: YOLO person box `[x1, y1, x2, y2]` in original-frame pixels.
- `timestamp`: video time in seconds, normally `frame_index / fps`.
- `track_id`: stable identity for the person across frames. For one-person
  clips, `track_id=0` is sufficient. Multi-person clips need actual tracking.

## Initial rules

1. **Torso inclination**: angle between the shoulder midpoint and hip midpoint,
   measured relative to vertical (0 degrees upright, 90 degrees horizontal).
2. **Bounding-box aspect ratio**: `width / height`; a wide box is a horizontal
   posture cue.
3. **Temporal downward movement**: hip midpoint moves down by at least a
   configurable fraction of the previous bbox height within a short time window.
4. Initial `FALL_DETECTED` requires all three cues: torso angle >= 60 degrees,
   bbox ratio >= 1.0, and downward displacement >= 0.25 previous bbox heights
   within the configured time window. A single horizontal frame is only marked
   `HORIZONTAL_POSTURE`; downward movement without both posture cues is marked
   `POSSIBLE_FALL`.
5. A detected event is held briefly to avoid one-frame flicker and clears after
   consecutive upright frames. This is a baseline heuristic, not a diagnosis.

All thresholds are starting values. Evaluate and tune them using labelled
fall and non-fall videos. The BAM-HRNet heatmap maximum values in the current
notebook are raw model outputs, not calibrated keypoint probabilities; this
module therefore does not treat them as confidence scores.

## Copy into the project

Copy:

- `src/fall_detection/` into the project's `src/` folder
- `tests/test_geometric_rules.py` into the project's `tests/` folder
- `configs/fall_detection/geometric_rules.yaml` into the project's `configs/`

## Run tests from the project root in PowerShell

```powershell
python -m unittest tests.test_geometric_rules -v
```

If the project does not have `tests/__init__.py`, Python's unittest discovery can
still import the module in modern Python; if your existing `tests` package
conflicts, run `python .\tests\test_geometric_rules.py` instead.

## Minimal integration example

```python
from src.fall_detection import GeometricFallDetector

fall_rules = GeometricFallDetector()

# For each frame and each tracked person:
result = fall_rules.update(
    keypoints=keypoints_in_original_frame,  # (17, 2)
    bbox=[x1, y1, x2, y2],
    timestamp=frame_index / fps,
    track_id=person_track_id,
)

print(result.status.value, result.reason)
```

The current detector wrapper uses `.predict()` and does not assign persistent
track IDs. Use this module first with a single-person clip; before multi-person
video integration, add/enable person tracking so temporal history is not mixed
between people.
