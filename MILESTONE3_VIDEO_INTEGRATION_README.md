# Milestone 3 video integration

This adds a separate video script that connects the existing person detector, trained BAM-HRNet pose checkpoint, and `src/fall_detection/geometric_rules.py`.

## Placement

Extract this ZIP at the project root. It adds:

`scripts/pose/video_inference_milestone3.py`

It does not overwrite model source files or trained checkpoints.

## Dependencies

In the project's activated `.venv`, if these are not installed yet:

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install ultralytics opencv-python
```

NumPy should already be installed. These packages may take some time to download.

## Required files

- `models/detection/best.pt`
- `models/pose/best.pth`
- `src/detection/detection.py`
- `src/detection/yolov8_model.py`
- `src/pose/bam_hrnet.py`, `hrnet.py`, and `bam.py`
- `src/fall_detection/geometric_rules.py`

## Run from project root

```powershell
python .\scripts\pose\video_inference_milestone3.py --video "C:\path\to\testvid.mp4"
```

Default output:

`results/milestone-3/fall_detection_output.mp4`

For a no-window run:

```powershell
python .\scripts\pose\video_inference_milestone3.py --video "C:\path\to\testvid.mp4" --no-preview
```

## Notes

- Uses CPU by default.
- Does not retrain or change model weights.
- Uses a small IoU tracker to maintain IDs for temporal rules. It is a baseline and may swap IDs when people cross or overlap; robust multi-person tracking should be evaluated separately.
- Geometric thresholds are initial heuristic values, not validated performance claims.
