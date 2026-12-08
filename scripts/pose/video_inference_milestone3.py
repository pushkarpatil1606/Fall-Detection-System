"""
Milestone 3 video inference: YOLO person detection + BAM-HRNet keypoints
+ geometric fall rules.

Put this file at:
    scripts/pose/video_inference_milestone3.py

Run from the project root:
    python scripts/pose/video_inference_milestone3.py --video "C:/path/to/video.mp4"

This uses the existing trained weights; it does not train or modify them.
The included lightweight IoU tracker is a baseline association method, not
a substitute for a production multi-object tracker.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detection.detection import PersonDetector
from src.pose.bam_hrnet import BAMHRNet
from src.fall_detection.geometric_rules import FallStatus, GeometricFallDetector

INPUT_SIZE = 256
HEATMAP_SIZE = 64
NUM_KEYPOINTS = 17
NUM_BLOCKS = 4

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

STATUS_COLORS = {
    FallStatus.UNKNOWN: (160, 160, 160),
    FallStatus.NORMAL: (0, 190, 0),
    FallStatus.HORIZONTAL_POSTURE: (0, 180, 255),
    FallStatus.POSSIBLE_FALL: (0, 220, 255),
    FallStatus.FALL_DETECTED: (0, 0, 255),
}


def load_pose_model(model_path: Path, device: torch.device):
    model = BAMHRNet(
        num_keypoints=NUM_KEYPOINTS,
        num_blocks=NUM_BLOCKS,
    ).to(device)

    checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    if not isinstance(state_dict, dict):
        raise TypeError(
            "Expected a state-dict checkpoint or a checkpoint containing "
            "'model_state_dict'/'state_dict'."
        )

    # Handle checkpoints saved by DataParallel, if applicable.
    if state_dict and all(str(key).startswith("module.") for key in state_dict):
        state_dict = {key[7:]: value for key, value in state_dict.items()}

    model.load_state_dict(state_dict)
    model.eval()
    return model


def preprocess_person_crop(crop_bgr: np.ndarray) -> torch.Tensor:
    """Match COCOKeypointDataset: BGR->RGB, square resize, ImageNet normalization."""
    resized = cv2.resize(
        crop_bgr,
        (INPUT_SIZE, INPUT_SIZE),
        interpolation=cv2.INTER_LINEAR,
    )
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - MEAN) / STD
    chw = np.transpose(rgb, (2, 0, 1)).copy()
    return torch.from_numpy(chw).float().unsqueeze(0)


def heatmaps_to_crop_keypoints(heatmaps: np.ndarray):
    """Convert (17, 64, 64) heatmaps to (17, 2) coordinates in 256x256 crop."""
    if heatmaps.ndim != 3 or heatmaps.shape[0] != NUM_KEYPOINTS:
        raise ValueError(
            f"Expected heatmaps shaped (17, H, W), got {heatmaps.shape}"
        )

    hm_h, hm_w = heatmaps.shape[1:]
    points = []
    for joint in range(NUM_KEYPOINTS):
        heatmap = heatmaps[joint]
        y, x = np.unravel_index(np.argmax(heatmap), heatmap.shape)
        points.append([
            x * INPUT_SIZE / hm_w,
            y * INPUT_SIZE / hm_h,
        ])
    return np.asarray(points, dtype=np.float32)


def crop_keypoints_to_frame(points_crop, x1, y1, crop_w, crop_h):
    """Map square crop coordinates back to original-frame pixel coordinates."""
    points = points_crop.copy()
    points[:, 0] = x1 + points[:, 0] * crop_w / INPUT_SIZE
    points[:, 1] = y1 + points[:, 1] * crop_h / INPUT_SIZE
    return points


def draw_skeleton(frame, points):
    height, width = frame.shape[:2]
    points_int = []
    for x, y in points:
        points_int.append((
            int(np.clip(round(float(x)), 0, width - 1)),
            int(np.clip(round(float(y)), 0, height - 1)),
        ))

    for a, b in SKELETON:
        cv2.line(frame, points_int[a], points_int[b], (0, 220, 0), 2, cv2.LINE_AA)

    for point in points_int:
        cv2.circle(frame, point, 3, (0, 0, 255), -1, cv2.LINE_AA)


def box_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    intersection = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


class GreedyIoUTracker:
    """
    Small dependency-free track-ID helper for temporal rules.

    For serious multi-person deployments, replace this with a tested tracker.
    """

    def __init__(self, iou_threshold=0.25, max_lost_frames=12):
        self.iou_threshold = float(iou_threshold)
        self.max_lost_frames = int(max_lost_frames)
        self.next_id = 0
        self.active = {}  # track_id -> {"bbox": box, "last_seen": frame_index}

    def update(self, boxes, frame_index):
        valid_tracks = {
            track_id: item
            for track_id, item in self.active.items()
            if frame_index - item["last_seen"] <= self.max_lost_frames
        }
        self.active = valid_tracks

        pairs = []
        for det_idx, box in enumerate(boxes):
            for track_id, item in self.active.items():
                score = box_iou(box, item["bbox"])
                if score >= self.iou_threshold:
                    pairs.append((score, det_idx, track_id))
        pairs.sort(reverse=True)

        det_to_track = {}
        used_dets = set()
        used_tracks = set()

        for score, det_idx, track_id in pairs:
            if det_idx in used_dets or track_id in used_tracks:
                continue
            det_to_track[det_idx] = track_id
            used_dets.add(det_idx)
            used_tracks.add(track_id)

        for det_idx, box in enumerate(boxes):
            if det_idx not in det_to_track:
                det_to_track[det_idx] = self.next_id
                self.next_id += 1

            track_id = det_to_track[det_idx]
            self.active[track_id] = {
                "bbox": [float(v) for v in box],
                "last_seen": frame_index,
            }

        return [det_to_track[i] for i in range(len(boxes))]


def resolve_torch_device(device_arg: str):
    if device_arg.isdigit():
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"--device {device_arg} requested a CUDA GPU, but CUDA is unavailable. "
                "Use --device cpu."
            )
        return torch.device(f"cuda:{device_arg}")
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable. Use --device cpu.")
    return torch.device(device_arg)


def main():
    parser = argparse.ArgumentParser(
        description="Milestone 3: YOLO + BAM-HRNet + geometric fall rules on a video."
    )
    parser.add_argument("--video", required=True, help="Input video file.")
    parser.add_argument(
        "--output",
        default="results/milestone-3/fall_detection_output.mp4",
        help="Output video path (relative paths are from the project root).",
    )
    parser.add_argument("--detector-model", default="models/detection/best.pt")
    parser.add_argument("--pose-model", default="models/pose/best.pth")
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--device", default="cpu", help="Use cpu by default; GPU index such as 0 if available.")
    parser.add_argument("--no-preview", action="store_true", help="Do not open a preview window.")
    args = parser.parse_args()

    video_path = Path(args.video).expanduser().resolve()
    detector_path = (PROJECT_ROOT / args.detector_model).resolve()
    pose_path = (PROJECT_ROOT / args.pose_model).resolve()
    output_path = Path(args.output).expanduser()
    if not output_path.is_absolute():
        output_path = (PROJECT_ROOT / output_path).resolve()

    for label, path in (
        ("Input video", video_path),
        ("YOLO model", detector_path),
        ("BAM-HRNet model", pose_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch_device = resolve_torch_device(args.device)

    print("=" * 68)
    print("MILESTONE 3 — GEOMETRIC FALL RULES")
    print("=" * 68)
    print(f"Project       : {PROJECT_ROOT}")
    print(f"Input video   : {video_path}")
    print(f"YOLO weights  : {detector_path}")
    print(f"Pose weights  : {pose_path}")
    print(f"Device        : {torch_device}")
    print(f"Output video  : {output_path}")

    print("\nLoading YOLO person detector...")
    person_detector = PersonDetector(
        model_path=detector_path,
        confidence=args.conf,
        image_size=640,
        device=args.device,
    )

    print("Loading BAM-HRNet...")
    pose_model = load_pose_model(pose_path, torch_device)

    print("Initializing geometric fall rules...")
    fall_rules = GeometricFallDetector()
    tracker = GreedyIoUTracker()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not np.isfinite(fps) or fps <= 0:
        fps = 25.0
        print("Warning: video FPS unavailable; using 25 FPS for timestamps/output.")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (frame_width, frame_height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create output video: {output_path}")

    print(f"Video size    : {frame_width}x{frame_height} at {fps:.2f} FPS")
    if total_frames > 0:
        print(f"Total frames  : {total_frames}")
    print("\nProcessing frames. Press Q in the preview window to stop.")

    frame_index = 0
    try:
        with torch.inference_mode():
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                timestamp = frame_index / fps
                detections = person_detector.detect(frame)
                boxes = [d["bbox"] for d in detections]
                track_ids = tracker.update(boxes, frame_index)

                for detection, track_id in zip(detections, track_ids):
                    x1f, y1f, x2f, y2f = detection["bbox"]
                    x1 = max(0, min(int(round(x1f)), frame_width - 1))
                    y1 = max(0, min(int(round(y1f)), frame_height - 1))
                    x2 = max(0, min(int(round(x2f)), frame_width))
                    y2 = max(0, min(int(round(y2f)), frame_height))

                    if x2 <= x1 or y2 <= y1:
                        continue

                    crop = frame[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue

                    crop_h, crop_w = crop.shape[:2]
                    model_input = preprocess_person_crop(crop).to(torch_device)
                    heatmaps = pose_model(model_input)
                    heatmaps_np = heatmaps[0].detach().cpu().numpy()

                    points_crop = heatmaps_to_crop_keypoints(heatmaps_np)
                    points_frame = crop_keypoints_to_frame(
                        points_crop, x1, y1, crop_w, crop_h
                    )

                    rule_result = fall_rules.update(
                        keypoints=points_frame,
                        bbox=[x1, y1, x2, y2],
                        timestamp=timestamp,
                        track_id=track_id,
                    )

                    draw_skeleton(frame, points_frame)
                    color = STATUS_COLORS[rule_result.status]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                    angle = (
                        f"{rule_result.torso_angle_deg:.0f} deg"
                        if rule_result.torso_angle_deg is not None
                        else "n/a"
                    )
                    ratio = (
                        f"{rule_result.bbox_aspect_ratio:.2f}"
                        if rule_result.bbox_aspect_ratio is not None
                        else "n/a"
                    )
                    label = (
                        f"ID {track_id} | {rule_result.status.value} | "
                        f"angle={angle} | ratio={ratio}"
                    )
                    label_y = max(20, y1 - 8)
                    cv2.putText(
                        frame, label, (x1, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2, cv2.LINE_AA,
                    )

                cv2.putText(
                    frame, f"Frame {frame_index}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA,
                )
                writer.write(frame)

                if not args.no_preview:
                    cv2.imshow("Milestone 3 - Geometric Fall Rules", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("Stopped by user.")
                        break

                frame_index += 1
                if frame_index % 50 == 0:
                    if total_frames > 0:
                        print(f"Processed {frame_index}/{total_frames} frames")
                    else:
                        print(f"Processed {frame_index} frames")

    finally:
        cap.release()
        writer.release()
        if not args.no_preview:
            cv2.destroyAllWindows()

    print("\nFinished.")
    print(f"Processed frames: {frame_index}")
    print(f"Output video   : {output_path}")


if __name__ == "__main__":
    main()
