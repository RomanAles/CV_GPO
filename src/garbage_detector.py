from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


# Classes from COCO dataset that usually correspond to trash or clutter.
DEFAULT_GARBAGE_CLASSES = {
    "bottle",
    "cup",
    "wine glass",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "backpack",
    "handbag",
    "suitcase",
    "umbrella",
    "toothbrush",
    "book",
    "cell phone",
    "remote",
    "keyboard",
    "sports ball",
    "baseball glove",
    "baseball bat",
}


@dataclass
class Detection:
    label: str
    confidence: float
    xyxy: Tuple[int, int, int, int]


class GarbageHunter:
    """Run garbage-object detection on image streams using YOLO models."""

    def __init__(
        self,
        model_path: str,
        target_classes: Iterable[str] | None = None,
        conf_threshold: float = 0.4,
        iou_threshold: float = 0.5,
        device: str = "cpu",
    ) -> None:
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        model_names = self.model.names
        target_set = set(target_classes or DEFAULT_GARBAGE_CLASSES)
        self._class_name_to_id: Dict[str, int] = {
            name: idx for idx, name in model_names.items() if name in target_set
        }
        if not self._class_name_to_id:
            raise ValueError(
                "None of the requested target classes exist in the selected model."
            )

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run YOLO inference on a BGR frame from OpenCV."""
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
        )
        detections: List[Detection] = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls_id = int(box.cls[0])
                name = self.model.names.get(cls_id)
                if name not in self._class_name_to_id:
                    continue
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].cpu().numpy().astype(int).tolist()
                detections.append(
                    Detection(
                        label=name,
                        confidence=conf,
                        xyxy=(xyxy[0], xyxy[1], xyxy[2], xyxy[3]),
                    )
                )
        return detections


def draw_detections(
    frame: np.ndarray,
    detections: Iterable[Detection],
    color: Tuple[int, int, int] = (0, 165, 255),
) -> np.ndarray:
    for det in detections:
        x1, y1, x2, y2 = det.xyxy
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{det.label} {det.confidence:.2f}"
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        y1_label = max(y1 - 10, label_size[1] + 10)
        cv2.rectangle(
            frame,
            (x1, y1_label - label_size[1] - 10),
            (x1 + label_size[0], y1_label),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            frame,
            label,
            (x1, y1_label - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    return frame


def log_detections(path: Path, detections: Iterable[Detection], frame_idx: int) -> None:
    data = [
        {
            "frame": frame_idx,
            "label": det.label,
            "confidence": round(det.confidence, 4),
            "box": det.xyxy,
        }
        for det in detections
    ]
    with path.open("a", encoding="utf-8") as f:
        for row in data:
            json.dump(row, f)
            f.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time garbage object detection using YOLO models."
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Path to the YOLO model weights (local file or Ultralytics hub tag).",
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index or path to a video/image file. Use RTSP/HTTP URLs for streams.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.4,
        help="Confidence threshold for detections.",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.5,
        help="IoU threshold for NMS.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Computation device, e.g. 'cpu', 'cuda:0'.",
    )
    parser.add_argument(
        "--classes",
        nargs="*",
        default=None,
        help="Override list of class names considered garbage.",
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Optional path to save the annotated video (.mp4).",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="Optional JSONL file to append per-frame detections.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop after processing this many frames.",
    )
    return parser.parse_args()


def open_source(source: str) -> cv2.VideoCapture:
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open source {source}")
    return cap


def main() -> None:
    args = parse_args()
    hunter = GarbageHunter(
        model_path=args.model,
        target_classes=args.classes,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        device=args.device,
    )
    cap = open_source(args.source)

    writer: Optional[cv2.VideoWriter] = None
    if args.save:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        args.save.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(args.save), fourcc, fps, (width, height))

    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text("", encoding="utf-8")

    frame_idx = 0
    last_print = time.time()
    try:
        while True:
            success, frame = cap.read()
            if not success:
                break
            detections = hunter.detect(frame)
            draw_detections(frame, detections)
            if writer:
                writer.write(frame)
            cv2.imshow("Garbage Hunter", frame)
            if args.log and detections:
                log_detections(args.log, detections, frame_idx)
            frame_idx += 1
            if args.max_frames and frame_idx >= args.max_frames:
                break
            if cv2.waitKey(1) & 0xFF == 27:
                break
            if time.time() - last_print > 1:
                sys.stdout.write(
                    f"\rFrames processed: {frame_idx} | Detections last frame: {len(detections)}"
                )
                sys.stdout.flush()
                last_print = time.time()
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if writer:
            writer.release()
        sys.stdout.write("\n")


if __name__ == "__main__":
    main()

