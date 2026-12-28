from __future__ import annotations

from typing import Final

import cv2
import numpy as np

DetectionArray: Final = np.ndarray


def letterbox(image_bgr: np.ndarray, input_size: int) -> tuple[np.ndarray, float, int, int]:
    """Resize an image to a square tensor and return scale and padding metadata."""
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("image_bgr must have shape (height, width, 3)")
    if input_size <= 0:
        raise ValueError("input_size must be positive")
    height, width = image_bgr.shape[:2]
    scale = min(input_size / width, input_size / height)
    new_width, new_height = round(width * scale), round(height * scale)
    resized = cv2.resize(image_bgr, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (input_size - new_width) // 2, (input_size - new_height) // 2
    canvas = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + new_height, pad_x : pad_x + new_width] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    tensor = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None]
    return np.ascontiguousarray(tensor), scale, pad_x, pad_y


preprocess_letterbox = letterbox


def decode_predictions(
    output: np.ndarray,
    scale: float,
    pad_x: int,
    pad_y: int,
    image_shape: tuple[int, int] | None = None,
    confidence_threshold: float = 0.0,
) -> np.ndarray:
    """Decode YOLO ONNX output to rows of ``x1,y1,x2,y2,score,class_id``."""
    raw = np.asarray(output)
    if raw.ndim == 3:
        raw = raw[0]
    if raw.ndim != 2:
        raise ValueError("ONNX detections must be a 2-D or 3-D array")
    if raw.shape[0] >= 5 and raw.shape[1] < 5:
        raw = raw.T
    if raw.shape[1] < 5:
        raise ValueError("ONNX detections need four box coordinates and class scores")
    scores = raw[:, 4:]
    class_ids = np.argmax(scores, axis=1)
    confidence = scores[np.arange(len(scores)), class_ids]
    keep = confidence >= confidence_threshold
    rows = raw[keep]
    if not len(rows):
        return np.empty((0, 6), dtype=np.float32)
    confidence = confidence[keep]
    class_ids = class_ids[keep]
    cx, cy, width, height = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
    x1 = (cx - width / 2 - pad_x) / scale
    y1 = (cy - height / 2 - pad_y) / scale
    x2 = (cx + width / 2 - pad_x) / scale
    y2 = (cy + height / 2 - pad_y) / scale
    if image_shape is not None:
        image_h, image_w = image_shape
        x1, x2 = np.clip(x1, 0, image_w), np.clip(x2, 0, image_w)
        y1, y2 = np.clip(y1, 0, image_h), np.clip(y2, 0, image_h)
    return np.column_stack((x1, y1, x2, y2, confidence, class_ids)).astype(np.float32)


def class_aware_nms(
    detections: np.ndarray, confidence_threshold: float = 0.0, iou_threshold: float = 0.45
) -> np.ndarray:
    """Apply class-aware NMS using OpenCV's batched implementation."""
    detections = np.asarray(detections, dtype=np.float32).reshape(-1, 6)
    if not len(detections):
        return detections
    keep = detections[:, 4] >= confidence_threshold
    detections = detections[keep]
    if not len(detections):
        return detections
    boxes = detections[:, :4].tolist()
    scores = detections[:, 4].tolist()
    class_ids = detections[:, 5].astype(np.int32).tolist()
    if hasattr(cv2.dnn, "NMSBoxesBatched"):
        indices = cv2.dnn.NMSBoxesBatched(
            boxes, scores, class_ids, confidence_threshold, iou_threshold
        )
    else:
        indices = []
        for cls_id in sorted(set(class_ids)):
            cls_indices = [i for i, value in enumerate(class_ids) if value == cls_id]
            selected = cv2.dnn.NMSBoxes(
                [boxes[i] for i in cls_indices],
                [scores[i] for i in cls_indices],
                confidence_threshold,
                iou_threshold,
            )
            indices.extend(cls_indices[int(i)] for i in np.asarray(selected).reshape(-1))
    return (
        detections[np.asarray(indices, dtype=np.intp).reshape(-1)]
        if len(indices)
        else detections[:0]
    )


def per_class_max_scores(
    detections: np.ndarray, class_names: dict[int, str] | list[str] | None = None
) -> dict[str | int, float]:
    """Return the maximum retained score for every class represented in detections."""
    result: dict[str | int, float] = {}
    for row in np.asarray(detections).reshape(-1, 6):
        class_id = int(row[5])
        key: str | int = (
            class_names[class_id]
            if isinstance(class_names, list)
            else class_names.get(class_id, str(class_id))
            if isinstance(class_names, dict)
            else class_id
        )
        result[key] = round(max(result.get(key, 0.0), float(row[4])), 6)
    return result
