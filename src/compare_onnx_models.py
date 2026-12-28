"""Compare two ONNX detection models without coupling the default to INT8."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from src.benchmark_onnx import DEFAULT_VAL_DIR, compute_ap50, compute_iou, load_ground_truth
from src.gating import decide_part
from src.inference.onnx_postprocess import class_aware_nms, decode_predictions, letterbox


def evaluate_model(
    model_path: Path,
    image_paths: list[Path],
    labels_dir: Path,
    class_names: list[str],
    input_size: int,
    min_confidence: float = 0.001,
    triage_min_conf: float = 0.05,
    auto_pass_conf: float = 0.55,
) -> dict[str, object]:
    """Evaluate latency, AP50, and image-level fail-safe decisions."""
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    session.run(None, {input_name: np.zeros((1, 3, input_size, input_size), np.float32)})
    latencies: list[float] = []
    predictions: dict[int, list[tuple[float, int, list[float]]]] = {
        i: [] for i in range(len(class_names))
    }
    ground_truth: dict[int, dict[int, list[list[float]]]] = {i: {} for i in range(len(class_names))}
    gate_counts = {"AUTO_CLEAR": 0, "HITL_REVIEW": 0}
    for image_index, image_path in enumerate(image_paths):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        height, width = image.shape[:2]
        for cls_id, box in load_ground_truth(labels_dir / f"{image_path.stem}.txt", width, height):
            ground_truth[cls_id].setdefault(image_index, []).append(box)
        tensor, scale, pad_x, pad_y = letterbox(image, input_size)
        started = time.perf_counter()
        raw, _ = session.run(["detections", "feature_map"], {input_name: tensor})
        detections = class_aware_nms(
            decode_predictions(raw, scale, pad_x, pad_y, (height, width), min_confidence),
            min_confidence,
        )
        latencies.append((time.perf_counter() - started) * 1000)
        gate = decide_part(detections, class_names=class_names)
        gate_counts[gate.decision] += 1
        for x1, y1, x2, y2, score, cls_id in detections:
            if score >= triage_min_conf:
                predictions[int(cls_id)].append(
                    (float(score), image_index, [float(x1), float(y1), float(x2), float(y2)])
                )

    ap50: dict[str, float] = {}
    for cls_id, name in enumerate(class_names):
        ranked = sorted(predictions[cls_id], reverse=True)
        total = sum(len(boxes) for boxes in ground_truth[cls_id].values())
        matched: dict[int, set[int]] = {}
        tp = np.zeros(len(ranked))
        fp = np.zeros(len(ranked))
        for index, (_, image_index, box) in enumerate(ranked):
            best_iou, best_index = 0.0, -1
            for gt_index, gt_box in enumerate(ground_truth[cls_id].get(image_index, [])):
                candidate = compute_iou(box, gt_box)
                if candidate > best_iou:
                    best_iou, best_index = candidate, gt_index
            if best_iou >= 0.5 and best_index not in matched.setdefault(image_index, set()):
                tp[index] = 1
                matched[image_index].add(best_index)
            else:
                fp[index] = 1
        if total:
            recalls = np.cumsum(tp) / total
            precisions = np.cumsum(tp) / np.maximum(np.cumsum(tp) + np.cumsum(fp), 1e-9)
            ap50[name] = compute_ap50(recalls, precisions)
        else:
            ap50[name] = 0.0
    mean_ms = float(np.mean(latencies)) if latencies else 0.0
    return {
        "size_mb": model_path.stat().st_size / 1e6,
        "mean_ms": mean_ms,
        "median_ms": float(np.median(latencies)) if latencies else 0.0,
        "p95_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
        "map50": float(np.mean(list(ap50.values()))),
        "ap50_per_class": ap50,
        "gating": gate_counts,
    }


def main(max_images: int = 100, model_a: Path | None = None, model_b: Path | None = None) -> None:
    export_dir = Path("outputs/onnx_export")
    meta = json.loads((export_dir / "model_meta.json").read_text(encoding="utf-8"))
    path_a = model_a or export_dir / "yolov11x_weld_cam.onnx"
    path_b = model_b or export_dir / "yolov11x_weld_cam_fp16.onnx"
    val_dir = DEFAULT_VAL_DIR if DEFAULT_VAL_DIR.is_dir() else Path("data")
    image_paths = sorted(
        p for p in val_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )[:max_images]
    results = [
        evaluate_model(
            path,
            image_paths,
            val_dir.parent / "labels",
            meta["normalized_class_names"],
            meta["input_size"],
        )
        for path in (path_a, path_b)
    ]
    print(
        json.dumps({"model_a": str(path_a), "model_b": str(path_b), "results": results}, indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-a", type=Path)
    parser.add_argument("--model-b", type=Path)
    parser.add_argument("--max-images", type=int, default=100)
    args = parser.parse_args()
    main(args.max_images, args.model_a, args.model_b)
