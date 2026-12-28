import os
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from pydantic import BaseModel
from pydantic_settings import BaseSettings

try:
    import torch
except ImportError:
    torch = None
try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

from src.gating import GatingConfig, decide_part
from src.inference.onnx_postprocess import class_aware_nms, decode_predictions, letterbox


class ServiceSettings(BaseSettings):
    """Runtime configuration driven by environment variables."""

    model_path: str = ""  # If empty, automatically resolves latest run
    decision_threshold: float = 0.35
    tau_good_clear: float = 0.55
    tau_low: float = 0.05
    onnx_model_path: str = ""
    device: str = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = ServiceSettings()


def resolve_model_weights() -> Path:
    """Dynamically find the latest trained YOLOv11 checkpoint if not explicitly set."""
    if settings.model_path:
        return Path(settings.model_path)

    project_root = Path.cwd()
    yolo_runs_dir = project_root / "outputs" / "yolov11_runs"

    if yolo_runs_dir.exists():
        all_runs = sorted(
            [d for d in yolo_runs_dir.glob("run_*") if d.is_dir()],
            key=os.path.getmtime,
            reverse=True,
        )
        if all_runs:
            latest_weights = all_runs[0] / "weights" / "best.pt"
            if latest_weights.exists():
                return latest_weights

    # Fallback default location
    return project_root / "outputs" / "yolov11_runs" / "run" / "weights" / "best.pt"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Lifespan context manager handling model loading and GPU memory cleanup."""
    weights_path = resolve_model_weights()

    try:
        configured_path = (
            Path(settings.onnx_model_path) if settings.onnx_model_path else weights_path
        )
        if configured_path.suffix == ".onnx" and configured_path.exists():
            app.state.model = ort.InferenceSession(
                str(configured_path), providers=["CPUExecutionProvider"]
            )
            app.state.model_type = "onnx"
            app.state.weights_path = str(configured_path)
            print(f"[INFO] Loaded ONNX model from: {configured_path}")
        elif weights_path.exists():
            if YOLO is None:
                raise RuntimeError("PyTorch/Ultralytics is required for checkpoint inference")
            model = YOLO(str(weights_path))
            print(f"[INFO] Loaded YOLOv11 checkpoint from: {weights_path}")
        else:
            print(f"[WARNING] Checkpoint not found at {weights_path}. Loading default yolo11x.pt")
            if YOLO is None:
                raise RuntimeError("PyTorch/Ultralytics is required for checkpoint inference")
            model = YOLO("yolo11x.pt")

        app.state.model = model
        app.state.model_type = "yolo"
        app.state.weights_path = str(weights_path)
        print(f"[SUCCESS] YOLOv11 inference service ready on device: {settings.device}")
    except Exception as e:
        app.state.model = None
        print(f"[ERROR] Failed to load YOLOv11 model: {e}")

    yield

    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("[INFO] Application shutdown: Cleared GPU memory cache.")


app = FastAPI(
    title="Welding Defect Inspection API",
    description="YOLOv11 Object Detection Service for automated welding seam quality control.",
    version="2.0.0",
    lifespan=lifespan,
)


class DetectionBox(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    bbox: list[float]  # Bounding box coordinates [x1, y1, x2, y2]


class PredictionResponse(BaseModel):
    filename: str
    is_defect: bool
    detected_objects_count: int
    detections: list[DetectionBox]
    decision_threshold: float
    decision: str
    reasons: list[str]
    latency_ms: float


@app.get("/health", status_code=status.HTTP_200_OK)
def health_check() -> dict[str, str | float]:
    if getattr(app.state, "model", None) is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="YOLOv11 model is not loaded",
        )
    return {
        "status": "healthy",
        "device": settings.device,
        "active_weights": getattr(app.state, "weights_path", "unknown"),
        "decision_threshold": settings.decision_threshold,
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict_welding_seam(file: UploadFile = File(...)) -> PredictionResponse:
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not initialized.",
        )

    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid image format. Please upload JPEG or PNG.",
        )

    start_time = time.perf_counter()

    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img_bgr is None:
            raise ValueError("Failed to decode image byte stream.")

        detections: list[DetectionBox] = []
        if getattr(app.state, "model_type", "yolo") == "onnx":
            tensor, scale, pad_x, pad_y = letterbox(img_bgr, 640)
            raw, _ = model.run(["detections", "feature_map"], {model.get_inputs()[0].name: tensor})
            rows = class_aware_nms(
                decode_predictions(raw, scale, pad_x, pad_y, img_bgr.shape[:2], settings.tau_low),
                settings.tau_low,
            )
            names = ["bad_weld", "good_weld", "defect"]
            for x1, y1, x2, y2, conf, cls_id in rows:
                cls_id = int(cls_id)
                detections.append(
                    DetectionBox(
                        class_id=cls_id,
                        class_name=names[cls_id],
                        confidence=round(float(conf), 4),
                        bbox=[round(float(value), 2) for value in (x1, y1, x2, y2)],
                    )
                )
        else:
            results = model.predict(
                source=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                conf=settings.decision_threshold,
                device=settings.device,
                verbose=False,
            )
            if results:
                names = results[0].names
                for box in results[0].boxes:
                    cls_id = int(box.cls[0].item())
                    cls_name = str(names.get(cls_id, f"class_{cls_id}"))
                    detections.append(
                        DetectionBox(
                            class_id=cls_id,
                            class_name=cls_name,
                            confidence=round(float(box.conf[0].item()), 4),
                            bbox=[round(float(coord), 2) for coord in box.xyxy[0].tolist()],
                        )
                    )

        gate_rows = np.array(
            [
                [*detection.bbox, detection.confidence, detection.class_id]
                for detection in detections
            ],
            dtype=np.float32,
        ).reshape(-1, 6)
        gate = decide_part(
            gate_rows,
            GatingConfig(
                tau_good_clear=settings.tau_good_clear,
                tau_low_bad_weld=settings.tau_low,
                tau_low_defect=settings.tau_low,
            ),
            class_names=["bad_weld", "good_weld", "defect"],
        )
        is_defect = any(
            detection.class_name.lower().replace(" ", "_") in {"defect", "bad_weld"}
            for detection in detections
        )

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        return PredictionResponse(
            filename=file.filename or "unknown",
            is_defect=is_defect,
            detected_objects_count=len(detections),
            detections=detections,
            decision_threshold=settings.decision_threshold,
            decision=gate.decision,
            reasons=list(gate.reasons),
            latency_ms=round(latency_ms, 2),
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {str(e)}",
        ) from e
