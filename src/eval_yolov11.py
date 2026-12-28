import sys
from pathlib import Path

# Add project root directory to sys.path to enable absolute imports from 'src'
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import hydra
import mlflow
from omegaconf import DictConfig, OmegaConf
from ultralytics import YOLO

from src.gating import GatingConfig
from src.utils.logger import setup_logger


def find_latest_checkpoint(runs_dir: Path) -> Path:
    """Locate the best weights file from the most recent training run directory.

    Args:
        runs_dir (Path): Base directory containing training output runs.

    Returns:
        Path: Path to the best.pt weights file.
    """
    if not runs_dir.exists():
        return Path("outputs/yolov11_runs/latest/weights/best.pt")

    run_dirs = sorted([d for d in runs_dir.iterdir() if d.is_dir() and d.name.startswith("run_")])
    if run_dirs:
        latest_run = run_dirs[-1]
        best_weights = latest_run / "weights" / "best.pt"
        if best_weights.exists():
            return best_weights

    return Path("outputs/yolov11_runs/latest/weights/best.pt")


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Run model evaluation pipeline using Ultralytics YOLOv11 and log metrics to MLflow."""
    log_path = Path("outputs/logs/eval_yolov11.log")
    logger = setup_logger(log_path, logger_name="eval_yolov11")

    logger.info("Initializing YOLOv11 evaluation pipeline...")
    logger.info(f"Loaded Hydra Configuration:\n{OmegaConf.to_yaml(cfg)}")

    # Resolve evaluation weights path dynamically or from configuration
    custom_weights = cfg.get("eval_weights", None)
    if custom_weights:
        weights_path = Path(custom_weights).resolve()
    else:
        weights_path = find_latest_checkpoint(Path("outputs/yolov11_runs").resolve())

    logger.info(f"Target weights file for evaluation: {weights_path}")

    if not weights_path.exists():
        logger.error(f"Weights file not found at: {weights_path}")
        raise FileNotFoundError(f"Weights file not found at specified path: {weights_path}")

    # Best Practice 1: Target the parent run folder (e.g., outputs/yolov11_runs/run_20261106_120715)
    run_dir = weights_path.parent.parent.resolve()
    eval_output_dir = run_dir / "eval"

    logger.info(f"Target evaluation directory: {eval_output_dir}")

    # Load YOLO model
    logger.info(f"Loading pretrained weights into YOLO model from {weights_path}...")
    model = YOLO(str(weights_path))

    # Configure MLflow tracking environment
    tracking_uri = cfg.mlflow.tracking_uri
    experiment_name = cfg.mlflow.experiment_name
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    logger.info(f"MLflow Tracking URI: {tracking_uri} | Experiment: {experiment_name}")

    with mlflow.start_run(run_name=f"yolov11x_eval_{run_dir.name}", nested=True):
        # Execute Ultralytics validation split evaluation directly inside run_dir/eval
        logger.info("Starting validation split evaluation...")
        metrics = model.val(
            data=cfg.dataset.data_yaml,
            imgsz=cfg.imgsz,
            batch=cfg.get("eval", {}).get("batch", cfg.get("batch_size", 16)),
            split=cfg.get("eval", {}).get("split", "val"),
            conf=cfg.get("eval", {}).get("conf", 0.001),
            iou=cfg.get("eval", {}).get("iou", 0.45),
            project=str(run_dir),
            name="eval",
            exist_ok=True,
        )

        # Extract quantitative performance metrics
        map50 = float(metrics.box.map50)
        map50_95 = float(metrics.box.map)
        precision = float(metrics.box.mp)
        recall = float(metrics.box.mr)

        logger.info(
            f"Evaluation Metrics -> mAP50: {map50:.4f} | mAP50-95: {map50_95:.4f} | "
            f"Precision: {precision:.4f} | Recall: {recall:.4f}"
        )
        names = getattr(metrics, "names", model.names)
        for class_id, class_name in enumerate(names.values() if isinstance(names, dict) else names):
            precision_i, recall_i, ap50_i, ap_i = metrics.box.class_result(class_id)
            mlflow.log_metrics(
                {
                    f"eval/{class_name}/precision": float(precision_i),
                    f"eval/{class_name}/recall": float(recall_i),
                    f"eval/{class_name}/mAP50": float(ap50_i),
                    f"eval/{class_name}/mAP50_95": float(ap_i),
                }
            )
        mlflow.log_params(
            {
                "gating_tau_good_clear": GatingConfig().tau_good_clear,
                "gating_tau_low": GatingConfig().tau_low_defect,
            }
        )

        # Log metrics to MLflow
        mlflow.log_metrics(
            {
                "eval_mAP50": map50,
                "eval_mAP50_95": map50_95,
                "eval_precision": precision,
                "eval_recall": recall,
            }
        )

        # Log evaluation artifacts (Confusion Matrix, PR-Curves) to MLflow
        if eval_output_dir.exists():
            logger.info(f"Logging evaluation plot artifacts from {eval_output_dir} to MLflow...")
            mlflow.log_artifacts(str(eval_output_dir), artifact_path="eval_artifacts")

        mlflow.log_artifact(str(log_path))

    logger.info(f"Evaluation finished successfully. Execution log saved to {log_path}")


if __name__ == "__main__":
    # noinspection PyNoValue
    main()
