from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GatingConfig:
    tau_good_clear: float = 0.55
    tau_low_bad_weld: float = 0.05
    tau_low_defect: float = 0.05
    nms_iou: float = 0.45


@dataclass(frozen=True)
class GateDecision:
    decision: str
    reasons: tuple[str, ...]
    max_scores: dict[str, float]

    @property
    def is_auto_clear(self) -> bool:
        return self.decision == "AUTO_CLEAR"


def _class_name(value: object, class_names: dict[int, str] | list[str] | None) -> str:
    if isinstance(value, str):
        return value.strip().lower().replace(" ", "_")
    index = int(value)
    if isinstance(class_names, list) and 0 <= index < len(class_names):
        return class_names[index].strip().lower().replace(" ", "_")
    if isinstance(class_names, dict):
        return str(class_names.get(index, index)).strip().lower().replace(" ", "_")
    return str(index)


def decide_part(
    detections: np.ndarray,
    config: GatingConfig | None = None,
    class_names: dict[int, str] | list[str] | None = None,
) -> GateDecision:
    """Apply image-level fail-safe gating to rows of ``box + score + class`` data."""
    cfg = config or GatingConfig()
    if class_names is None:
        class_names = {0: "bad_weld", 1: "good_weld", 2: "defect"}
    rows = np.asarray(detections)
    if rows.size == 0:
        return GateDecision("HITL_REVIEW", ("empty_predictions",), {})
    if rows.ndim != 2 or rows.shape[1] < 6:
        raise ValueError("detections must be an array with at least six columns")
    max_scores: dict[str, float] = {}
    for row in rows:
        name = _class_name(row[5], class_names)
        max_scores[name] = max(max_scores.get(name, 0.0), float(row[4]))
    good = max_scores.get("good_weld", 0.0)
    bad = max_scores.get("bad_weld", 0.0)
    defect = max_scores.get("defect", 0.0)
    reasons: list[str] = []
    if good < cfg.tau_good_clear:
        reasons.append(f"good_weld_below_clear_threshold:{good:.4f}<{cfg.tau_good_clear:.4f}")
    if bad >= cfg.tau_low_bad_weld:
        reasons.append(f"bad_weld_at_or_above_low_threshold:{bad:.4f}>={cfg.tau_low_bad_weld:.4f}")
    if defect >= cfg.tau_low_defect:
        reasons.append(f"defect_at_or_above_low_threshold:{defect:.4f}>={cfg.tau_low_defect:.4f}")
    if reasons:
        return GateDecision("HITL_REVIEW", tuple(reasons), max_scores)
    return GateDecision("AUTO_CLEAR", ("good_weld_clear_and_no_reject_class",), max_scores)
