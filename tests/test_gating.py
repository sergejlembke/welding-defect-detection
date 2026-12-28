import numpy as np

from src.gating import GatingConfig, decide_part


def rows(*items: tuple[float, int]) -> np.ndarray:
    return np.array([[0, 0, 1, 1, score, cls] for score, cls in items], dtype=np.float32)


def test_good_only_prediction_auto_clears() -> None:
    decision = decide_part(rows((0.8, 1)))
    assert decision.decision == "AUTO_CLEAR"


def test_low_reject_score_routes_to_hitl() -> None:
    decision = decide_part(rows((0.9, 1), (0.05, 2)))
    assert decision.decision == "HITL_REVIEW"
    assert any("defect" in reason for reason in decision.reasons)


def test_empty_prediction_is_fail_safe() -> None:
    decision = decide_part(np.empty((0, 6), dtype=np.float32))
    assert decision.decision == "HITL_REVIEW"
    assert decision.reasons == ("empty_predictions",)


def test_thresholds_are_configurable() -> None:
    decision = decide_part(rows((0.6, 1)), GatingConfig(tau_good_clear=0.7))
    assert decision.decision == "HITL_REVIEW"
