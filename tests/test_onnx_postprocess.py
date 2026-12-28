import numpy as np

from src.inference.onnx_postprocess import (
    class_aware_nms,
    decode_predictions,
    letterbox,
    per_class_max_scores,
)


def test_letterbox_returns_normalized_chw_tensor() -> None:
    tensor, scale, pad_x, pad_y = letterbox(np.zeros((20, 40, 3), np.uint8), 32)
    assert tensor.shape == (1, 3, 32, 32)
    assert tensor.dtype == np.float32
    assert scale == 0.8
    assert (pad_x, pad_y) == (0, 8)


def test_decode_and_class_aware_nms_preserve_overlapping_classes() -> None:
    raw = np.array(
        [[[16, 16, 12, 12, 0.9, 0.0, 0.0], [16, 16, 12, 12, 0.0, 0.8, 0.0]]], dtype=np.float32
    )
    decoded = decode_predictions(raw, 1.0, 0, 0, (32, 32), 0.1)
    kept = class_aware_nms(decoded, 0.1, 0.5)
    assert len(kept) == 2
    assert per_class_max_scores(kept, ["bad_weld", "good_weld", "defect"]) == {
        "bad_weld": 0.9,
        "good_weld": 0.8,
    }
