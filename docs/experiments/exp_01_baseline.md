# Experiment 01 — Baseline Evaluation

**Status:** Validation, test-split, confidence-sweep, gating-grid, and ONNX comparison outputs are complete. The ONNX benchmark hardware was a local MacBook CPU; the reported model metrics come from the A100 YOLOv11x split evaluation.

## 1. Setup and data

### Model and effective training setup

- Architecture: YOLO11x, COCO-pretrained.
- Source images: 640 x 640, already resized during dataset preparation.
- Training budget: 175 epochs, AdamW effective optimizer, initial lr approximately 0.001429 despite the configured `lr0=0.01`, batch 128, AMP, seed 0, deterministic training, close-mosaic 15.
- Evaluation baseline: Ultralytics validation at conf `0.001`, IoU `0.7`, 640 px.
- Hardware for baseline training/evaluation: 4-GPU DDP on JupyterHub. Local Phase 1 smoke verification uses CPU; MPS is requested by the script and falls back to CPU when unavailable.

### Data diagnostics

| Split | Images | Bad Weld instances | Good Weld instances | Defect instances |
|---|---:|---:|---:|---:|
| Train | 1619 | 1089 | 1896 | 1598 |
| Val | 283 | 194 | 335 | 273 |
| Test | 126 | 95 | 117 | 89 |

All source images are already 640 px, so increasing `imgsz` primarily upsamples rather than adding pixels. Defect objects are small: median sqrt-area is 61 px in val (Bad Weld 161 px, Good Weld 108 px); 13.2% of val Defect instances are below 32 px. Defect is not rare in instance count.

Nested labels are semantically overlapping: 174/273 val Defect boxes (63.7%) overlap a Bad Weld box by more than 80% of the Defect area, versus 689/1598 (43.1%) in train. Video-frame source names appear across train and val, creating near-duplicate leakage risk. The test split was never evaluated during the baseline run and remains the hold-out.

## 2. Quantitative results

### Validation aggregate

| Split | P | R | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Val | 0.7084 | 0.6739 | 0.6814 | 0.4248 |
| Test | 0.633736 | 0.674129 | 0.696685 | 0.405521 |

### Per-class validation

| Class | P | R | AP50 | AP50-95 |
|---|---:|---:|---:|---:|
| Bad Weld | 0.703483 | 0.783505 | 0.742539 | 0.485282 |
| Good Weld | 0.759518 | 0.805970 | 0.834210 | 0.578131 |
| Defect | 0.661974 | 0.432234 | 0.467651 | 0.211480 |

The measured val recall values are 0.783505 for Bad Weld, 0.805970 for Good Weld, and 0.432234 for Defect.

### Test per-class

| Class | P | R | AP50 | AP50-95 |
|---|---:|---:|---:|---:|
| Bad Weld | 0.810451 | 0.768421 | 0.873759 | 0.526266 |
| Good Weld | 0.632011 | 0.777778 | 0.764815 | 0.481053 |
| Defect | 0.458746 | 0.476187 | 0.451481 | 0.209243 |

### Confidence sweep

| Split | conf | Bad Weld recall | Good Weld recall | Defect recall |
|---|---:|---:|---:|---:|
| Val | 0.05 | 0.850515 | 0.901493 | 0.604396 |
| Val | 0.10 | 0.835052 | 0.883582 | 0.578755 |
| Val | 0.25 | 0.814433 | 0.859701 | 0.505495 |
| Val | 0.40 | 0.783505 | 0.823881 | 0.446886 |
| Test | 0.05 | 0.852632 | 0.897436 | 0.629213 |
| Test | 0.10 | 0.831579 | 0.863248 | 0.617978 |
| Test | 0.25 | 0.821053 | 0.837607 | 0.550562 |
| Test | 0.40 | 0.768421 | 0.794872 | 0.449438 |

Available R-curve evidence: Defect recall is approximately 0.43 at conf 0.40, approximately 0.57 at 0.10, with a ceiling near 0.77 when conf approaches zero.

### Training dynamics

The run reached its best fitness at epoch 174/175; mAP50-95 was 0.42506 at epoch 174 versus 0.42269 at epoch 175. Patience 100 did not trigger.

- Epochs 100-150 mean mAP50-95: 0.3511.
- Last 25 epochs mean mAP50-95: 0.4119.
- Final validation box/cls/dfl losses: 0.84636 / 1.46313 / 0.96218.
- The close-mosaic final 15 epochs produced a visible improvement, with mAP50-95 rising to approximately 0.425.

The first budget segment is unstable: validation losses are NaN in epochs 1-9, 11, and 14, and mAP is zero in epochs 2-8. Training cls loss peaks at 12.0974 in epoch 2. This is consistent with a warmup/AMP instability rather than overfitting.

### Confusion analysis

- 16% of true Bad Weld boxes are predicted as Good Weld, the critical escape path.
- 20% of true Defects are missed into background.
- Of background false positives, 57% are Defect and 34% are Good Weld.
- Defect-to-Bad Weld and Bad Weld-to-Defect confusion is small (4-6%), which is tolerable for a merged reject class.

![Training dynamics](assets/exp_01/results.png)

![Precision-recall curves](assets/exp_01/BoxPR_curve.png)

![Recall curves](assets/exp_01/BoxR_curve.png)

![Normalized confusion matrix](assets/exp_01/confusion_matrix_normalized.png)

### ONNX FP32 vs. INT8

| Metric | FP32 | INT8 |
|---|---:|---:|
| Export format | ONNX opset 17 | Static QDQ, per-channel |
| Input / feature map | 640, detections `(1,7,8400)`, feature_map `(1,768,40,40)` | Same exported model bundle |
| FP32 max output difference | 1.19e-3 vs. PyTorch | Not applicable |
| Model size | 227.651 MB | 67.826 MB |
| Mean latency (283 val images) | 1274.021 ms | 945.435 ms |
| Median latency | 1236.832 ms | 928.355 ms |
| P95 latency | 1630.109 ms | 1312.631 ms |
| Throughput | 47.095 images/min | 63.463 images/min |
| mAP50 | 0.621050 | 0.350264 |
| Bad Weld AP50 | 0.635173 | 0.351346 |
| Good Weld AP50 | 0.788168 | 0.401574 |
| Defect AP50 | 0.439809 | 0.297873 |
| Legacy defect triage count | 333 | 201 |
| Legacy manual-review count | 157 | 248 |
| Legacy auto-passed count | 176 | 129 |

The baseline FP32 export verification passed; INT8 is static QDQ with the detect head kept in FP32 and 100 val-split calibration images. This calibration/re-evaluation overlap is biased. The benchmark above ran on the local MacBook i7-7Y75 CPU, so its latency is not representative of A100 or production hardware. INT8 is 70.2% smaller and 25.8% faster by mean latency here, but mAP50 falls from 0.621050 to 0.350264 (-27.08 percentage points). Per-class AP50 falls from 0.635173 to 0.351346 for Bad Weld, 0.788168 to 0.401574 for Good Weld, and 0.439809 to 0.297873 for Defect.

### Fail-Safe gating simulation

Fail-safe gate definition:

1. Auto-clear only when a Good Weld box exceeds `tau_good` and no Bad Weld or Defect box exceeds `tau_low`.
2. Empty predictions go to HITL review.
3. Everything except an evidence-backed clear is reviewed.

The `(tau_good, tau_low)` grid is `tau_good in {0.40, 0.50, 0.60, 0.70, 0.80}` and `tau_low in {0.05, 0.10, 0.20, 0.30, 0.40}`.

The complete measured grid is below. Escape rate denotes parts with Bad Weld/Defect ground truth that are auto-cleared; HITL review rate is `1 - auto-clear rate`.

| Split | tau_good | tau_low | Escape rate | Auto-clear rate | HITL review rate | Merged reject recall |
|---|---:|---:|---:|---:|---:|---:|
| Val | 0.40 | 0.05 | 1.2048% | 29.6819% | 70.3180% | 72.5910% |
| Val | 0.40 | 0.10 | 3.6145% | 33.5689% | 66.4310% | 70.6638% |
| Val | 0.40 | 0.20 | 3.6145% | 33.9223% | 66.0777% | 67.6660% |
| Val | 0.40 | 0.30 | 4.2169% | 35.6890% | 64.3110% | 64.2398% |
| Val | 0.40 | 0.40 | 5.4217% | 37.8092% | 62.1908% | 60.8137% |
| Val | 0.50 | 0.05 | 1.2048% | 27.5618% | 72.4382% | 72.5910% |
| Val | 0.50 | 0.10 | 3.6145% | 31.0954% | 68.9046% | 70.6638% |
| Val | 0.50 | 0.20 | 3.6145% | 31.4488% | 68.5512% | 67.6660% |
| Val | 0.50 | 0.30 | 4.2169% | 32.5088% | 67.4912% | 64.2398% |
| Val | 0.50 | 0.40 | 4.8193% | 34.2756% | 65.7244% | 60.8137% |
| Val | 0.60 | 0.05 | 1.2048% | 27.2085% | 72.7915% | 72.5910% |
| Val | 0.60 | 0.10 | 3.6145% | 30.7420% | 69.2580% | 70.6638% |
| Val | 0.60 | 0.20 | 3.6145% | 31.0954% | 68.9046% | 67.6660% |
| Val | 0.60 | 0.30 | 4.2169% | 32.1555% | 67.8445% | 64.2398% |
| Val | 0.60 | 0.40 | 4.8193% | 33.9223% | 66.0777% | 60.8137% |
| Val | 0.70 | 0.05 | 1.2048% | 24.0283% | 75.9717% | 72.5910% |
| Val | 0.70 | 0.10 | 3.6145% | 27.2085% | 72.7915% | 70.6638% |
| Val | 0.70 | 0.20 | 3.6145% | 27.5618% | 72.4382% | 67.6660% |
| Val | 0.70 | 0.30 | 4.2169% | 28.2686% | 71.7314% | 64.2398% |
| Val | 0.70 | 0.40 | 4.8193% | 29.6820% | 70.3180% | 60.8137% |
| Val | 0.80 | 0.05 | 1.2048% | 13.4276% | 86.5724% | 72.5910% |
| Val | 0.80 | 0.10 | 2.4096% | 15.5477% | 84.4523% | 70.6638% |
| Val | 0.80 | 0.20 | 2.4096% | 15.5477% | 84.4523% | 67.6660% |
| Val | 0.80 | 0.30 | 2.4096% | 15.5477% | 84.4523% | 64.2398% |
| Val | 0.80 | 0.40 | 2.4096% | 15.9011% | 84.0989% | 60.8137% |
| Test | 0.40 | 0.05 | 1.4286% | 33.3333% | 66.6667% | 77.1739% |
| Test | 0.40 | 0.10 | 2.8571% | 35.7143% | 64.2857% | 75.5435% |
| Test | 0.40 | 0.20 | 2.8571% | 38.0952% | 61.9048% | 72.8261% |
| Test | 0.40 | 0.30 | 4.2857% | 38.8889% | 61.1111% | 68.4783% |
| Test | 0.40 | 0.40 | 5.7143% | 39.6825% | 60.3175% | 65.2174% |
| Test | 0.50 | 0.05 | 1.4286% | 32.5397% | 67.4603% | 77.1739% |
| Test | 0.50 | 0.10 | 2.8571% | 34.9206% | 65.0794% | 75.5435% |
| Test | 0.50 | 0.20 | 2.8571% | 36.5079% | 63.4921% | 72.8261% |
| Test | 0.50 | 0.30 | 4.2857% | 37.3016% | 62.6984% | 68.4783% |
| Test | 0.50 | 0.40 | 5.7143% | 38.0952% | 61.9048% | 65.2174% |
| Test | 0.60 | 0.05 | 1.4286% | 26.1905% | 73.8095% | 77.1739% |
| Test | 0.60 | 0.10 | 1.4286% | 27.7778% | 72.2222% | 75.5435% |
| Test | 0.60 | 0.20 | 1.4286% | 28.5714% | 71.4286% | 72.8261% |
| Test | 0.60 | 0.30 | 2.8571% | 29.3651% | 70.6349% | 68.4783% |
| Test | 0.60 | 0.40 | 4.2857% | 30.1587% | 69.8413% | 65.2174% |
| Test | 0.70 | 0.05 | 1.4286% | 21.4286% | 78.5714% | 77.1739% |
| Test | 0.70 | 0.10 | 1.4286% | 23.0159% | 76.9841% | 75.5435% |
| Test | 0.70 | 0.20 | 1.4286% | 23.8095% | 76.1905% | 72.8261% |
| Test | 0.70 | 0.30 | 2.8571% | 24.6032% | 75.3968% | 68.4783% |
| Test | 0.70 | 0.40 | 4.2857% | 25.3968% | 74.6032% | 65.2174% |
| Test | 0.80 | 0.05 | 1.4286% | 10.3175% | 89.6825% | 77.1739% |
| Test | 0.80 | 0.10 | 1.4286% | 11.1111% | 88.8889% | 75.5435% |
| Test | 0.80 | 0.20 | 1.4286% | 11.1111% | 88.8889% | 72.8261% |
| Test | 0.80 | 0.30 | 1.4286% | 11.1111% | 88.8889% | 68.4783% |
| Test | 0.80 | 0.40 | 1.4286% | 11.1111% | 88.8889% | 65.2174% |

### CAM previews

![Bad Weld preview](assets/exp_01/cam_defects_886d6ca3-1b242175-download_1_jpeg_jpg.rf.386935bff2eb78c24af0001e8b15401f_#2_bad_weld_0.66.png)

![Defect preview](assets/exp_01/cam_defects_886d6ca3-1b242175-download_1_jpeg_jpg.rf.386935bff2eb78c24af0001e8b15401f_#3_defect_0.50.png)

![Manual review preview 1](assets/exp_01/cam_manual-review_Good-Welding-images_22_jpeg_jpg.rf.318c9d57367dca722350fe8d63b44591_#1_good_weld_0.49.png)

![Manual review preview 2](assets/exp_01/cam_manual-review_Not-perfect-welding-images_13_jpeg.rf.dc026de714d7a3d31fbdfb4a24acaf1c_#2_good_weld_0.43.png)

## 3. Engineering insights

1. The run is undertrained rather than overfit: close-mosaic and the last-epoch improvements suggest more schedule capacity.
2. Defect is the gating bottleneck; threshold-only tuning cannot exceed roughly 77% recall, so data/architecture/label semantics require attention.
3. A 16% Bad Weld-to-Good Weld confusion rate makes simple argmax or box-level triage unsafe.
4. Empty predictions, low secondary reject scores, and class-agnostic NMS are not aligned with the fail-safe image-level policy.
5. `copy_paste=0.3` is ineffective for box-only labels; class-power weighting is also a poor lever for Defect.
6. Val is optimistic because it selected `best.pt` and is source-leaked with video frames; test must be the final hold-out.

## 4. Prioritized hypotheses for Experiment 02

| Priority | Hypothesis | Change | Expected effect | Acceptance metric |
|---|---|---|---|---|
| P0 | Image-level dual thresholds can reduce unsafe clearance without retraining. | Per-image gating: Good Weld at `tau_good`, Bad Weld/Defect at `tau_low`; class-aware NMS; route empty/secondary evidence to HITL. Calibrate on val, freeze and report test. | Lower Bad Weld/Defect escape rate while producing an explicit review queue. | Test escape rate at/below target; HITL rate reported; reject recall improved. |
| P1 | Longer, explicit optimization improves stability and recall. | 300 epochs, patience 50, explicit AdamW lr0 ~1e-3 or SGD 0.01, cos_lr, longer warmup; investigate AMP/batch 64 vs. 128; remove copy-paste no-op. | Better convergence and fewer unstable warmup epochs. | Defect recall at `tau_low >= 0.65`; no val-loss NaNs; test mAP50-95 improves. |
| P2 | A stride-4 P2 head and small-object augmentation fit 640 px better. | Try YOLO11x-P2 and a cheap 960-px A/B; tune scale and reduce mixup. | Recover small Defect recall. | Defect AP50/recall improves without higher Bad Weld escape rate. |
| P3 | Nested Defect-in-Bad Weld labels distort independent-class learning. | Audit overlapping labels, relabel or merge to a `not_good` reject class where appropriate. | Cleaner reject evidence and fewer ambiguous gradients. | Merged reject recall improves; no regression in Good Weld precision. |
| P4 | Split and quantization hygiene is needed for credible generalization. | Group train/val/test by video source; preserve test as final hold-out; calibrate INT8 on train images only. | Removes leakage and calibration optimism. | Hold-out test escape/recall stable; FP32/INT8 gap within the predefined limit. |

Experiment 02 success criterion: Defect recall at `tau_low >= 0.65`, test escape rate at or below the agreed target, and HITL review rate reported for every selected threshold pair.
