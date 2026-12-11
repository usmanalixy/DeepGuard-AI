# Fresh FaceForensics++ test: reducing missed deepfakes

## Setup

This experiment kept the existing plain EfficientNet-B0 weights frozen. The question was whether more of each clip would improve the verdict. We used 30 new source pairs: 12 official validation pairs and 18 official test pairs. No source IDs from the pilot or the earlier model comparison were reused. The download contained 120 original and Deepfakes c23 videos. The audit found no exact duplicates within the new sample or against the prior fixed-split corpus.

The selection uses `Random(116611).sample` per official split after excluding the corresponding earlier pairs. Selection JSON SHA-256: `e548a2f5ed0a87a609e48b56eb33799b3fb4bf2fb43e78685e79256ac4fb386f`. Face preprocessing rejected seven clips; 45 validation clips and 68 test clips remained. The held-out test retained 34 originals and 34 manipulated clips; four of the 72 test clips were not scored.

The comparison used four equally spaced frame logits from the 12 sampled crops as the reference. Validation selected 12 instead of four, fitted temperature 0.4026, and kept the zero logit boundary. The decision was saved before evaluating test data. Both rows below apply a forced binary cutoff of 0.5; the demo separately allows an uncertain verdict.

| Method | Correct | F1 | ROC-AUC | False positives | Missed deepfakes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four frames, original checkpoint temperature | 59/68 | 0.873 | 0.951 | 6/34 | 3/34 |
| Twelve frames, new validation temperature | 61/68 | 0.907 | 0.959 | 7/34 | 0/34 |

On this split, evaluating more frames caught all 34 fakes that passed preprocessing, at the cost of one additional false alarm. Overall errors decreased from nine to seven. Positive temperature scaling does not move the zero cutoff; the changed binary decisions came from frame aggregation. This is one small, same-dataset, single-manipulation benchmark with only 18 test pairs and no independent check for identity overlap. It is not a claim that the detector misses zero deepfakes in practice.

## Use the result in the private demo

With the matching original spatial checkpoint installed as `artifacts/image.pt`, copy `docs/faceforensics-visual-policy.json` to `artifacts/visual_policy.json` before starting FastAPI. The server checks the checkpoint SHA-256; do not use this sidecar for retrained weights. Without a sidecar, the baseline uses the four-frame reference and its own temperature. The policy affects only the spatial video score; the optional GRU is reported separately. Keep fusion disabled unless it has its own validation. Do not use the results above as accuracy estimates for still images or audio.
