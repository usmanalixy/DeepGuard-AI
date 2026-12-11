# FaceForensics++ c23 fixed-split comparison

Run date: 2026-12-11. CPU research experiment, not a production performance claim.

## Split and coverage

- Original and Deepfakes c23 videos only, both directions for each manipulation pair. The selection excluded all 12 pilot pairs. From the remaining official pairs, Python `Random(20261211).sample` independently sampled 18 train, 6 validation and 6 test pairs in the official file order. The SHA-256 of the serialized selection is `eba0d4501d937cbd60f87227de8f92e23a7ef99666f03d9c92c609f9c6a0483a`.
- 120 clips downloaded; the official source-ID and exact cross-split duplicate checks passed. Haar face decoding rejected nine clips because at least one sampled frame did not yield a sufficiently clear frontal face. Retained counts (real/fake): train 35/31, validation 11/11, test 12/11. Parallel preprocessing used the same video and face-crop functions; four saved pilot crops matched array-for-array.
- All models below were verified to use the same 23 test clip IDs and labels. Test clips were not used to select checkpoints or calibration temperatures.

## Comparison

Both image models used pretrained EfficientNet-B0 weights, three CPU epochs, batch 8, and seed 42. Prediction averages four frame logits. The temporal model used the guide's frozen FFT image encoder, batch 2, one CPU epoch, and the 12-frame CNN+GRU path. Validation ROC-AUC selected the checkpoints; validation also fit the temperature. The decision cutoff was fixed at 0.5.

| Model | Correct | Accuracy | F1 | ROC-AUC | False negatives |
| --- | ---: | ---: | ---: | ---: | ---: |
| EfficientNet-B0 spatial | 20/23 | 86.96% | 0.870 | 0.970 | 1 |
| EfficientNet-B0 + FFT | 17/23 | 73.91% | 0.625 | 0.894 | 6 |
| Video GRU with frozen image+FFT encoder | 16/23 | 69.57% | 0.533 | 0.955 | 7 |

The spatial model is the reference on this split. The GRU ranked clips well by ROC-AUC but at the fixed cutoff missed seven of 11 manipulated clips. It ran fewer epochs, so this is not a controlled ranking of architecture families. Any threshold adjustment needs separate validation or calibration clips, not the held-out test clips.

A private FastAPI smoke test loaded the two trained image/GRU checkpoints and processed one video, returning both scores and 12 frame timestamps. No public service was deployed.

## Limits and next step

This single compression, single manipulation family, and six test source pairs cannot establish cross-dataset generalization. Exact-byte hashing does not rule out near-duplicates or unverified identity overlap. Rates apply only to clips retained by preprocessing. Keep the spatial baseline fixed and evaluate against an independent authorized dataset before claiming generalization.

No raw media, cropped faces, personalized download links or weights are included in Git.
