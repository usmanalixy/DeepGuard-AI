# FaceForensics++ c23 pilot

Run date: 2026-12-11. This pilot checks the engineering pipeline; it is not a detector benchmark.

- 48 restricted-access clips were downloaded: original and Deepfakes, c23, both manipulation directions for each sampled source pair. The official split files were used. A fixed seed (42) selected 6 train, 3 validation and 3 test pairs; no identities beyond source IDs were independently verified.
- The preflight found no source-ID overlap or cross-split exact byte duplicates. Of 48 clips, 46 passed preprocessing: train 11 real/12 fake, validation 6 real/5 fake, test 6 real/6 fake. The preprocessor requires a detectable face on all 12 sampled frames; two unusable clips were excluded by preprocessing before training.
- Fine-tuned the pretrained EfficientNet-B0 spatial baseline for one epoch on CPU, batch 4, zero workers, seed 42. The baseline averages up to four sampled frame logits per clip. Validation was used for checkpoint selection and calibration, not as the final test.
- Held-out test: 8/12 correct, F1 0.60, ROC-AUC 0.694. Confusion matrix (rows true, columns predicted, ascending label order): [[5, 1], [3, 3]].
- This tiny, single-compression, single-manipulation sample is not representative. Neither source-ID disjointness nor byte hashing proves identity separation or excludes near-duplicates. Do not report these values as project accuracy. Next: larger fixed split, separate calibration data, and independent cross-dataset evaluation before drawing performance conclusions.

No raw media, cropped faces, personalized download links, or checkpoint files are included in Git.
