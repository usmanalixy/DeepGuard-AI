# GRU validation on an additional FaceForensics++ holdout

The shipped one-epoch GRU checkpoint was frozen. No retraining, cutoff adjustment, or model selection was performed using these results. Video still defaults to the GRU.

## Setup

- Same benchmark and preprocessing as the [spatial error-reduction experiment](faceforensics-error-reduction.md): FaceForensics++ c23 originals and the Deepfakes family only.
- The test set contained 72 raw clips from 18 source pairs (36 original, 36 manipulated). Four could not be scored after face preprocessing (two per class), leaving 68. Test source groups had no overlap with any split of the earlier visual training and comparison run.
- CPU inference using the shipped `video.pt` checkpoint (SHA-256 `17788cacfab0ab8a38bae63e702879af6e9e24cc3251dc7160fe6789715633a4`). Run `python -m deepguard.train evaluate --split test --cpu --batch 2 --manifest path/to/fresh/prepared/manifest.csv --checkpoint artifacts/video.pt --out artifacts/gru_holdout.json` with the same prepared split.

## Results

At the stored 0.50 cutoff, the GRU classified **52/68 (76.5%)** scored clips correctly: 30 true negatives, 22 true positives, four false positives, 12 false negatives. F1 was 0.733, ROC-AUC 0.873 and Brier score 0.155. The previously measured, optional 12-frame spatial policy was **61/68** under its forced binary decision on the same clips. This does not establish how a fully trained GRU would perform.

Under the web demo's unchanged uncertainty band, the same GRU scores give:

| Ground truth | Low score (≤0.40) | Uncertain | Flagged (≥0.60) | Not scored |
| --- | ---: | ---: | ---: | ---: |
| Original | 26 | 7 | 1 | 2 |
| Manipulated | 10 | 6 | 18 | 2 |

Only 18 of 36 manipulated inputs were flagged; ten received a low score, six were uncertain and two could not be assessed. The GRU is the guide's default, not a forensic guarantee. This is an additional holdout from the same dataset, not an external benchmark. This experiment says nothing about fully AI-generated still photos.

## Next validation

Train and compare the GRU and spatial baseline across the other FaceForensics++ manipulation families, keep selection and calibration separate, and report class-specific errors, uncertainty and coverage on untouched clips. Use independently licensed data for a separate external check.
