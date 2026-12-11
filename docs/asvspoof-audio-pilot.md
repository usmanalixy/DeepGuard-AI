# Speech spoof detection: CPU pilot

## Dataset, audit and training

- **ASVspoof 2019 LA:** 340 recordings from the official Edinburgh archive. Train 90/90, validation 30/30, test 50/50 (bona fide/spoof). The starter was sampled independently within each official class and split using seed 20261212. All audio archive members matched their ZIP checksums. After the existing duration, silence and validity checks, retained counts: train 90/89, val 30/30, test 50/50.
- Official labeled-speaker groups were disjoint across the three splits. All 340 labels also agreed with the [organizers' VCTK mapping](https://www.asvspoof.org/index2019.html). It showed 8 shared mapped identities across training and validation when adding underlying voice-conversion source speakers; the sampled test had no such mapped identity overlap with either. Validation is therefore not fully identity-disjoint at the conversion-input level.
- Standalone 16 kHz mono log-Mel CNN, first four seconds, 64 Mel bands, AdamW, batch 16, seed 42 and CPU. The best of 8 trained epochs by validation ROC-AUC was epoch 7; the probability cutoff stayed at 0.5. EER is calculated from held-out raw logits by linear interpolation of false-accept and false-reject rates.
- **ASVspoof 2021 DF external check:** Deterministic bounded sample of official evaluation files in the first 96 MiB of Zenodo's first archive part. Only VCC2018/2020 rows marked eval in the official key were eligible. Excluded exact audio matches and any matching speaker IDs from the 2019 pilot; IDs use different namespaces and this does not prove no shared real identities. The checkpoint was frozen. Retained 6/18 bona fide/spoof, from 23/23 selected.

## Held-out outcomes

| Sample | Correct | F1 | ROC-AUC | EER | Genuine flagged | Spoofs missed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2019 LA pilot | 60/100 | 0.474 | 0.580 | 46.0% | 8 | 32 |
| 2021 DF bounded subset | 12/24 | 0.538 | 0.583 | 38.9% | 1 | 11 |

These are small research samples, not full challenge scores or representative field estimates. Binary measures use the fixed 0.5 cutoff; the app also allows an uncertain verdict. Absolute score comparisons between the two datasets are limited by sampling, codecs, speech generators and differences in the source material.
All 100 scored 2019 pilot clips fell inside the private demo's uncertainty band. It can show a model score, but the 0.5 figures above do not imply the app will return 60 firm correct verdicts. The 2021 check rejected 22 of 46 inputs at FLAC decoding (17 bona fide, 5 spoof), leaving an imbalanced scored subset. Treat 12/24 as a limited spot check, not generalization evidence. The API was exercised with an authorized FLAC input; the audio model does not score a video's soundtrack.

## Reproduce the 2019 pilot

With the official LA archive unpacked locally:

```bash
python -m deepguard.asvspoof_manifest --root data/LA --pilot --out data/audio.csv
python -m deepguard.preprocess --manifest data/audio.csv --output data/audio_prepared --errors artifacts/audio_rejected.json
python -m deepguard.train fit --mode audio --manifest data/audio_prepared/manifest.csv --batch 16 --epochs 8 --patience 3 --cpu --out artifacts/audio.pt
python -m deepguard.train evaluate --manifest data/audio_prepared/manifest.csv --checkpoint artifacts/audio.pt --cpu --out artifacts/audio_test.json
python -m deepguard.audio_metrics artifacts/audio_test.predictions.json
```

Dataset sources: [University of Edinburgh, ASVspoof 2019](https://doi.org/10.7488/ds/2555), [ASVspoof 2021 protocols](https://www.asvspoof.org/index2021.html) and [Zenodo, ASVspoof 2021 DF](https://doi.org/10.5281/zenodo.4835108).
