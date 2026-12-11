# DeepGuard AI: Deepfake detection for faces, video and speech

**B.Tech Artificial Intelligence & Data Science major project**  
Usman Ali · CT Group of Institutions, Jalandhar  
Faculty advisor: Ankita Gupta

## Abstract

DeepGuard AI is a research prototype for flagging possible manipulation in facial images, videos and short speech samples. It compares spatial image features, added frequency-domain features and temporal video features. A separate audio classifier learns from log-Mel spectrograms. A local web interface reports the model score, what was analyzed, and the component scores. Model outputs are indicators for review, not evidence that a recording is authentic or manipulated.

## 1. Introduction: problem and objectives

Video and speech may both be manipulated, but neither a single frame nor a short audio excerpt can establish authenticity. The project asks whether extra frequency or temporal information improves on a spatial baseline, and whether a separate audio model distinguishes spoofed speech on a speaker-disjoint test. The engineering objectives are reproducible data preparation, traceable evaluation, and a demo that exposes limitations rather than forcing a decision for every upload.

## 2. Literature review

FaceForensics++ provides labeled facial manipulations with source-pair groupings so models can be tested without reusing video sources. EfficientNet provides a relatively small pretrained backbone for transfer learning. The FFT branch is an experimental addition to the spatial detector; whether it helps is a measured question, not an assumption. Grad-CAM explains where the score was sensitive in an input crop. ASVspoof provides labeled bona fide and spoofed speech and an official speaker-disjoint protocol. Together, these sources motivate separate visual and audio measurements, not a single unvalidated authenticity score.

## 3. Requirements

A Python 3.11+ environment, CPU-compatible PyTorch/torchvision, OpenCV, Pillow, scikit-learn, librosa, and FastAPI are sufficient for a small local research demo. Python 3.12 CPU training and inference were exercised. Use Git for source and private storage for the approved datasets and trusted checkpoints. The interface accepts one supported media file per request, reports available models, declines unsupported or invalid data, and lets the user export a JSON result. The demo must stay private and avoid recording raw uploads in logs.

## 4. System design

```text
Image → frontal face crop → EfficientNet-B0 [optional FFT features] → visual score
Video → 12 sampled face crops → mean frame logits OR CNN features → GRU → visual score
Audio → mono 16 kHz, first 4 seconds → 64-band log-Mel → CNN → audio score
FastAPI → validated upload → model → score, uncertainty, scope, JSON
```

Images are normalized to match the pretrained backbone. The spatial model uses the 1,280-dimensional EfficientNet-B0 embedding. The FFT variant concatenates 32 features learned from the log magnitude of the grayscale Fourier transform. The GRU reads 12 ordered embeddings from a frozen FFT encoder and summarizes them with 128 hidden units. The audio CNN uses three convolutional stages followed by global pooling. Embedded video audio is not analyzed. The visual and audio scores are not combined.

Grad-CAM highlights locations in a crop that affected the visual score. It is not a tamper mask and does not prove why a video was made. If preprocessing cannot obtain a suitable crop on every sampled video frame, the system declines to score the clip.

## 5. Datasets and preprocessing

- **Visual:** Use the official FaceForensics++ source-pair splits, not random frame splits. Keep originals and their two manipulation directions in the same split. Audit duplicate hashes and keep held-out data out of training. The reported research runs use c23 originals and the Deepfakes manipulation family only.
- **Audio:** Use the official ASVspoof 2019 Logical Access protocol files to assign labels and split speakers. An audio clip is an observation; a speaker is the split group. Results on a sampled pilot cannot be compared directly with published full-corpus challenge scores.
## 6. Model methodology

- **Training:** With a fixed seed, train with class-weighted binary cross-entropy and AdamW. Select checkpoints using validation ROC-AUC. Estimate temperature from validation logits. Where a new decision cutoff or frame count is tested, freeze it on distinct validation material before scoring the fresh test set.
- **Reporting:** Report accuracy, precision, recall, F1, ROC-AUC and Brier score with a confusion matrix. Also report preprocessing rejection counts. ROC-AUC measures ranking across cutoffs; false negatives and false positives measure decisions at one cutoff. Count rejected clips separately instead of silently dropping them from an accuracy claim.

## 7. Implementation

| Module | Responsibility |
| --- | --- |
| `ff_preflight.py`, `ff_manifest.py` | Confirm official visual splits, audit data and build manifests |
| `asvspoof_manifest.py` | Parse speech protocols and verify speaker separation |
| `preprocess.py`, `data.py` | Validate input, extract visual/audio features and batch data |
| `models.py`, `train.py` | Train and evaluate each model |
| `visual_policy.py`, `audio_metrics.py` | Select visual settings from validation and report EER for audio |
| `inference.py`, `api.py`, `web/index.html` | Local inference, scope and uncertainty, Grad-CAM, upload and JSON result |

## 8. Results

### Verified visual experiment

The initial 48-clip pilot showed that the pipeline could train, validate and evaluate on real files: 46 passed preprocessing and the baseline correctly classified 8 of 12 scored test clips. A fresh 120-clip comparison had 111 usable clips and 23 scored test clips, from six test source pairs.

| Model | Correct | F1 | ROC-AUC | False positives | False negatives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain EfficientNet-B0 | 20/23 | 0.870 | 0.970 | 2 | 1 |
| EfficientNet-B0 + FFT | 17/23 | 0.625 | 0.894 | 0 | 6 |
| Frozen CNN + GRU | 16/23 | 0.533 | 0.955 | 0 | 7 |

The plain spatial model was the best at the pre-set decision cutoff on this subset. The GRU's ranking was stronger than its thresholded recall. It trained for one epoch, compared with three for the image models, so the result does not establish that temporal models are generally inferior. [Reproducibility and details](faceforensics-model-comparison.md).

### Reducing detection errors on fresh clips

We kept the stronger spatial weights fixed and compared four frames with twelve. The policy was chosen on validation clips, then evaluated on 68 other clips. It improved from 59/68 to 61/68 correct. Missed manipulated clips fell from 3 to 0, while false alarms rose from 6 to 7. Four additional test clips could not be scored after face preprocessing. The demo keeps this optional 12-frame spatial score for comparison. As specified in the guide, the GRU supplies the primary video score when installed. These results do not establish performance on unseen datasets or real-world media. [Method and operational trade-off](faceforensics-error-reduction.md).

### Robustness and real demo behavior

With the frozen policy, synthetic JPEG quality 45 reduced correct decisions from 61/68 to 55/68. Reducing crops to 112×112 and resizing back yielded 39/68 correct and 29 false alarms. This measures sensitivity of the crop classifier rather than full-video robustness. With the demo's uncertainty band, of 72 raw test clips, 60 judgments were correct, five were wrong, three were uncertain and four could not be processed. Do not compare this directly with the forced binary result of 61/68.

### Standalone speech results

The audio CNN correctly classified 60 of 100 scored clips on the ASVspoof 2019 LA pilot (EER 46.0%). Without retraining, it got 12 of 24 right on a bounded ASVspoof 2021 DF sample (EER 38.9%). Neither is a full challenge result. The 2019 audio test scores all fell within the demo's uncertainty band, and the 2021 subset lost 22 of 46 inputs during decoding. These audio runs validate the prototype path, not a reliable speech authenticity detector. [Speech data, results and reproduction](asvspoof-audio-pilot.md).

## 9. Testing

Unit tests cover feature dimensions, malformed input, split leakage, one-class metric errors, deterministic audio sampling, checkpoint matching, and API behavior when weights are missing. The local API also successfully inspected approved image and video media with the selected spatial checkpoint and the temporal scorer loaded. The standalone audio upload also succeeded. End-to-end tests are not model validation. Docker, GPU training and AWS deployment were not verified in this experiment.

## 10. Responsible use and limitations

The demo can miss manipulations or flag authentic media. Its score is not a guarantee or the probability that a person lied. Do not use results as the sole basis for accusations or consequential decisions. Haar face selection works best with a clear frontal face and does not track identity: a crowded shot or cut can change the person selected. Compression, unseen generators, lighting, demographics and recording devices may change results. The reported visual split has too few independent source pairs to justify real-world, cross-dataset or fairness claims.

Keep restricted datasets and derived media out of source control. Use authorized data and private local inference. Demo uploads are copied to temporary storage for processing and removed when the request ends; independently manage the original files and any exported JSON reports.

## 11. Conclusion

The implementation makes an experimental comparison of spatial, frequency, temporal and speech methods. In the available visual experiments, the plain spatial baseline was the best starting point and more sampled frames reduced missed manipulations. The detector should be used as a review aid, with refusals and uncertainty visible. Stronger conclusions require larger independent tests, external corpora, and coverage checks across capture conditions.

## References

1. Rössler et al., *FaceForensics++: Learning to Detect Manipulated Facial Images*, ICCV 2019. [Official project](https://github.com/ondyari/FaceForensics).
2. Tan and Le, *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*, ICML 2019. [Paper](https://proceedings.mlr.press/v97/tan19a.html).
3. Todisco et al., *ASVspoof 2019: Future Horizons in Spoofed and Fake Audio Detection*, Interspeech 2019. [Official research data](https://doi.org/10.7488/ds/2555).
4. Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017. [Paper](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html).
5. Li et al., *Celeb-DF: A Large-Scale Challenging Dataset for DeepFake Forensics*, CVPR 2020. [Official project](https://github.com/yuezunli/celeb-deepfakeforensics). A proposed independent visual benchmark, not a result reported here.
