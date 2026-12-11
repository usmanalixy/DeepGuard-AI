# DeepGuard AI: Deepfake detection for faces, video and speech

**B.Tech Artificial Intelligence & Data Science major project**  
Usman Ali · CT Group of Institutions, Jalandhar  
Faculty advisor: Ankita Gupta

## Abstract

DeepGuard AI is a research prototype for flagging possible manipulation in facial images, videos and short speech samples. It compares spatial image features, added frequency-domain features and temporal video features. A separate audio classifier learns from log-Mel spectrograms. A local web interface reports the model score, what was analyzed, and the component scores. Model outputs are indicators for review, not evidence that a recording is authentic or manipulated.

## Problem and objectives

Video and speech may both be manipulated, but neither a single frame nor a short audio excerpt can establish authenticity. The project asks whether extra frequency or temporal information improves on a spatial baseline, and whether a separate audio model distinguishes spoofed speech on a speaker-disjoint test. The engineering objectives are reproducible data preparation, traceable evaluation, and a demo that exposes limitations rather than forcing a decision for every upload.

## System design

```text
Image → frontal face crop → EfficientNet-B0 [optional FFT features] → visual score
Video → 12 sampled face crops → mean frame logits OR CNN features → GRU → visual score
Audio → mono 16 kHz, first 4 seconds → 64-band log-Mel → CNN → audio score
FastAPI → validated upload → model → score, uncertainty, scope, JSON
```

Images are normalized to match the pretrained backbone. The spatial model uses the 1,280-dimensional EfficientNet-B0 embedding. The FFT variant concatenates 32 features learned from the log magnitude of the grayscale Fourier transform. The GRU reads 12 ordered embeddings from a frozen FFT encoder and summarizes them with 128 hidden units. The audio CNN uses three convolutional stages followed by global pooling. Embedded video audio is not analyzed. The visual and audio scores are not combined.

Grad-CAM highlights locations in a crop that affected the visual score. It is not a tamper mask and does not prove why a video was made. If preprocessing cannot obtain a suitable crop on every sampled video frame, the system declines to score the clip.

## Data and methodology

- **Visual:** Use the official FaceForensics++ source-pair splits, not random frame splits. Keep originals and their two manipulation directions in the same split. Audit duplicate hashes and keep held-out data out of training. The reported research runs use c23 originals and the Deepfakes manipulation family only.
- **Audio:** Use the official ASVspoof 2019 Logical Access protocol files to assign labels and split speakers. An audio clip is an observation; a speaker is the split group. Results on a sampled pilot cannot be compared directly with published full-corpus challenge scores.
- **Training:** With a fixed seed, train with class-weighted binary cross-entropy and AdamW. Select checkpoints using validation ROC-AUC. Estimate temperature from validation logits. Where a new decision cutoff or frame count is tested, freeze it on distinct validation material before scoring the fresh test set.
- **Reporting:** Report accuracy, precision, recall, F1, ROC-AUC and Brier score with a confusion matrix. Also report preprocessing rejection counts. ROC-AUC measures ranking across cutoffs; false negatives and false positives measure decisions at one cutoff. Count rejected clips separately instead of silently dropping them from an accuracy claim.

## Verified visual experiment

The initial 48-clip pilot showed that the pipeline could train, validate and evaluate on real files: 46 passed preprocessing and the baseline correctly classified 8 of 12 scored test clips. A fresh 120-clip comparison had 111 usable clips and 23 scored test clips, from six test source pairs.

| Model | Correct | F1 | ROC-AUC | False positives | False negatives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain EfficientNet-B0 | 20/23 | 0.870 | 0.970 | 2 | 1 |
| EfficientNet-B0 + FFT | 17/23 | 0.625 | 0.894 | 0 | 6 |
| Frozen CNN + GRU | 16/23 | 0.533 | 0.955 | 0 | 7 |

The plain spatial model was the best at the pre-set decision cutoff on this subset. The GRU's ranking was stronger than its thresholded recall. It trained for one epoch, compared with three for the image models, so the result does not establish that temporal models are generally inferior. [Reproducibility and details](faceforensics-model-comparison.md).

## Reducing detection errors on fresh clips

We kept the stronger spatial weights fixed and compared four frames with twelve. The policy was chosen on validation clips, then evaluated on 68 other clips. It improved from 59/68 to 61/68 correct. Missed manipulated clips fell from 3 to 0, while false alarms rose from 6 to 7. Four additional test clips could not be scored after face preprocessing. This result supports the 12-frame preset for the research demo, but not a claim about unseen datasets or real-world error rates. [Method and operational trade-off](faceforensics-error-reduction.md).

## Responsible use and limitations

The demo can miss manipulations or flag authentic media. Its score is not a guarantee or the probability that a person lied. Do not use results as the sole basis for accusations or consequential decisions. Haar face selection works best with a clear frontal face and does not track identity: a crowded shot or cut can change the person selected. Compression, unseen generators, lighting, demographics and recording devices may change results. The reported visual split has too few independent source pairs to justify real-world, cross-dataset or fairness claims.

Keep restricted datasets and derived media out of source control. Use authorized data and private local inference. Demo uploads are copied to temporary storage for processing and removed when the request ends; independently manage the original files and any exported JSON reports.

## References

1. Rössler et al., *FaceForensics++: Learning to Detect Manipulated Facial Images*, ICCV 2019. [Official project](https://github.com/ondyari/FaceForensics).
2. Tan and Le, *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*, ICML 2019. [Paper](https://proceedings.mlr.press/v97/tan19a.html).
3. Todisco et al., *ASVspoof 2019: Future Horizons in Spoofed and Fake Audio Detection*, Interspeech 2019. [Official research data](https://doi.org/10.7488/ds/2555).
4. Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017. [Paper](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html).
5. Li et al., *Celeb-DF: A Large-Scale Challenging Dataset for DeepFake Forensics*, CVPR 2020. [Official project](https://github.com/yuezunli/celeb-deepfakeforensics). A proposed independent visual benchmark, not a result reported here.
