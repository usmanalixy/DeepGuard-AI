# Demo checklist and viva preparation

## Run privately

1. Clone the repository, check out `develop`, and follow the README to install matching CPU builds of PyTorch and torchvision.
2. Run `python -m pytest -q` to verify the environment.
3. Put a trusted, locally trained visual checkpoint in `artifacts/image.pt`. Install `artifacts/video.pt` for the guide’s default GRU video score, and `artifacts/audio.pt` for audio. With no GRU installed, video uses the spatial score. For the optional 12-frame spatial score, install the [matching policy](faceforensics-error-reduction.md#use-the-result-in-the-private-demo). Never load a model from an unknown source.
4. Run `python -m uvicorn deepguard.api:app --host 127.0.0.1 --port 8000`. In a remote environment, use its private port-forwarding feature rather than a public link. Confirm `/health` lists the intended models.
5. Upload an approved, in-scope video and explain the default GRU score, the sampled frames and any difference from the spatial score. Grad-CAM shows what influenced the spatial model, not proof of tampering. Then try an approved still: a low face-swap score cannot tell whether the whole photo was AI-generated. Download the JSON report, and try a permitted still without a clear frontal face to show the “Image not assessed” response.
6. Present the results with clip counts, split rules and limitations. Say “the spatial EfficientNet-B0 pilot classified 20 of 23 clips correctly on a small held-out FaceForensics++ subset.” This is not the GRU result, a still-photo accuracy figure, or a real-world guarantee.

### What is ready to demonstrate

Image, video and FLAC uploads returned successful responses on the private CPU demo. Keep the test file small and approved for use. The visual score can flag possibilities, not prove tampering. The audio model is experimental: all scores on the 100-clip pilot fell inside the app's uncertainty band. An “uncertain” audio result is expected and is an honest part of the demo.

## Viva questions

1. **Why split by source pair instead of by frame?** Adjacent frames and related videos share the same face, background and compression. Random frame splitting lets near-identical examples reach training and test.
2. **What is the baseline?** Pretrained EfficientNet-B0 fine-tuned on face crops. The system scores a clip by averaging four sampled frame logits and applying a sigmoid.
3. **What did FFT add?** A second input view using image-frequency magnitudes. It did not improve the measured result on the initial subset.
4. **Why did a higher GRU ROC-AUC not guarantee a better F1?** ROC-AUC measures ranking over thresholds; F1 uses one decision threshold. The GRU missed several fakes at that threshold.
5. **Why keep the audio model separate?** Audio labels describe speech spoofing; a video label does not identify whether its soundtrack was manipulated. Joint fusion needs annotated paired samples.
6. **What does temperature scaling change?** The confidence scale. Positive temperature leaves the score ordering intact, so it does not fix ranking or by itself change the sign of a logit.
7. **What is a false negative?** A manipulation within the model’s intended scope that it misses. A false positive flags an unmanipulated item. The demo can return an uncertain result. For stills, “No strong face-swap signal detected” does not certify authenticity or rule out whole-image AI generation.
8. **How would you improve reliability?** Add source-disjoint data and multiple manipulation families, test outside the training dataset and audit failures by quality and identity. Do not tune parameters on the final test set.
9. **What does Grad-CAM show?** Pixels in the crop that influenced the visual score. It is not a forensic mask.
10. **Why reject an upload?** If decoding or face detection fails, a precise explanation is more useful than an unsupported score.
