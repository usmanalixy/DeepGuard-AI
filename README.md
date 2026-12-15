# DeepGuard AI
BTech AI & Data Science research prototype. Image facial forgery detector (plain EfficientNet-B0 or EfficientNet-B0 + FFT), 12-frame video GRU, standalone 4-second audio CNN, optional paired visual score fusion, Grad-CAM, FastAPI and a same-origin web interface. **No trained weights or datasets are included.** Scores are not proof of authenticity.

## Reviewing a result

After analysing media in the web demo, choose **Download text summary** for the verdict, model score, scope and limitations without the upload filename, media or heatmap. **Download JSON report** still exports the full model response, including the cropped-face heatmap when available. Review that JSON before sharing it.

To run the browser-script regression tests with Node.js 18 or newer: `node --test tests/test_web_report.cjs`.

See the [GRU holdout report](docs/gru-holdout-validation.md) for the difference between the fixed-cutoff evaluation and the demo's uncertainty band. Both describe a small pilot on one face-swap family, not detection of fully AI-generated photographs.

## 1. Setup (Linux/Codespaces)
Use Python 3.11. Install ffmpeg and libsndfile1 (`sudo apt-get update && sudo apt-get install -y ffmpeg libsndfile1`).
```
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
```
For GPU use the official matched torch/torchvision installation at https://pytorch.org/get-started/locally/ instead of the CPU command. Check `python -c "import torch,torchvision; print(torch.__version__,torchvision.__version__,torch.cuda.is_available())"`. Keep dependencies up to date, and capture `python -m pip freeze > requirements-lock.txt` after installation. Do not share dataset files, credentials or private user uploads in Git.

## 2. Data
Request FaceForensics++ access: https://github.com/ondyari/FaceForensics . Start with c23 original and Deepfakes videos. Download their official train/val/test split JSONs from the official repository (`dataset/splits`). Keep the released directory layout. Then:
```
python -m deepguard.ff_preflight --splits data/splits --root data/ffpp
python -m deepguard.ff_manifest --root data/ffpp --splits data/splits --out data/visual.csv
python -m deepguard.preprocess --manifest data/visual.csv --output data/visual_prepared --errors artifacts/visual_rejected.json
```
For other datasets, create a CSV `path,label,split,group,kind` (label 0=real, 1=fake; split train/val/test; kind image/video/audio). Relative paths are relative to the CSV's directory. `group` must identify a source family (both original and all derivatives, ideally all recordings from the same identity/speaker); the same group cannot appear in multiple splits. Check for duplicate content under different names independently. For standalone audio use ASVspoof 2019 LA train/dev/eval for training and validation/testing, with ASVspoof 2021 DF as independent evaluation. Parse labels from official protocols, not filenames. Data rights and approvals apply. Example template: docs/manifest_example.csv. It refers to example files that you must replace.
```
python -m deepguard.preprocess --manifest data/audio.csv --output data/audio_prepared --errors artifacts/audio_rejected.json
```
Do not move prepared folders across systems without rewriting the absolute paths in the prepared manifest. Rejected files are logged; review rejection rates for each class and domain. No-face results are abstentions, not real classifications. Haar detector is only a baseline; replace with robust detection/tracking and rerun all training to improve it.

## 3. Training
Run a one-epoch smoke test before long training. Use GPU for serious training, workers=0 initially, reduce batch size if memory is insufficient. Ensure each split has both labels.
```
python -m deepguard.train fit --mode baseline --manifest data/visual_prepared/manifest.csv --batch 8 --epochs 1 --out artifacts/smoke.pt
python -m deepguard.train fit --mode baseline --manifest data/visual_prepared/manifest.csv --batch 16 --epochs 15 --out artifacts/baseline.pt
python -m deepguard.train fit --mode image --manifest data/visual_prepared/manifest.csv --batch 16 --epochs 15 --out artifacts/image.pt
python -m deepguard.train fit --mode video --manifest data/visual_prepared/manifest.csv --image-checkpoint artifacts/image.pt --batch 2 --epochs 15 --out artifacts/video.pt
python -m deepguard.train fit --mode audio --manifest data/audio_prepared/manifest.csv --batch 32 --epochs 15 --out artifacts/audio.pt
```
Pretrained EfficientNet weights download on first visual training. `--no-pretrained` is for offline smoke tests or training from scratch, not an equivalent accuracy setting. Best checkpoint is selected by validation ROC-AUC, early stopping is enabled, loss is class-weighted BCE, and temperature calibration is fitted on validation. The files are inference checkpoints, not full optimizer-resume checkpoints. For rigorous research, separate selection and calibration datasets and use independent test sets. Image-model metrics aggregate four frame logits per source video; for still-image deployment use a genuine still-image calibration/test corpus too.

## 4. Evaluation
```
python -m deepguard.train evaluate --manifest data/visual_prepared/manifest.csv --checkpoint artifacts/image.pt --out artifacts/image_test.json
python -m deepguard.train evaluate --manifest data/visual_prepared/manifest.csv --checkpoint artifacts/video.pt --batch 2 --out artifacts/video_test.json
python -m deepguard.train evaluate --manifest data/audio_prepared/manifest.csv --checkpoint artifacts/audio.pt --out artifacts/audio_test.json
```
For a fresh, source-disjoint FaceForensics++ subset prepared with both validation and test rows, compare four-frame and twelve-frame spatial aggregation with a fixed decision grid:
```bash
python -m deepguard.visual_policy --manifest data/fresh/manifest.csv --checkpoint artifacts/baseline.pt --output artifacts/fresh_metrics.json
```
The candidate and selection metrics are saved before the held-out test is scored. Keep this policy experimental unless separately verified. The command gives forced binary metrics; the demo's uncertainty policy is distinct.

Repeat baseline evaluation. For Celeb-DF v2 build a new CSV with official test labels and all test rows marked `test`; preprocess with identical settings. Do not retrain or tune on it. Compare ROC-AUC, F1, recall, precision, Brier score, confusion matrix, latency and abstention/coverage. Benchmark low resolution and compression separately, without contaminating training. Optional visual score fusion: generate paired image/video probabilities on identical clips in a separate calibration corpus and independent evaluation corpus, CSV columns `image,video,label`. You can join the predictions JSONs from evaluate by path (never row index). Verify matching labels and no leakage. Run `python -m deepguard.fusion --calibration data/fusion_cal.csv --test data/fusion_test.csv --out artifacts/fusion_candidate.json`. Only rename to `fusion.json` if selected by a separate validation experiment; do not use final test to select. Embedded video audio is not analyzed; future audiovisual fusion requires aligned clips and joint labels, e.g. a permitted FakeAVCeleb research dataset. Never average arbitrary model probabilities without validating fusion.

## 5. Application
```
# Use a trusted, locally trained baseline checkpoint as artifacts/image.pt.
# With artifacts/video.pt installed, the GRU supplies the primary video score.
# The spatial score is shown separately and is used if the GRU is unavailable.
python -m uvicorn deepguard.api:app --host 127.0.0.1 --port 8000
```
In Codespaces select Ports > 8000 > Open in Browser; keep port private. On a local machine open http://localhost:8000 . API documentation: `/docs`. `/health` lists loaded weights. A missing model returns HTTP 503, never a random prediction. Checkpoint names must be image.pt, video.pt, audio.pt. Restart after replacing weights. `curl -F 'file=@sample.jpg' http://localhost:8000/predict`.
Still-photo results refer to face-swap signals in the largest detected frontal face, not full-image AI generation or proof of authenticity. With no clear frontal face, an image is not assessed (HTTP 422). This wording and limitation are included in downloadable JSON reports.

Uploads are removed after request completion; the browser can download a report containing cropped face heatmap data. 50 MiB file limit, 120-second media duration, 12 sampled video frames, first 4 seconds audio, largest frontal face. No identity tracking. Grad-CAM is attention, not a pixel-level manipulation mask. Uncertainty band 0.4–0.6 is a heuristic, not a statistically calibrated abstention guarantee. Report actual measured errors and coverage. MP3/MOV/AVI support depends on codecs.

## 6. Container
```
docker build -t deepguard-ai .
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/artifacts:/models:ro" deepguard-ai
```
For AWS private demo deploy on a CPU VM or container service with authorized weights mounted read-only. Use TLS, authentication, request-body limit at proxy, timeouts, rate limiting, sandboxed decoder, disk quota, per-user job limits, and logging without private media. Do not publicly expose this development server. Stop or delete cloud resources to avoid charges. The API's own limit occurs after multipart parsing; enforce upstream limits too. Use one worker initially to avoid duplicating models in RAM. A production-grade background job queue and decoder isolation are not included.

## Report and presentation

- [Project report](docs/project-report.md)
- [Speech pilot results and limitations](docs/asvspoof-audio-pilot.md)
- [Private demo instructions and viva questions](docs/demo-and-viva.md)

For the official local ASVspoof 2019 LA archive, use `python -m deepguard.asvspoof_manifest --root data/LA --out data/audio.csv` to verify speaker separation and build the input CSV. After evaluation, run `python -m deepguard.audio_metrics artifacts/audio_test.predictions.json` for empirical EER.

## 7. Tests and limitations
`python -m pytest -q` covers model shapes, input transforms, invalid faces, manifest leakage, evaluation metrics, no-weight API handling, Grad-CAM and synthetic audio feature extraction. These are smoke tests, not proof of model performance. CPU speech training and limited 2021 evaluation are documented in [the audio pilot](docs/asvspoof-audio-pilot.md). CPU training on real FaceForensics++ clips is documented in [the fixed-split comparison](docs/faceforensics-model-comparison.md). GPU and Docker/AWS deployment are not verified. Review the academic guide in the conversation for reporting and error handling. Source: official PyTorch, FaceForensics++, Celeb-DF and ASVspoof dataset documentation.
