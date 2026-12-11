# DeepGuard AI

Final-year B.Tech AI & Data Science major project: an explainable deepfake detection framework using spatial, temporal, and frequency-domain analysis.

## Status

Environment setup is the first milestone. No datasets, model weights, measured detection scores, or deployed service are included yet. This is intended as a forensic aid, not proof that a file is authentic or manipulated.

## Set up in Codespaces

1. Sync `main` in VS Code. In an existing Codespace, use **Codespaces: Rebuild Container** to apply the Python 3.11 dev-container configuration. Open a new terminal afterward.
2. Check the environment: `python scripts/check_environment.py`.
3. For the image baseline work, create an isolated environment: `python -m venv .venv`, then `source .venv/bin/activate` on Linux/Codespaces. Use the [official PyTorch installer](https://pytorch.org/get-started/locally/) to select Linux, Pip and CPU, and install matching `torch` and `torchvision` builds. Re-run `python scripts/check_environment.py --image-stack` to check imports and run an offline EfficientNet-B0 forward pass without pretrained weights.
4. Use a separate GPU environment for larger training runs. Codespaces is the development workspace, not the assumed GPU training machine.

If the version check fails, select the container's Python 3.11 interpreter. If the image-stack check fails, use `python -m pip show torch torchvision` in the same virtual environment and reinstall a matching pair from PyTorch's selector. Don't mix CPU and CUDA wheels in one environment.

## Development order

1. Environment setup, then dataset permissions, provenance and leakage-free splits.
2. Image baseline: EfficientNet-B0. Keep frames and derivatives of the same source video together; group by identity where metadata permits. Preserve an independent test set.
3. Add FFT frequency features, then CNN + GRU video analysis and CNN + log-Mel audio analysis.
4. Compare branches, calibrate and fuse scores, and add Grad-CAM explanations.
5. Build the FastAPI backend and initial HTML/CSS/JavaScript frontend. Add reports and independent evaluation before Docker/AWS deployment.

Dataset candidates from the guide: [FaceForensics++](https://github.com/ondyari/FaceForensics), [Celeb-DF v2](https://github.com/yuezunli/celeb-deepfakeforensics), [DFDC](https://www.kaggle.com/c/deepfake-detection-challenge/data), and [ASVspoof](https://www.asvspoof.org/index2021.html). Review each provider's terms before downloading. Keep raw media, model artifacts, and credentials out of Git.
