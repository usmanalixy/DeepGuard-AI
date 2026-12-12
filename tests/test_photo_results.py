import io

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from deepguard import inference
from deepguard.api import app


@pytest.fixture
def photo_client(tmp_path, monkeypatch):
    (tmp_path / "image.pt").touch()
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    detector = lambda x: torch.tensor([-3.])
    monkeypatch.setattr(inference, "load_model", lambda *args: (detector, dict(mode="baseline", temperature=1.)))
    monkeypatch.setattr(inference, "gradcam", lambda *args: None)
    with TestClient(app) as client:
        yield client


def test_photo_result_does_not_claim_authenticity(photo_client, monkeypatch):
    monkeypatch.setattr(inference, "read_image", lambda _: np.zeros((8, 8, 3), dtype=np.uint8))
    rsp = photo_client.post("/predict", files={"file": ("photo.jpg", b"placeholder", "image/jpeg")})
    assert rsp.status_code == 200
    result = rsp.json()
    assert result["verdict"] == "No strong face-swap signal detected"
    assert result["score_label"] == "Face-swap model score"
    assert result["limitation"] == inference.PHOTO_LIMITATION
    assert result["score"] < .4


def test_photo_without_a_face_is_not_assessed(photo_client):
    data = io.BytesIO()
    Image.new("RGB", (120, 120), "black").save(data, format="PNG")
    rsp = photo_client.post("/predict", files={"file": ("no-face.png", data.getvalue(), "image/png")})
    assert rsp.status_code == 422
    assert rsp.json() == {"detail": "Image not assessed: no sufficiently clear frontal face was detected."}


@pytest.mark.parametrize("score, label", [(0.40, "No strong face-swap signal detected"),
                                         (0.50, "Uncertain face-swap result"),
                                         (0.60, "Possible face swap")])
def test_photo_wording_keeps_existing_cutoffs(score, label):
    assert inference.photo_verdict(score) == label
