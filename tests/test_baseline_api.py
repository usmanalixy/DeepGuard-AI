import numpy as np
import torch

from deepguard import inference


class Stub(torch.nn.Module):
    def __init__(self, logit):
        super().__init__()
        self.logit = logit

    def forward(self, x):
        return torch.full((x.shape[0],), self.logit)


def test_installed_spatial_baseline_is_the_video_default(tmp_path, monkeypatch):
    for name in ("image", "video"):
        (tmp_path / f"{name}.pt").touch()
    def load(path, device):
        return (Stub(2.), dict(mode="baseline", temperature=1.)) if path.stem == "image" else (
            Stub(-2.), dict(mode="video", temperature=1.))
    monkeypatch.setattr(inference, "load_model", load)
    monkeypatch.setattr(inference, "read_video", lambda path: (np.zeros((12, 8, 8, 3), dtype=np.uint8), list(range(12))))
    monkeypatch.setattr(inference, "gradcam", lambda *args: None)
    engine = inference.Engine(tmp_path, "cpu")
    result = engine.predict("stub.mp4", "video")
    assert result["primary_component"] == "image"
    assert result["score"] == result["components"]["image"] > result["components"]["video"]
    assert result["verdict"] == "likely manipulated"
