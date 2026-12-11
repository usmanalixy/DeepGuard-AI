import numpy as np
import torch

from deepguard import inference


class Stub(torch.nn.Module):
    def __init__(self, logit):
        super().__init__()
        self.logit = logit

    def forward(self, x):
        return torch.full((x.shape[0],), self.logit)


def test_gru_is_the_video_default_even_with_spatial_baseline(tmp_path, monkeypatch):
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
    assert result["primary_component"] == "video"
    assert result["score"] == result["components"]["video"] < result["components"]["image"]
    assert result["verdict"] == "likely genuine"


def test_policy_is_applied_only_to_matching_weights(tmp_path, monkeypatch):
    import hashlib
    import json

    (tmp_path / "image.pt").write_bytes(b"trusted")
    config = dict(checkpoint_sha256=hashlib.sha256(b"trusted").hexdigest(),
                  policy=dict(frame_count=12, temperature=1., logit_boundary=1.))
    config_path = tmp_path / "visual_policy.json"
    config_path.write_text(json.dumps(config))
    monkeypatch.setattr(inference, "load_model", lambda *args: (Stub(2.), dict(mode="baseline", temperature=1.)))
    monkeypatch.setattr(inference, "read_video", lambda path: (np.zeros((12, 8, 8, 3), dtype=np.uint8), list(range(12))))
    monkeypatch.setattr(inference, "gradcam", lambda *args: None)
    result = inference.Engine(tmp_path, "cpu").predict("stub.mp4", "video")
    assert result["primary_component"] == "image"
    assert result["aggregation_frames"] == 12
    assert result["score"] == inference.probability(1., 1.)
    (tmp_path / "image.pt").write_bytes(b"other")
    import pytest
    with pytest.raises(ValueError, match="does not match"):
        inference.Engine(tmp_path, "cpu")


def test_explicit_fusion_overrides_gru_default(tmp_path, monkeypatch):
    import json
    for name in ("image", "video"):
        (tmp_path / f"{name}.pt").touch()
    (tmp_path / "fusion.json").write_text(json.dumps({"configured": True}))
    monkeypatch.setattr(inference, "load_model", lambda path, device: (
        Stub(2. if path.stem == "image" else -2.), dict(mode=path.stem, temperature=1.)))
    monkeypatch.setattr(inference, "read_video", lambda path: (np.zeros((12, 8, 8, 3), dtype=np.uint8), list(range(12))))
    monkeypatch.setattr(inference, "gradcam", lambda *args: None)
    monkeypatch.setattr(inference, "fuse", lambda scores, config: .55)
    result = inference.Engine(tmp_path, "cpu").predict("stub.mp4", "video")
    assert result["primary_component"] == "fusion"
    assert result["score"] == result["components"]["fusion"] == .55
    assert result["verdict"] == "uncertain"
