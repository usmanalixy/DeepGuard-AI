import numpy as np
import pytest
import torch

from deepguard import inference


@pytest.mark.parametrize(
    "models,fusion,primary,label,has_heatmap",
    [
        ({"video", "image"}, None, "video", "Temporal GRU model score", True),
        ({"image"}, None, "image", "Spatial model score (GRU unavailable)", True),
        ({"video"}, None, "video", "Temporal GRU model score", False),
        ({"video", "image"}, 0.9, "fusion", "Combined visual model score", True),
    ],
)
def test_video_score_and_heatmap_remain_distinct(monkeypatch, tmp_path, models, fusion, primary, label, has_heatmap):
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    monkeypatch.setattr(inference, "read_video", lambda _: ([frame] * 12, list(range(12))))
    monkeypatch.setattr(inference, "image_tensor", lambda _: torch.zeros(3, 8, 8))
    monkeypatch.setattr(inference, "gradcam", lambda *args: "example")
    monkeypatch.setattr(inference, "fuse", lambda *_: fusion)
    engine = inference.Engine(tmp_path, device="cpu")
    engine.fusion = fusion
    if "image" in models:
        engine.models["image"] = (lambda x: torch.full((len(x),), -2.0), {"temperature": 1.0})
    if "video" in models:
        engine.models["video"] = (lambda x: torch.tensor([1.0]), {"temperature": 1.0})
    result = engine.predict(tmp_path / "clip.mp4", "video")
    assert result["primary_component"] == primary
    assert result["score"] == result["components"][primary]
    assert result["score_label"] == label
    assert "not proof" in result["limitation"]
    if has_heatmap:
        assert result["heatmap_component"] == "image"
        assert "spatial model on one frame" in result["heatmap_note"]
        assert "not the temporal GRU" in result["heatmap_note"]
    else:
        assert "heatmap_png_base64" not in result
        assert "heatmap_note" not in result
