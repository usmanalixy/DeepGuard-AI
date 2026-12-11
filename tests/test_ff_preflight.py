import json

import pytest

from deepguard.ff_preflight import audit_media, audit_splits


def fixture_splits(tmp_path):
    for split, pair in zip(("train", "val", "test"),
                           (("000", "001"), ("002", "003"), ("004", "005")), strict=True):
        (tmp_path / f"{split}.json").write_text(json.dumps([pair]))
    return tmp_path


def test_split_rejects_source_overlap(tmp_path):
    splits = fixture_splits(tmp_path)
    assert audit_splits(splits)["train"]["source_ids"] == 2
    (splits / "test.json").write_text('[["000", "005"]]')
    with pytest.raises(ValueError, match="Repeated source ID"):
        audit_splits(splits)


def test_media_rejects_cross_split_duplicate(tmp_path):
    splits = fixture_splits(tmp_path)
    root = tmp_path / "media"
    real = root / "original_sequences/youtube/c23/videos"
    fake = root / "manipulated_sequences/Deepfakes/c23/videos"
    for folder in (real, fake):
        folder.mkdir(parents=True)
    for n in range(6):
        (real / f"{n:03}.mp4").write_bytes(f"real-{n}".encode())
    for n in (0, 2, 4):
        (fake / f"{n:03}_{n + 1:03}.mp4").write_bytes(f"fake-{n}".encode())
    report = audit_media(root, splits, audit_splits(splits), 1)
    assert report["val"]["real_files"] == 2
    assert report["test"]["fake_files"] == 1
    (fake / "004_005.mp4").write_bytes(b"fake-0")
    with pytest.raises(ValueError, match="duplicate across"):
        audit_media(root, splits, audit_splits(splits), 1)
