import pytest
from deepguard.asvspoof_manifest import PROTOCOLS, build


def make_extraction(root, overlap=False):
    protocols = root / "ASVspoof2019_LA_cm_protocols"
    protocols.mkdir()
    for i, (subset, ext, split, letter) in enumerate(PROTOCOLS):
        folder = root / f"ASVspoof2019_LA_{subset}" / "flac"
        folder.mkdir(parents=True)
        speaker = f"LA_{0 if overlap else i:04d}"
        rows = []
        for j, label in enumerate(("bonafide", "spoof")):
            clip = f"LA_{letter}_{j:07d}"
            (folder / f"{clip}.flac").touch()
            rows.append(f"{speaker} {clip} - - {label}")
        (protocols / f"ASVspoof2019.LA.cm.{subset}.{ext}.txt").write_text("\n".join(rows))


def test_official_protocol_mapping(tmp_path):
    make_extraction(tmp_path)
    rows = build(tmp_path)
    assert [(r["split"], r["label"]) for r in rows] == [
        (split, label) for split in ("train", "val", "test") for label in (0, 1)
    ]


def test_audio_split_rejects_speaker_overlap(tmp_path):
    make_extraction(tmp_path, overlap=True)
    with pytest.raises(ValueError, match="Speaker appears in multiple splits"):
        build(tmp_path)


def test_subsampling_stable_to_manifest_order_and_checks_size(tmp_path):
    from deepguard.asvspoof_manifest import subset_rows
    make_extraction(tmp_path)
    rows = build(tmp_path)
    caps = dict(train=1, val=1, test=1)
    assert subset_rows(rows, caps, 42) == subset_rows(list(reversed(rows)), caps, 42)
    with pytest.raises(ValueError, match="fewer than"):
        subset_rows(rows, dict(train=2, val=1, test=1), 42)
