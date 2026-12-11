"""Build a leak-checked ASVspoof 2019 Logical Access manifest from an official extraction."""
import argparse
from collections import Counter
from pathlib import Path
from random import Random
import re

from .data import write_manifest

PROTOCOLS = (
    ("train", "trn", "train", "T"),
    ("dev", "trl", "val", "D"),
    ("eval", "trl", "test", "E"),
)


def build(root, *, allow_missing=False):
    root = Path(root).resolve()
    seen_files = set()
    speaker_splits = {}
    rows = []
    for subset, suffix, split, letter in PROTOCOLS:
        protocol = root / "ASVspoof2019_LA_cm_protocols" / f"ASVspoof2019.LA.cm.{subset}.{suffix}.txt"
        counts = Counter()
        for line_number, raw in enumerate(protocol.read_text().splitlines(), 1):
            if not raw.strip():
                continue
            fields = raw.split()
            if len(fields) != 5:
                raise ValueError(f"Malformed protocol row: {protocol.name}:{line_number}")
            speaker, clip, _, _, origin = fields
            if not re.fullmatch(r"LA_\d+", speaker) or not re.fullmatch(fr"LA_{letter}_\d+", clip):
                raise ValueError(f"Unexpected ID in {protocol.name}:{line_number}")
            if origin not in ("bonafide", "spoof"):
                raise ValueError(f"Unexpected label in {protocol.name}:{line_number}")
            if speaker_splits.setdefault(speaker, split) != split:
                raise ValueError(f"Speaker appears in multiple splits: {speaker}")
            if clip in seen_files:
                raise ValueError(f"Duplicate clip ID: {clip}")
            seen_files.add(clip)
            path = root / f"ASVspoof2019_LA_{subset}" / "flac" / f"{clip}.flac"
            if not path.is_file():
                if allow_missing:
                    continue
                raise FileNotFoundError(path)
            label = int(origin == "spoof")
            counts[label] += 1
            rows.append(dict(path=str(path), label=label, split=split, group=speaker, kind="audio"))
        if set(counts) != {0, 1}:
            raise ValueError(f"Need both labels in {split}; got {dict(counts)}")
    return rows


def subset_rows(rows, per_split, seed):
    """Sample uniquely within each split and label in official ID order."""
    sample = []
    for split in ('train', 'val', 'test'):
        count = per_split[split]
        if count < 1:
            raise ValueError("Each sample size must be positive")
        for label in (0, 1):
            group = sorted((r for r in rows if r["split"] == split and r["label"] == label),
                           key=lambda r: (r["group"], Path(r["path"]).stem))
            if len(group) < count:
                raise ValueError(f"{split} label {label} has fewer than {count} valid files")
            sample.extend(Random(seed).sample(group, count))
    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="Path to the extracted LA directory")
    parser.add_argument("--out", required=True)
    parser.add_argument("--allow-missing", action="store_true", help="Allow an explicitly sampled local subset")
    parser.add_argument("--pilot", action="store_true", help="Select 90/30/50 per class across train/dev/eval")
    args = parser.parse_args()
    if args.pilot and args.allow_missing:
        parser.error("--pilot requires a complete local extraction")
    rows = build(args.root, allow_missing=args.allow_missing)
    if args.pilot:
        rows = subset_rows(rows, dict(train=90, val=30, test=50), 20261212)
    write_manifest(args.out, rows)
    print(dict(Counter((r["split"], r["label"]) for r in rows)))


if __name__ == "__main__":
    main()
