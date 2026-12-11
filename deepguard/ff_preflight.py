"""Validate FaceForensics++ split metadata and optional local c23 media.

Run before building the training manifest:
    python -m deepguard.ff_preflight --splits data/splits
    python -m deepguard.ff_preflight --splits data/splits --root data/ffpp

This checks source IDs and exact bytes, not identities or near-duplicates.
No media are downloaded and no files are modified.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys


SPLITS = ("train", "val", "test")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def audit_splits(directory):
    directory = Path(directory)
    seen = {}
    report = {}
    for split in SPLITS:
        path = directory / f"{split}.json"
        raw = path.read_bytes()
        pairs = json.loads(raw)
        if not isinstance(pairs, list) or not pairs:
            raise ValueError(f"{path.name}: expected a nonempty list of pairs")
        for pair in pairs:
            if (not isinstance(pair, list) or len(pair) != 2
                    or not all(isinstance(i, str) and re.fullmatch(r"[0-9]{3}", i)
                               for i in pair)):
                raise ValueError(f"{path.name}: expected two three-digit source IDs")
            for source in pair:
                if source in seen:
                    raise ValueError(f"Repeated source ID {source}: {seen[source]} and {split}")
                seen[source] = split
        report[split] = {"pairs": len(pairs), "source_ids": 2 * len(pairs),
                         "split_sha256": hashlib.sha256(raw).hexdigest()}
    return report


def audit_media(root, directory, report, min_per_class):
    from .ff_manifest import build

    root = Path(root)
    if not root.is_dir():
        raise ValueError("Media root directory does not exist")
    rows = build(root, directory)
    # A manipulated sample needs both referenced originals for traceable provenance.
    originals = {Path(row["path"]).stem for row in rows if row["label"] == "0"}
    hashes = {}
    counts = Counter()
    for row in rows:
        path = Path(row["path"])
        if row["label"] == "1" and not set(path.stem.split("_")) <= originals:
            raise ValueError(f"Missing source original for {path.name}")
        if path.stat().st_size == 0:
            raise ValueError(f"Empty media: {path.name}")
        checksum = digest(path)
        previous = hashes.setdefault(checksum, (row["split"], row["label"]))
        if previous[0] != row["split"]:
            raise ValueError(f"Exact media duplicate across {previous[0]} and {row['split']}: {path.name}")
        if previous[1] != row["label"]:
            raise ValueError(f"Exact media duplicate has conflicting labels: {path.name}")
        counts[row["split"], row["label"]] += 1
    for split in SPLITS:
        real, fake = counts[split, "0"], counts[split, "1"]
        if min(real, fake) < min_per_class:
            raise ValueError(f"{split}: need {min_per_class} per class; found {real} real and {fake} fake")
        report[split].update(real_files=real, fake_files=fake,
                             source_ids_with_real_file=real)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--min-per-class", type=int, default=1)
    args = parser.parse_args(argv)
    if args.min_per_class < 1:
        parser.error("--min-per-class must be positive")
    try:
        report = audit_splits(args.splits)
        if args.root is not None:
            audit_media(args.root, args.splits, report, args.min_per_class)
    except (OSError, ValueError) as exc:
        print(f"Preflight failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"media_checked": args.root is not None, "splits": report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
