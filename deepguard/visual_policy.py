"""Choose a spatial video operating point on validation, then audit a held-out split."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .data import image_tensor, read_manifest
from .models import load_model
from .train import calibrate, metrics


def mean_logit(values, count):
    return values[np.linspace(0, len(values) - 1, min(count, len(values)), dtype=int).tolist()].mean()


def choose_policy(scores, labels):
    """Choose from a small, fixed grid using validation balanced accuracy only."""
    labels = np.asarray(labels)
    if set(labels.tolist()) != {0, 1}:
        raise ValueError("Validation must contain both classes")
    options = []
    for count, logits in scores.items():
        temp = calibrate(np.asarray(logits), labels)
        for boundary in (0.0, -0.5, 0.5, -1.0, 1.0):
            pred = np.asarray(logits) >= boundary
            balanced_acc = ((pred[labels == 1]).mean() + (~pred[labels == 0]).mean()) / 2
            key = (balanced_acc, count == 4, -abs(boundary), boundary)
            options.append((key, dict(frame_count=count, temperature=temp, logit_boundary=boundary)))
    return max(options, key=lambda item: item[0])[1]


def score_cases(rows, model):
    scores = {4: [], 12: []}
    labels = []
    with torch.inference_mode():
        for row in rows:
            with np.load(row["path"], allow_pickle=False) as data:
                x = torch.stack([image_tensor(image) for image in data["x"]])
            z = torch.cat([model(chunk) for chunk in x.split(4)])
            if not torch.isfinite(z).all() or not len(z):
                raise ValueError("Invalid frame logits")
            for count in scores:
                scores[count].append(float(mean_logit(z, count)))
            labels.append(int(row["label"]))
    return {count: np.asarray(vals) for count, vals in scores.items()}, np.asarray(labels)


def report(scores, labels, reference_temp, policy):
    return {
        "reference": metrics(scores[4], labels, reference_temp),
        # Center logits on the validation-selected boundary before converting to a score.
        "selected_decisions": metrics(
            scores[policy["frame_count"]] - policy["logit_boundary"], labels, policy["temperature"]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = read_manifest(args.manifest)
    model, ck = load_model(args.checkpoint, "cpu")
    if ck["mode"] != "baseline":
        raise ValueError("Expected plain spatial baseline")
    val, y = score_cases([r for r in rows if r["split"] == "val" and r["kind"] == "video"], model)
    policy = choose_policy(val, y)
    with Path(args.checkpoint).open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    result = {
        "selection_split": "validation",
        "checkpoint_sha256": digest,
        "policy": policy,
        "validation": report(val, y, ck["temperature"], policy),
    }
    frozen = Path(args.output).with_suffix(".policy.json")
    frozen.write_text(json.dumps(result, indent=2) + "\n")
    test, y_test = score_cases([r for r in rows if r["split"] == "test" and r["kind"] == "video"], model)
    result["test"] = report(test, y_test, ck["temperature"], policy)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
