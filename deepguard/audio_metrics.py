"""Report empirical EER (linear interpolation) for binary audio evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve


def equal_error_rate(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    if labels.ndim != 1 or labels.shape != scores.shape or set(labels.tolist()) != {0, 1}:
        raise ValueError("Expected one finite score per item, with both labels 0 and 1")
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite")
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    diff = fpr - (1 - tpr)
    hi = int(np.flatnonzero(diff >= 0)[0])
    if diff[hi] == 0:
        return float(fpr[hi])
    lo = hi - 1
    fraction = -diff[lo] / (diff[hi] - diff[lo])
    return float(fpr[lo] + fraction * (fpr[hi] - fpr[lo]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions")
    args = parser.parse_args()
    rows = json.loads(Path(args.predictions).read_text())
    print(json.dumps(dict(n=len(rows), eer=equal_error_rate(
        [r["label"] for r in rows], [r["logit"] for r in rows]
    ))))


if __name__ == "__main__":
    main()
