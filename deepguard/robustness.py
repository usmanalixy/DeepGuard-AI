"""Stress-test a fixed spatial policy on already-preprocessed test crops."""
import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .data import image_tensor, read_manifest
from .inference import Engine
from .train import metrics
from .visual_policy import mean_logit


def jpeg45(crop):
    with io.BytesIO() as buf:
        Image.fromarray(crop).save(buf, format="JPEG", quality=45)
        buf.seek(0)
        with Image.open(buf) as im:
            return np.array(im.convert("RGB"))


def down_up_112(crop):
    im = Image.fromarray(crop)
    return np.array(im.resize((112, 112), Image.Resampling.BILINEAR)
                     .resize(im.size, Image.Resampling.BILINEAR))


def stress(model, policy, rows, transform):
    logits = []
    latency = []
    for row in rows:
        with np.load(row["path"], allow_pickle=False) as data:
            crops = data["x"]
        x = torch.stack([image_tensor(transform(crop)) for crop in crops])
        with torch.inference_mode():
            start = time.perf_counter()
            z = torch.cat([model(chunk) for chunk in x.split(4)])
            latency.append((time.perf_counter() - start) * 1000)
        logits.append(float(mean_logit(z, policy["frame_count"])))
    labels = np.asarray([int(r["label"]) for r in rows])
    return {
        **metrics(np.asarray(logits) - policy["logit_boundary"], labels, policy["temperature"]),
        "classifier_ms_p50": float(np.median(latency)),
        "classifier_ms_p95": float(np.percentile(latency, 95)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    engine = Engine(args.model_dir, "cpu")
    if engine.visual_policy is None:
        raise ValueError("Install the frozen spatial video policy alongside its checkpoint")
    rows = [r for r in read_manifest(args.manifest) if r["split"] == "test" and r["kind"] == "video"]
    if {r["label"] for r in rows} != {"0", "1"}:
        raise ValueError("Test set must have both classes")
    model, _ = engine.models["image"]
    result = {}
    for name, transform in [("original", lambda im: im), ("jpeg45", jpeg45), ("down_up_112", down_up_112)]:
        result[name] = stress(model, engine.visual_policy, rows, transform)
        print(name, json.dumps(result[name]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
