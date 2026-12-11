"""Check the development interpreter and optional CPU image stack."""

import argparse
import sys
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-stack", action="store_true",
                        help="Run an offline EfficientNet-B0 CPU forward pass.")
    args = parser.parse_args(argv)

    if sys.version_info[:2] != (3, 11):
        print(f"Expected Python 3.11, found {sys.version.split()[0]}. "
              "Select the project interpreter or rebuild the Codespace.",
              file=sys.stderr)
        return 1

    print(f"Python {sys.version.split()[0]}: OK")
    if not args.image_stack:
        return 0

    try:
        import torch
        from torchvision.models import efficientnet_b0

        model = efficientnet_b0(weights=None, num_classes=2).cpu().eval()
        with torch.inference_mode():
            output = model(torch.zeros((1, 3, 224, 224), device="cpu"))
        if tuple(output.shape) != (1, 2) or not torch.isfinite(output).all().item():
            raise RuntimeError("Expected two finite logits for one test image")
    except (ImportError, OSError, RuntimeError) as exc:
        print(f"Image stack check failed: {exc}", file=sys.stderr)
        print("Install matching CPU builds of torch and torchvision in the active "
              "environment using the official PyTorch selector.", file=sys.stderr)
        return 2

    print("EfficientNet-B0 CPU forward pass: OK (random weights, no media).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
