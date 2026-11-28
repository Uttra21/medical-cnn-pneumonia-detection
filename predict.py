"""Classify chest X-rays from the command line.

Usage:
    python predict.py path/to/xray.jpeg
    python predict.py path/to/folder --json
    python predict.py xray.jpeg --cam heatmap.png      # save a Grad-CAM style overlay

Educational project, not a medical device.
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from src.model import load_model, overlay_cam, predict

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def main():
    ap = argparse.ArgumentParser(description="Pneumonia detection from chest X-rays")
    ap.add_argument("input", help="Image file or folder")
    ap.add_argument("--model", default="models/pneumonia_resnet18.pth")
    ap.add_argument("--threshold", type=float, default=None, help="Override the stored threshold")
    ap.add_argument("--cam", help="Save a heatmap overlay to this path (single image only)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta = load_model(args.model, device)
    if args.threshold is not None:
        meta["threshold"] = args.threshold

    path = Path(args.input)
    files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS) if path.is_dir() else [path]

    results = []
    for f in files:
        img = Image.open(f)
        r = predict(model, img, meta, device, with_cam=bool(args.cam))
        if args.cam and r["cam"] is not None:
            overlay_cam(img, r["cam"]).save(args.cam)
        r.pop("cam")
        r["file"] = str(f)
        results.append(r)
        if not args.json:
            print(f"{f.name}: {r['label']}  p(pneumonia)={r['pneumonia_probability']:.3f}")

    if args.json:
        print(json.dumps(results, indent=2))
    elif args.cam:
        print("Heatmap saved to", args.cam)


if __name__ == "__main__":
    main()
