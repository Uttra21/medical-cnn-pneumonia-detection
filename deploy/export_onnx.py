"""Convert models/pneumonia_resnet18.pth into the files the browser demo needs.

    pip install onnx onnxscript onnxruntime
    python deploy/export_onnx.py

Writes docs/model.onnx (outputs logits and a 7x7 activation map) and
docs/model.json, then checks ONNX Runtime against PyTorch.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.model import MEAN, STD, ResNetWithCAM, load_model  # noqa: E402

CKPT = ROOT / "models" / "pneumonia_resnet18.pth"
OUT = ROOT / "docs"


def main():
    if not CKPT.exists():
        sys.exit(f"{CKPT} not found. Run the notebook first.")
    OUT.mkdir(exist_ok=True)
    model, meta = load_model(CKPT, "cpu")
    if meta["arch"] != "resnet18":
        sys.exit("The browser demo expects the ResNet-18 checkpoint.")
    wrapped = ResNetWithCAM(model).eval()
    size = meta["image_size"]

    path = OUT / "model.onnx"
    torch.onnx.export(
        wrapped, (torch.randn(1, 3, size, size),), str(path),
        input_names=["input"], output_names=["logits", "cam"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}, "cam": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    (OUT / "model.json").write_text(json.dumps({
        "image_size": size, "threshold": round(meta["threshold"], 4),
        "mean": MEAN, "std": STD, "classes": ["NORMAL", "PNEUMONIA"],
    }, indent=2))

    import onnxruntime as ort
    sess = ort.InferenceSession(str(path))
    x = torch.randn(3, 3, size, size)
    with torch.no_grad():
        ref_logits, ref_cam = wrapped(x)
    got_logits, got_cam = sess.run(None, {"input": x.numpy()})
    diff = max(float(np.abs(ref_logits.numpy() - got_logits).max()),
               float(np.abs(ref_cam.numpy() - got_cam).max()))
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.1f} MB) and model.json")
    print(f"Max difference PyTorch vs ONNX: {diff:.2e}")
    if diff > 1e-3:
        sys.exit("Outputs differ too much; do not deploy this export.")


if __name__ == "__main__":
    main()
