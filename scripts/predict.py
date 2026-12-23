"""Classify one MRI slice with a saved ASRE-Net V2 checkpoint (research use only - not a medical device).

Usage:
    python scripts/predict.py --checkpoint results/checkpoints/asre_net_v2_full_seed11.pt --image path/to/slice.jpg
Preprocessing is identical to training: grayscale -> resize to 128x128 (bilinear) -> scale to [0,1] -> (x-0.5)/0.5.
"""
import argparse, dataclasses, sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asre_net_v2 import ASRENetV2, Cfg  # noqa: E402


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    valid = {f.name for f in dataclasses.fields(Cfg)}
    raw = {k: v for k, v in ck["cfg"].items() if k in valid}
    raw["scales"] = tuple(raw["scales"])
    cfg = Cfg(**raw)
    model = ASRENetV2(len(ck["classes"]), cfg).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    return model, ck["classes"], cfg.image_size


@torch.no_grad()
def predict(model, image_path, size, device="cpu"):
    img = Image.open(image_path).convert("RGB").convert("L").resize((size, size), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)[None, None]
    x = (x - 0.5) / 0.5
    return torch.softmax(model(x.to(device))["logits"], dim=1)[0].cpu().numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True); ap.add_argument("--image", required=True); ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    model, classes, size = load_model(a.checkpoint, a.device)
    for c, p in sorted(zip(classes, predict(model, a.image, size, a.device)), key=lambda t: -t[1]):
        print(f"{c:12s} {p:.3f}")
    print("\nResearch code only: not validated for clinical use. See README for the model's known failure modes.")
