"""Inference contract shared by CLI and API. Coordinates refer to oriented RGB input."""

import argparse
import json
import time
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
from .data import LABELS, sha256


class Predictor:
    def __init__(self, checkpoint, device="cpu", allow_smoke=False):
        from .model import load_checkpoint

        digest = sha256(checkpoint)
        self.model, self.checkpoint = load_checkpoint(checkpoint, device, allow_smoke)
        self.device = device
        if sha256(checkpoint) != digest:
            raise ValueError("Checkpoint changed while loading")
        self.version = digest[:12]

    def predict(self, image, score=0.5):
        import torch
        from torchvision.transforms.functional import pil_to_tensor

        if not 0 <= score <= 1:
            raise ValueError("score must be in [0,1]")
        image = ImageOps.exif_transpose(image).convert("RGB")
        tensor = pil_to_tensor(image).float().div(255).to(self.device)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            result = self.model([tensor])[0]
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        detections = [
            {
                "label": LABELS[int(l)],
                "score": float(s),
                "bbox_xyxy": [float(v) for v in b],
            }
            for b, l, s in zip(
                result["boxes"].cpu(), result["labels"].cpu(), result["scores"].cpu()
            )
            if float(s) >= score
        ]
        return {
            "model_version": self.version,
            "image_size": {"width": image.width, "height": image.height},
            "coordinate_space": "exif_oriented_rgb_pixels",
            "detections": detections,
            "inference_ms": (time.perf_counter() - start) * 1000,
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--score", type=float, default=0.5)
    a = p.parse_args()
    out = Path(a.output)
    if out.exists():
        p.error("Choose a new output folder")
    out.mkdir(parents=True)
    with Image.open(a.image) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    result = Predictor(a.checkpoint, a.device).predict(image, a.score)
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    for i, d in enumerate(result["detections"]):
        box = d["bbox_xyxy"]
        draw.rectangle(box, outline="red", width=3)
        draw.text(box[:2], d["label"], fill="red")
        image.crop(tuple(box)).save(out / f"crop_{i:03}.png")
    overlay.save(out / "overlay.png")
    (out / "prediction.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
