"""Export fixed-size, batch-one ONNX and compare CPU outputs/latency on the same input.

TorchVision detection uses the legacy exporter here deliberately; versions are pinned.
No accuracy/speed claim is made until this command succeeds on a real checkpoint.
"""

import argparse
import json
import platform
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms.functional import pil_to_tensor
from .model import load_checkpoint
from .data import sha256


class ExportWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        result = self.model([images[0]])[0]
        return result["boxes"], result["labels"], result["scores"]


def measure(fn, repeats):
    for _ in range(3):
        fn()
    values = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        values.append((time.perf_counter() - start) * 1000)
    return {
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "repeats": repeats,
        "warmup": 3,
    }


def compare_outputs(reference, actual):
    # Detection ordering can change; match within each class by maximum IoU.
    from .evaluate import iou

    rb, rl, rs = reference
    ab, al, ass = actual
    if len(rb) == 0 and len(ab) == 0:
        return {
            "passed": False,
            "reason": "Both outputs empty; parity inconclusive. Choose another image/checkpoint.",
        }
    if len(rb) != len(ab):
        return {"passed": False, "reason": "Different detection counts"}
    used = set()
    box_error = score_error = 0.0
    for box, label, score in zip(rb, rl, rs):
        candidates = [
            (iou(box, b), j)
            for j, b in enumerate(ab)
            if j not in used and al[j] == label
        ]
        if not candidates:
            return {"passed": False, "reason": "Missing matching class"}
        overlap, j = max(candidates)
        used.add(j)
        box_error = max(box_error, float(np.max(np.abs(box - ab[j]))))
        score_error = max(score_error, float(abs(score - ass[j])))
    return {
        "passed": box_error <= 0.1 and score_error <= 0.001,
        "max_box_error_pixels": box_error,
        "max_score_error": score_error,
        "tolerances": {"box_pixels": 0.1, "score": 0.001},
    }


def main():
    import onnx
    import onnxruntime as ort

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--height", type=int, default=640)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--allow-smoke", action="store_true")
    a = p.parse_args()
    if min(a.height, a.width) < 32 or a.repeats < 1:
        p.error("Invalid shape/repeat count")
    out = Path(a.output)
    if out.exists():
        p.error("Output must be a new directory")
    out.mkdir(parents=True)
    torch.set_num_threads(1)
    checkpoint_hash = sha256(a.checkpoint)
    model, checkpoint = load_checkpoint(a.checkpoint, "cpu", a.allow_smoke)
    if sha256(a.checkpoint) != checkpoint_hash:
        raise ValueError("Checkpoint changed while loading")
    wrapper = ExportWrapper(model).eval()
    with Image.open(a.image) as im:
        image = ImageOps.exif_transpose(im).convert("RGB").resize((a.width, a.height))
    tensor = pil_to_tensor(image).float().div(255).unsqueeze(0)
    path = out / "detector.onnx"
    with torch.inference_mode():
        reference = tuple(x.numpy() for x in wrapper(tensor))
        torch.onnx.export(
            wrapper,
            tensor,
            str(path),
            input_names=["images"],
            output_names=["boxes", "labels", "scores"],
            opset_version=17,
            dynamo=False,
            dynamic_axes={
                "boxes": {0: "detections"},
                "labels": {0: "detections"},
                "scores": {0: "detections"},
            },
        )
        onnx.checker.check_model(str(path))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        array = tensor.numpy()
        actual = session.run(None, {"images": array})
        parity = compare_outputs(reference, actual)
        result = {
            "checkpoint_sha256": checkpoint_hash,
            "smoke": checkpoint["smoke"],
            "onnx_sha256": sha256(path),
            "input_shape": list(tensor.shape),
            "input": "RGB float32 0..1; resize externally to fixed shape",
            "box_coordinates": "pixels of resized input, NOT original image",
            "scope": "one-image smoke parity, not dataset-wide quality validation",
            "parity": parity,
            "torch_detections": len(reference[0]),
            "onnx_detections": len(actual[0]),
            "platform": platform.platform(),
            "device": "cpu",
            "threads": 1,
            "torch_latency": measure(lambda: wrapper(tensor), a.repeats),
            "onnx_latency": measure(
                lambda: session.run(None, {"images": array}), a.repeats
            ),
        }
    (out / "export_report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if not parity["passed"]:
        raise RuntimeError("Parity failed. Do not deploy this export.")


if __name__ == "__main__":
    main()
