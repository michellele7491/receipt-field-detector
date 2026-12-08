"""COCO receipt dataset and explicit review gate. Raw files are read-only."""

import hashlib
import json
import math
from pathlib import Path

LABELS = {1: "SELLER", 2: "ADDRESS", 3: "TIMESTAMP", 4: "TOTAL_COST"}
NAME_TO_LABEL = {v: k for k, v in LABELS.items()}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_annotations(data_root, split="train"):
    if split not in {"train", "val", "test"}:
        raise ValueError("Unknown split")
    return json.loads((Path(data_root) / f"{split}.json").read_text())


def read_manifest(path):
    rows = [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]
    if not rows or len({r["document_id"] for r in rows}) != len(rows):
        raise ValueError("Empty manifest or duplicate document IDs")
    hashes = [r["hash"] for r in rows if r["status"] == "include"]
    if len(hashes) != len(set(hashes)):
        raise ValueError("Duplicate image hashes in included samples")
    return rows


def verify_approval(manifest, data_root):
    approval = Path(str(manifest) + ".approval.json")
    if not approval.exists():
        raise ValueError(
            "Manifest not approved. Complete visual review, then run src.approve."
        )
    record = json.loads(approval.read_text())
    if record["manifest_sha256"] != sha256(manifest):
        raise ValueError("Manifest changed after approval")
    for split, digest in record["annotation_sha256"].items():
        if sha256(Path(data_root) / f"{split}.json") != digest:
            raise ValueError("Annotation changed after approval")
    return record


def xywh_to_xyxy(box):
    x, y, w, h = map(float, box)
    if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
        raise ValueError("Non-positive bounding box")
    return [x, y, x + w, y + h]


class ReceiptDataset:
    """Labels 1–4, background 0. Only included parent documents are loaded."""

    def __init__(self, data_root, manifest, split, brightness=0.0, limit=None):
        from collections import defaultdict

        self.root = Path(data_root)
        self.split = split
        self.brightness = brightness
        if not 0 <= brightness <= 0.5:
            raise ValueError("brightness must be in [0, 0.5]")
        ds = load_annotations(self.root, split)
        category_names = {c["id"]: c["name"] for c in ds["categories"]}
        if set(category_names.values()) != set(NAME_TO_LABEL):
            raise ValueError("Unexpected category schema")
        self.category_map = {
            cid: NAME_TO_LABEL[name] for cid, name in category_names.items()
        }
        images = {im["id"]: im for im in ds["images"]}
        self.anns = defaultdict(list)
        for a in ds["annotations"]:
            self.anns[a["image_id"]].append(a)
        self.rows = [
            r
            for r in read_manifest(manifest)
            if r["split"] == split and r["status"] == "include"
        ]
        if limit is not None:
            self.rows = self.rows[:limit]
        if not self.rows:
            raise ValueError(f"No included samples for {split}")
        for r in self.rows:
            path = (self.root / r["raw_path"]).resolve()
            if self.root.resolve() not in path.parents:
                raise ValueError("Image path outside data root")
            im = images[r["image_id"]]
            if r["raw_path"] != f"{split}/{im['file_name']}":
                raise ValueError("Manifest and annotation image path differ")
            if sha256(path) != r["hash"]:
                raise ValueError(f"Image changed: {r['document_id']}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import random
        import torch
        from PIL import Image, ImageEnhance
        from torchvision.transforms.functional import pil_to_tensor

        r = self.rows[index]
        with Image.open(self.root / r["raw_path"]) as source:
            image = source.convert("RGB")
        if image.size != (r["width"], r["height"]):
            raise ValueError("Actual dimensions do not match manifest")
        if self.brightness:
            image = ImageEnhance.Brightness(image).enhance(
                random.uniform(1 - self.brightness, 1 + self.brightness)
            )
        annotations = self.anns[r["image_id"]]
        boxes = torch.tensor(
            [xywh_to_xyxy(a["bbox"]) for a in annotations], dtype=torch.float32
        ).reshape(-1, 4)
        if boxes.numel() and (
            bool((boxes[:, :2] < 0).any())
            or bool((boxes[:, 2] > image.width).any())
            or bool((boxes[:, 3] > image.height).any())
        ):
            raise ValueError("Box outside image; audit before training")
        labels = torch.tensor(
            [self.category_map[a["category_id"]] for a in annotations],
            dtype=torch.int64,
        )
        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([index]),
            "area": (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]),
            "iscrowd": torch.tensor(
                [a.get("iscrowd", 0) for a in annotations], dtype=torch.int64
            ),
        }
        return pil_to_tensor(image).float() / 255, target


def collate(batch):
    return tuple(zip(*batch))
