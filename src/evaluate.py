"""COCO bbox metrics plus explicit greedy matching error records."""

import argparse
import json
from pathlib import Path
from .data import ReceiptDataset, LABELS, verify_approval, sha256


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union else 0.0


def match_errors(records, score=0.5, overlap=0.5):
    totals = {
        name: {"tp": 0, "fp": 0, "fn": 0, "support": 0} for name in LABELS.values()
    }
    errors = []
    for r in records:
        for label, name in LABELS.items():
            # Crowd boxes are excluded from this diagnostic; COCO handles them separately.
            gt = [
                b
                for b, l, c in zip(
                    r["target"]["boxes"], r["target"]["labels"], r["target"]["iscrowd"]
                )
                if l == label and not c
            ]
            pred = sorted(
                [
                    (s, b)
                    for s, b, l in zip(
                        r["prediction"]["scores"],
                        r["prediction"]["boxes"],
                        r["prediction"]["labels"],
                    )
                    if l == label and s >= score
                ],
                reverse=True,
            )
            used = set()
            t = totals[name]
            t["support"] += len(gt)
            for confidence, box in pred:
                candidates = [
                    (iou(box, g), j) for j, g in enumerate(gt) if j not in used
                ]
                best = max(candidates, default=(0, -1))
                if best[0] >= overlap:
                    used.add(best[1])
                    t["tp"] += 1
                else:
                    t["fp"] += 1
                    errors.append(
                        {
                            "document_id": r["document_id"],
                            "field": name,
                            "kind": "fp",
                            "box": box,
                            "score": confidence,
                        }
                    )
            for j, g in enumerate(gt):
                if j not in used:
                    t["fn"] += 1
                    errors.append(
                        {
                            "document_id": r["document_id"],
                            "field": name,
                            "kind": "fn",
                            "box": g,
                        }
                    )
    for t in totals.values():
        t["recall"] = t["tp"] / t["support"] if t["support"] else None
    return totals, errors


def coco_metrics(records):
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO()
    annotations = []
    detections = []
    for i, r in enumerate(records):
        for b, l, c in zip(
            r["target"]["boxes"], r["target"]["labels"], r["target"]["iscrowd"]
        ):
            x, y, x2, y2 = b
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": i,
                    "category_id": l,
                    "bbox": [x, y, x2 - x, y2 - y],
                    "area": (x2 - x) * (y2 - y),
                    "iscrowd": c,
                }
            )
        for b, l, s in zip(
            r["prediction"]["boxes"],
            r["prediction"]["labels"],
            r["prediction"]["scores"],
        ):
            x, y, x2, y2 = b
            detections.append(
                {
                    "image_id": i,
                    "category_id": l,
                    "bbox": [x, y, x2 - x, y2 - y],
                    "score": s,
                }
            )
    gt.dataset = {
        "info": {},
        "images": [{"id": i} for i in range(len(records))],
        "annotations": annotations,
        "categories": [{"id": k, "name": v} for k, v in LABELS.items()],
    }
    gt.createIndex()
    if detections:
        dt = gt.loadRes(detections)
    else:
        dt = COCO()
        dt.dataset = {**gt.dataset, "annotations": []}
        dt.createIndex()
    evaluator = COCOeval(gt, dt, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    precision = evaluator.eval['precision']  # IoU, recall, class, area, maxDets
    per_class = {}
    for k, category in enumerate(evaluator.params.catIds):
        values = precision[:, :, k, 0, -1]
        at50 = precision[0, :, k, 0, -1]
        per_class[LABELS[category]] = {
            'ap_50_95': float(values[values >= 0].mean()) if (values >= 0).any() else None,
            'ap_50': float(at50[at50 >= 0].mean()) if (at50 >= 0).any() else None,
        }
    return {
        "per_class_ap": per_class,
        "map_50_95": float(evaluator.stats[0]),
        "map_50": float(evaluator.stats[1]),
        "max_detections": 100,
    }


def evaluate(model, dataset, device, output=None, score=0.5):
    import torch

    records = []
    model.eval()
    with torch.inference_mode():
        for index in range(len(dataset)):
            image, target = dataset[index]
            prediction = model([image.to(device)])[0]
            records.append(
                {
                    "document_id": dataset.rows[index]["document_id"],
                    "target": {
                        k: target[k].tolist() for k in ("boxes", "labels", "iscrowd")
                    },
                    "prediction": {
                        k: prediction[k].cpu().tolist()
                        for k in ("boxes", "labels", "scores")
                    },
                }
            )
    metrics = coco_metrics(records)
    metrics["per_field"], errors = match_errors(records, score)
    metrics.update(
        {
            "documents": len(records),
            "diagnostic_score_threshold": score,
            "diagnostic_iou": 0.5,
        }
    )
    if output:
        out = Path(output)
        out.mkdir(parents=True, exist_ok=True)
        for name, value in [
            ("metrics", metrics),
            ("predictions", records),
            ("errors", errors),
        ]:
            (out / f"{name}.json").write_text(json.dumps(value, indent=2))
    return metrics


def main():
    from .model import load_checkpoint

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--final-test", action="store_true")
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--score", type=float, default=0.5)
    a = p.parse_args()
    if not 0 <= a.score <= 1:
        p.error("score must be in [0,1]")
    if a.split == "test" and not a.final_test:
        p.error("Use --final-test only after freezing all choices")
    if Path(a.output).exists():
        p.error("Output already exists; choose a new evaluation directory")
    approval = verify_approval(a.manifest, a.data_root)
    model, ckpt = load_checkpoint(a.checkpoint, a.device)
    if ckpt["manifest_sha256"] != sha256(a.manifest):
        raise ValueError("Checkpoint trained on a different manifest")
    if ckpt.get("annotation_sha256") != approval["annotation_sha256"]:
        raise ValueError("Checkpoint annotation version differs")
    ds = ReceiptDataset(a.data_root, a.manifest, a.split)
    metrics = evaluate(model, ds, a.device, a.output, a.score)
    (Path(a.output) / "provenance.json").write_text(
        json.dumps(
            {
                "checkpoint_sha256": sha256(a.checkpoint),
                "manifest_sha256": sha256(a.manifest),
                "split": a.split,
            },
            indent=2,
        )
    )
    print(metrics)


if __name__ == "__main__":
    main()
