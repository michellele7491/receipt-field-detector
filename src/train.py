"""Train a single Faster R-CNN baseline. Smoke runs are explicitly non-benchmark."""

import argparse
import json
import random
import subprocess
import sys
import time
import shutil
from pathlib import Path
import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader
from .data import ReceiptDataset, collate, sha256, verify_approval
from .model import build_model
from .evaluate import evaluate
from .training import learning_rate, rng_state, restore_training, optimizer_step


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.0025)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-size", type=int, default=640)
    p.add_argument("--max-size", type=int, default=1024)
    p.add_argument("--brightness", type=float, default=0.0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--resume")
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--milestones", type=int, nargs='+', default=[8, 11])
    p.add_argument("--clip-norm", type=float, default=1.0)
    p.add_argument("--stop-after-epoch", type=int, help="Stop at this completed epoch without changing the budget")
    a = p.parse_args()
    if (
        a.epochs < 1
        or a.batch_size < 1
        or a.min_size < 32
        or a.max_size < a.min_size
        or a.lr <= 0 or a.warmup_steps < 0 or a.clip_norm <= 0
        or any(m < 1 for m in a.milestones)
    ):
        p.error("Invalid training dimensions/budget")
    if not a.smoke:
        verify_approval(a.manifest, a.data_root)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    out = Path(a.output)
    if out.exists() and any(out.iterdir()) and not a.resume:
        p.error("Output is not empty; new run directory required")
    out.mkdir(parents=True, exist_ok=True)
    cfg = vars(a).copy()
    cfg.pop("resume")
    cfg.pop("stop_after_epoch")
    train = ReceiptDataset(
        a.data_root, a.manifest, "train", a.brightness, limit=2 if a.smoke else None
    )
    val = ReceiptDataset(a.data_root, a.manifest, "val") if not a.smoke else None
    loader = DataLoader(
        train, batch_size=a.batch_size, shuffle=True, num_workers=0, collate_fn=collate
    )
    model = build_model(
        a.min_size, a.max_size, pretrained=not a.no_pretrained and not a.resume
    ).to(a.device)
    checkpoint = None
    if a.resume:
        checkpoint = torch.load(a.resume, map_location="cpu", weights_only=True)
        if checkpoint.get('training_recipe') != 'baseline_v2':
            raise ValueError('Only baseline_v2 checkpoints can resume; diagnostics cannot')
        if Path(a.resume).resolve() != (out / 'last.pt').resolve():
            raise ValueError('Resume from last.pt in the same run directory')
    trainable_names = [n for n, v in model.named_parameters() if v.requires_grad]
    code_hashes = {f.name: sha256(f) for f in Path(__file__).parent.glob("*.py")}
    if checkpoint is not None and checkpoint.get("code_sha256") != code_hashes:
        raise ValueError("Code changed; resume requires the original source version")
    optimizer = torch.optim.SGD(
        [v for v in model.parameters() if v.requires_grad],
        lr=a.lr,
        momentum=0.9,
        weight_decay=0.0005,
    )
    runtime = {"torch": str(torch.__version__), "torchvision": str(torchvision.__version__)}
    global_step = 0
    annotation_hashes = {
        s: sha256(Path(a.data_root) / f"{s}.json") for s in ("train", "val", "test")
    }
    start = 0
    best = -1.0
    if a.resume:
        if checkpoint.get("runtime") != runtime:
            raise ValueError("PyTorch/TorchVision version changed; restore the original runtime")
        if checkpoint["manifest_sha256"] != sha256(a.manifest):
            raise ValueError("Manifest changed")
        if checkpoint.get("annotation_sha256") != annotation_hashes:
            raise ValueError("Annotations changed or checkpoint lacks provenance")
        old = checkpoint["config"]
        for key in (
            "seed",
            "batch_size",
            "lr",
            "min_size",
            "max_size",
            "brightness",
            "smoke",
            "no_pretrained", "epochs", "warmup_steps", "milestones", "clip_norm", "device",
        ):
            if old[key] != cfg[key]:
                raise ValueError(f"Resume config changed: {key}")
        restore_training(model, optimizer, checkpoint, a.device)
        global_step = checkpoint['global_step']
        start = checkpoint['epoch'] + 1
        best = checkpoint['best_map']
        if start >= a.epochs:
            raise ValueError("No remaining epochs; increase --epochs")
    if checkpoint is not None:
        # Restore the committed epoch history if interruption occurred between writes.
        committed = checkpoint["history"]
        (out / "history.jsonl").write_text("".join(json.dumps(x) + "\n" for x in committed))
    else:
        committed = []
    session = out / "sessions" / f"{time.time_ns()}"
    session.mkdir(parents=True)
    (session / "config.json").write_text(json.dumps(cfg, indent=2))
    (session / "environment.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    )
    provenance = {
        "manifest_sha256": sha256(a.manifest),
        "annotation_sha256": {
            s: sha256(Path(a.data_root) / f"{s}.json") for s in ("train", "val", "test")
        },
        "device": a.device,
        "torch": str(torch.__version__),
        "code_sha256": {
            str(f.name): sha256(f) for f in Path(__file__).parent.glob("*.py")
        },
    }
    (session / "provenance.json").write_text(json.dumps(provenance, indent=2))
    for name in ("config.json", "environment.txt", "provenance.json"):
        if not (out / name).exists():
            shutil.copy2(session / name, out / name)
    source = session / "source"
    source.mkdir()
    for f in Path(__file__).parent.glob("*.py"):
        shutil.copy2(f, source / f.name)
    for epoch in range(start, min(a.epochs, start + 1) if a.smoke else a.epochs):
        epoch_started = time.perf_counter()
        lr_first = learning_rate(a.lr, global_step, epoch, a.warmup_steps, a.milestones)
        grad_sum = 0.0
        component_sums = {}
        if a.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        model.train()
        loss_sum = 0.0
        batches = 0
        for images, targets in loader:
            images = [x.to(a.device) for x in images]
            targets = [{k: v.to(a.device) for k, v in t.items()} for t in targets]
            current_lr = learning_rate(a.lr, global_step, epoch, a.warmup_steps, a.milestones)
            loss_value, components, norm = optimizer_step(model, optimizer, images, targets, current_lr, a.clip_norm)
            global_step += 1
            grad_sum += norm
            for name, value in components.items():
                component_sums[name] = component_sums.get(name, 0.0) + value
            loss_sum += loss_value
            if (batches + 1) % 50 == 0:
                print(json.dumps({'epoch': epoch, 'batch': batches + 1, 'global_step': global_step,
                                  'loss': loss_value, 'lr': current_lr}), flush=True)
            batches += 1
            if a.smoke:
                break
        metrics = (
            evaluate(model, val, a.device, out / f"val_epoch_{epoch:03}")
            if val is not None
            else None
        )
        current = metrics["map_50_95"] if metrics else -1.0
        improved = metrics is not None and current > best
        best = max(best, current)
        log = {
            "epoch": epoch, "train_loss": loss_sum / batches,
            "loss_components": {k: v / batches for k, v in component_sums.items()},
            "lr": current_lr, "lr_first": lr_first, "global_step": global_step,
            "grad_norm_mean_before_clip": grad_sum / batches, "val": metrics, "smoke": a.smoke,
            "epoch_seconds": time.perf_counter() - epoch_started,
            "peak_gpu_bytes": torch.cuda.max_memory_allocated() if a.device.startswith("cuda") else None,
        }
        committed.append(log)
        state = {
            "history": committed,
            "trainable_parameters": trainable_names,
            "code_sha256": code_hashes,
            "schema_version": 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "training_recipe": "baseline_v2",
            "runtime": runtime,
            "global_step": global_step,
            "rng": rng_state(),
            "annotation_sha256": annotation_hashes,
            "epoch": epoch,
            "best_map": best,
            "config": cfg,
            "smoke": a.smoke,
            "manifest_sha256": sha256(a.manifest),
        }
        # Commit best first, then last. Resume always starts after last's epoch.
        if improved:
            torch.save(state, out / "best.tmp")
            (out / "best.tmp").replace(out / "best.pt")
        torch.save(state, out / "last.tmp")
        (out / "last.tmp").replace(out / "last.pt")
        history_tmp = out / "history.tmp"
        history_tmp.write_text("".join(json.dumps(x) + "\n" for x in committed))
        history_tmp.replace(out / "history.jsonl")
        from .bundle_results import bundle
        bundle(out, out / "review_bundle.zip")
        print(json.dumps(log), flush=True)
        if a.stop_after_epoch and epoch + 1 >= a.stop_after_epoch:
            break


if __name__ == "__main__":
    main()
