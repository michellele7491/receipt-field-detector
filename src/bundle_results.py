"""Package review evidence without raw images, predictions or model weights."""
import argparse
import json
import zipfile
from pathlib import Path


def bundle(run_dir, destination):
    root, dest = Path(run_dir).resolve(), Path(destination).resolve()
    names = {"config.json", "environment.txt", "provenance.json", "history.jsonl", "console.log", "subset.json", "diagnostic_summary.json",
             "checkpoint_check.json", "resume_check.json", "trainable_parameters.json", "loss_curve.png"}
    selected = [p for p in root.iterdir() if p.is_file() and p.name in names]
    selected += list(root.glob("subset_step_*/metrics.json"))
    selected += list(root.glob("subset_step_*/errors.json"))
    selected += list(root.glob("overlays/*.jpg"))
    selected += list(root.glob("val_epoch_*/metrics.json"))
    selected += list(root.glob("val_epoch_*/errors.json"))
    selected += [p for p in (root / "sessions").rglob("*") if p.is_file() and p.suffix in {".py", ".json", ".txt"}]
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(dest.suffix + ".tmp")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(selected):
            z.write(p, root.name + "/" + p.relative_to(root).as_posix())
        z.writestr(root.name + "/BUNDLE_INFO.json", json.dumps({
            "excluded": ["checkpoints", "raw images", "predictions.json"],
            "note": "Epoch numbers are zero-based; diagnostic steps are one-based. May include receipt overlays for private review. A bundle is not proof of run completion."
        }, indent=2))
    temp.replace(dest)
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    print(bundle(args.run_dir, args.output))
