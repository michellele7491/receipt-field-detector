"""Explicit promotion of a reviewed candidate manifest; never runs training."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from .data import read_manifest, sha256


def approve(manifest, reviews, data_root, reviewer, accept_exclusions):
    if not reviewer.strip() or not accept_exclusions:
        raise ValueError(
            "Reviewer name and explicit acceptance of excluded/quarantined data required"
        )
    rows = read_manifest(manifest)
    review = json.loads(Path(reviews).read_text())
    ids = [r["document_id"] for r in review]
    by_id = {r["document_id"]: r for r in rows}
    if len(ids) < 30 or len(set(ids)) != len(ids):
        raise ValueError("At least 30 distinct visual reviews required")
    for r in review:
        original = by_id.get(r["document_id"])
        if original is None or original["split"] not in {"train", "val"}:
            raise ValueError("Review must concern train/val documents")
        if r["status"] not in {"pass", "fail"}:
            raise ValueError("Visual review still pending")
        if r["status"] == "fail" and (
            original["status"] == "include" or not r.get("notes", "").strip()
        ):
            raise ValueError(
                "Failed sample needs notes and quarantine; rerun notebook manifest cell"
            )
    record = {
        "reviewer": reviewer,
        "approved_at": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": sha256(manifest),
        "review_sha256": sha256(reviews),
        "annotation_sha256": {
            s: sha256(Path(data_root) / f"{s}.json") for s in ("train", "val", "test")
        },
        "protocol": "internal_filtered_v1",
        "exclusions_accepted": True,
    }
    output = Path(str(manifest) + ".approval.json")
    output.write_text(json.dumps(record, indent=2))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--reviews", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--reviewer", required=True)
    p.add_argument("--accept-exclusions", action="store_true")
    a = p.parse_args()
    print(approve(a.manifest, a.reviews, a.data_root, a.reviewer, a.accept_exclusions))


if __name__ == "__main__":
    main()
