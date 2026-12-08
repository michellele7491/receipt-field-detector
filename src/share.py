"""Create an allowlisted source-only ZIP, clearing notebook outputs in the archive."""

import argparse
import json
import zipfile
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    out = Path(a.output)
    if out.exists():
        p.error("Refusing to overwrite existing archive")
    root = Path(__file__).resolve().parents[1]
    files = [
        root / x
        for x in (
            "README.md",
            "STATUS.md",
            "TRAINING_PLAN.md",
            "COLAB_OVERFIT.md",
            "COLAB_BASELINE.md",
            "requirements-eda.txt",
            "requirements.txt",
            ".gitignore",
            "app.py",
            "demo.html",
            "report.md",
            "slides.html",
            "data/README.md",
        )
    ]
    files += (
        list((root / "src").glob("*.py"))
        + list((root / "tests").glob("*.py"))
        + list((root / "notebooks").glob("*.ipynb"))
    )
    with zipfile.ZipFile(out, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(files):
            data = f.read_bytes()
            if f.suffix == ".ipynb":
                notebook = json.loads(data)
                for cell in notebook["cells"]:
                    if cell["cell_type"] == "code":
                        cell["outputs"] = []
                        cell["execution_count"] = None
                data = json.dumps(notebook, ensure_ascii=False, indent=2).encode()
            z.writestr("receipt-field-detector/" + f.relative_to(root).as_posix(), data)
        for folder in ("data/raw/", "data/manifests/", "outputs/"):
            z.writestr("receipt-field-detector/" + folder, "")
    print(out)


if __name__ == "__main__":
    main()
