from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


REQUIRED = ["readme.md", "report.pdf", "train1.py", "test1.py", "train2.py", "test2.py"]
OPTIONAL = [
    "common.py",
    "features.py",
    "deep_utils.py",
    "requirements.txt",
    "make_report.py",
    "package_submission.py",
    "experiments.md",
    "models",
    "results",
]


def add_path(zf: zipfile.ZipFile, path: Path) -> None:
    if not path.exists():
        return
    if path.is_dir():
        for child in sorted(path.rglob("*")):
            if child.is_file():
                zf.write(child, child.as_posix())
    else:
        zf.write(path, path.as_posix())


def main() -> None:
    parser = argparse.ArgumentParser(description="Create student-id zip without packing the dataset.")
    parser.add_argument("student_id", help="Zip file name, for example 2026000000")
    args = parser.parse_args()

    missing = [p for p in REQUIRED if not Path(p).exists()]
    if missing:
        raise SystemExit("Missing required files before packaging: " + ", ".join(missing))

    zip_path = Path(f"{args.student_id}.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in REQUIRED + OPTIONAL:
            add_path(zf, Path(item))
    print(f"Wrote {zip_path}")


if __name__ == "__main__":
    main()
