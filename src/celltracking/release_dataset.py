"""
Maintainer-only: packages train/ and test/ into per-(split, cell_type, movie)
zip archives for upload as GitHub release assets. Not run by people cloning
the repo -- see src/celltracking/scripts/download.py for that side.

Each archive's internal paths already start with "train/..." or "test/...",
so extracting one directly at the repo root reproduces the original layout.

Run: python src/celltracking/release_dataset.py
Output: dist/dataset/<split>-<cell_type>-<movie>.zip
"""

import os
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.join(ROOT, "dist", "dataset")
CELL_TYPES = [
    "BF-C2DL-HSC", "BF-C2DL-MuSC", "DIC-C2DH-HeLa", "Fluo-C2DL-Huh7",
    "Fluo-C2DL-MSC", "Fluo-N2DH-GOWT1", "Fluo-N2DH-SIM+", "Fluo-N2DL-HeLa",
    "PhC-C2DH-U373", "PhC-C2DL-PSC",
]
MOVIES = ["01", "02"]


def movie_subdirs(split: str, cell_type: str, movie: str) -> list[str]:
    """All dirs belonging to one movie: the raw folder, plus _GT/_ST/_ERR_SEG
    siblings for train (test has no ground truth)."""
    base = os.path.join(ROOT, split, cell_type)
    suffixes = [""] if split == "test" else ["", "_GT", "_ST", "_ERR_SEG"]
    return [
        os.path.join(base, f"{movie}{suffix}")
        for suffix in suffixes
        if os.path.isdir(os.path.join(base, f"{movie}{suffix}"))
    ]


def archive_one(split: str, cell_type: str, movie: str) -> str | None:
    dirs = movie_subdirs(split, cell_type, movie)
    if not dirs:
        return None

    name = f"{split}-{cell_type}-{movie}.zip"
    out_path = os.path.join(OUT_DIR, name)

    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for d in dirs:
            for dirpath, _, filenames in os.walk(d):
                for fn in filenames:
                    full = os.path.join(dirpath, fn)
                    arcname = os.path.relpath(full, ROOT)
                    zf.write(full, arcname)

    return out_path


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for split in ["train", "test"]:
        for cell_type in CELL_TYPES:
            for movie in MOVIES:
                out_path = archive_one(split, cell_type, movie)
                if out_path:
                    size_mb = os.path.getsize(out_path) / 1e6
                    print(f"{os.path.basename(out_path):40s} {size_mb:8.1f} MB")


if __name__ == "__main__":
    main()
