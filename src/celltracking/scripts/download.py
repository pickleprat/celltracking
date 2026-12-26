"""
`uv run download` -- fetches the train/ and test/ dataset archives from this
repo's GitHub release and extracts them at the repo root, so cloning the repo
and running this command reproduces the exact same
train/<cell_type>/<movie>(_GT|_ST|_ERR_SEG)/... and test/<cell_type>/<movie>/
layout, without the data living in git history.

Counterpart to celltracking/release_dataset.py, which builds the archives
this downloads.
"""

import io
import json
import os
import urllib.request
import zipfile

REPO = "pickleprat/celltracking"
TAG = "dataset-v1"

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def _get_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "celltracking-downloader"})
    with urllib.request.urlopen(req) as resp:
        return json.load(resp)


def list_assets() -> list[dict]:
    release = _get_json(f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}")
    return [a for a in release["assets"] if a["name"].endswith(".zip")]


def download_and_extract(asset: dict) -> None:
    req = urllib.request.Request(asset["browser_download_url"], headers={"User-Agent": "celltracking-downloader"})
    with urllib.request.urlopen(req) as resp:
        data = resp.read()

    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(ROOT)


def main():
    assets = list_assets()
    print(f"found {len(assets)} archives in {REPO}@{TAG}")

    for i, asset in enumerate(assets, start=1):
        print(f"[{i}/{len(assets)}] {asset['name']} ({asset['size'] / 1e6:.1f} MB)")
        download_and_extract(asset)

    print("done")


if __name__ == "__main__":
    main()
