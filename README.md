# CellTracking

Cell segmentation + tracking on the [Cell Tracking Challenge](http://celltrackingchallenge.net/) datasets.

## Setup

1. Install [uv](https://docs.astral.sh/uv/) if you don't have it.

2. Clone the repo and install dependencies:

   ```
   git clone https://github.com/pickleprat/celltracking.git
   cd celltracking
   uv sync
   ```

   This installs PyTorch with CUDA 12.8 support. If you don't have an NVIDIA
   GPU, `torch.cuda.is_available()` will just be `False` and everything still
   runs on CPU.

3. Download the dataset:

   ```
   uv run download
   ```

   This fetches the `train/` and `test/` archives from this repo's
   [`dataset-v1`](https://github.com/pickleprat/celltracking/releases/tag/dataset-v1)
   release and extracts them at the repo root. The data isn't committed to
   git, so this step is required before running anything that reads from
   `train/`/`test/`.

## Project layout

- `src/celltracking/` — the installable package (`download`, the dataset
  release script).
- `pratyush/`, `jeel/` — per-person model/pipeline code.
- `docs/` — `requirements.md` (confirmed facts about the dataset format) and
  `decisions.md` (the modeling approach).
- `pratyush/experiments/visualize.py` — generates a local HTML report
  visually verifying the dataset's label/id semantics; run it and open
  `pratyush/experiments/output/index.html` in a browser.

## Dataset format

See [`docs/requirements.md`](docs/requirements.md) for what's actually in
`train/`/`test/` (folder meanings, id semantics, known pitfalls) — verified
directly against the files, not assumed from the format's general reputation.
