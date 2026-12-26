# CellTracking — Data Requirements (Requirement-Gathering Phase)

This is a record of what was confirmed about the dataset before any modeling
decision was finalized. Everything below was verified directly against the
`.tif` files and `man_track.txt` in this repo (pixel values, label ids, shapes,
frame coverage) — not recalled from general knowledge of the format. A
separate "finalizing the decision" pass follows this document.

## 1. Dataset shape

This is the Cell Tracking Challenge (CTC) format. `train/` and `test/` each
hold 9 cell types, each with two independent movies, `01` and `02`.

`BF-C2DL-HSC, BF-C2DL-MuSC, DIC-C2DH-HeLa, Fluo-C2DL-Huh7, Fluo-C2DL-MSC,
Fluo-N2DH-GOWT1, Fluo-N2DH-SIM+, Fluo-N2DL-HeLa, PhC-C2DH-U373, PhC-C2DL-PSC`

Raw frame size and bit depth are **not uniform across cell types**:

| cell type | mode | size |
|---|---|---|
| BF-C2DL-HSC | 8-bit (`L`) | 1010×1010 |
| BF-C2DL-MuSC | 8-bit | 1070×1036 |
| DIC-C2DH-HeLa | 8-bit | 512×512 |
| Fluo-C2DL-Huh7 | 8-bit | 1024×1024 |
| **Fluo-C2DL-MSC** | **16-bit (`I;16`)** | 992×832 |
| Fluo-N2DH-GOWT1 | 8-bit | 1024×1024 |
| **Fluo-N2DH-SIM+** | **16-bit** | 628×690 |
| **Fluo-N2DL-HeLa** | **16-bit** | 1100×700 |
| PhC-C2DH-U373 | 8-bit | 696×520 |
| PhC-C2DL-PSC | 8-bit | 720×576 |

All SEG/TRA/ST/ERR_SEG mask `.tif`s are 16-bit (`I;16`) regardless of cell
type, holding small instance-label integers (e.g. `0,1,2,...,10`), never
0–255 intensity values.

## 2. Folder semantics (confirmed empirically)

- **`01/`** — raw frames, `t###.tif` (or `t####.tif` for the two `BF-*`
  datasets), every frame, grayscale intensity.

- **`01_GT/SEG/man_segNNN.tif`** — **sparse**: only a handful of frames are
  annotated (e.g. 9 of 84 for `DIC-C2DH-HeLa/01`: `002, 005, 021, 031, 033,
  034, 039, 054, 067`). Manually drawn, **full cell silhouettes**. Ids are
  renumbered `1..N` fresh **every single frame** — "cell 3" in frame 2 has no
  relationship to "cell 3" in frame 5, even if it's the same physical cell.

- **`01_GT/TRA/man_trackNNN.tif` + `man_track.txt`** — **dense** (every
  frame). Each id is a **small marker blob inside the cell, not a full
  silhouette** — confirmed on `DIC-C2DH-HeLa/01` frame 2: the marker for a
  given id is ~5% of the pixel count of that same cell's GT/SEG silhouette,
  and 100% of the marker's pixels fall inside that silhouette. Ids are
  **persistent** for the life of the track across the whole movie.

  `man_track.txt` columns: `cell_id, start_frame, end_frame, parent_id`.
  `parent_id = 0` means no parent (track starts fresh); a nonzero value means
  this row is a daughter cell born from a mitosis split of that parent track.

- **`01_ST/SEG/man_segNNN.tif`** ("silver truth") — dense (every frame),
  **full silhouette** like GT/SEG, but algorithm-generated — not
  pixel-identical to GT/SEG (foreground IoU **0.961** at the one frame
  checked, i.e. very close but not exact). Its label ids are **persistent
  and identical to GT/TRA's id set** — verified across 7 frames (0, 1, 2, 3,
  5, 10, 20 of `DIC-C2DH-HeLa/01`), not per-frame-reset like GT/SEG.

- **`01_ERR_SEG/maskNNN.tif`** — dense, foreground **pixel-identical to
  ST/SEG** (IoU **1.0** at the frame checked — literally the same cell
  shapes) but numbered per-frame-reset like GT/SEG rather than with
  persistent ids. Exact intended purpose is **unconfirmed** — no readme
  ships with the downloaded data, and this repo's own `README.md` is empty.
  Best working theory: the same underlying instance masks as ST, captured
  before (or without) the persistent-id assignment step.

## 3. Confirmed id-mapping example

`DIC-C2DH-HeLa/01`, frame 002 — TRA id → SEG id, found by majority vote of
which SEG label sits under each TRA marker:

`TRA 1→SEG 1, TRA 5→SEG 2, TRA 7→SEG 3, TRA 11→SEG 4, TRA 15→SEG 5,
TRA 19→SEG 6, TRA 23→SEG 7, TRA 27→SEG 8, TRA 32→SEG 9, TRA 34→SEG 10`

Same physical cells, two different numbering schemes — this is the concrete
proof that GT/SEG ids cannot be used as cross-frame identity, only TRA/ST ids
can.

## 4. Known pipeline issues found while reconstructing this understanding

Reference only — not fixed as part of this document, listed here so they
aren't lost before the next phase:

- `pratyush/pipeline/silver/segmentation.py`'s
  `Image.open(cell_image_path).convert("L")` clips a 16-bit raw frame to 255
  instead of rescaling it. Confirmed on `Fluo-N2DL-HeLa/01/t000.tif` (native
  range 32995–34996 → **100% of pixels become 255**, i.e. the entire image
  goes blank white). This affects all 3 of the sixteen-bit datasets listed in
  §1.
- `pratyush/pipeline/silver/transformations.py`'s `v2.Compose`
  (`ElasticTransform`, `RandomAffine`, `ColorJitter`, `RandomRotation`,
  `ToDtype(torch.float32, scale=True)`) runs identically on the mask and the
  image, because neither is wrapped as a `tv_tensors.Mask`/`Image` — `v2` has
  no way to tell them apart. Confirmed via the notebook's own output: the
  mask tensor ends up as floats like `0.43`–`0.52` instead of discrete
  instance labels, meaning `ColorJitter` and interpolation are corrupting
  label identity instead of being skipped for the mask.
- Raw frame size/bit-depth varies a lot across cell types (table in §1) — if
  training batches mix cell types, an explicit resize/crop step is required
  (DataLoader cannot batch mismatched tensor shapes).
- GT/SEG ids are not usable as cross-frame identity (only TRA/ST ids are) —
  see §3.

## 5. Open questions for the "finalizing the decision" phase

Listed here, not answered yet:

- Train on a single cell type first, or mix several from the start (given the
  size/bit-depth spread in §1)?
- Segmentation target: binarize masks (matches the current
  `SegmentationHead(out_channels=1)` + `BCEWithLogitsLoss` path in
  `pratyush/models/segmentation/unet/head.py`) vs. the 3-channel
  interior/boundary/background variant that head's own docstring already
  anticipates?
- How should identity/tracking be supervised — learn directly from TRA
  markers, or a separate association step (e.g. IoU-based matching across
  frames) using TRA/ST as the target?
- Fix the 16-bit image-loading bug and the mask-aware augmentation bug before
  or as part of the next phase?
- What is ERR_SEG actually for, if anything (train/eval augmentation,
  robustness testing, or simply unused)?
- Target resize/crop resolution if training mixes cell types.

## 6. Required visual verification before trusting §2

Before acting on anything above, open
`pratyush/experiments/output/index.html` in a browser and actually look at
the images — this document is a summary, the HTML report is the evidence.
Regenerate it any time with `python pratyush/experiments/visualize.py`
(edit `CELL_TYPE` / `MOVIE` / `SEG_FRAME` / `SERIES_FRAMES` at the top of
`pratyush/experiments/visualize.py` to explore a different dataset/frame).

What to look for, part by part:

- **Part 0a–0d** — the *raw, uncolored* `man_segNNN.tif` / `man_trackNNN.tif`
  files (contrast-stretched, no ids drawn) sit next to the colored+labeled
  version of the same file. This proves the shapes and ids described above
  are really in the files, not invented for this document.
- **Part A** — GT/SEG vs GT/TRA on the same frame: see the TRA markers
  sitting inside, and visibly much smaller than, the SEG silhouettes.
- **Part B** — the GT/TRA series across 7 consecutive frames: see the same
  color/id persist frame to frame.
- **Part C** — ST/SEG vs GT/TRA: see the ids actually match.
- **Part D** — ERR_SEG vs ST/SEG: see the identical shapes, different ids.

These images are generated locally and are not committed (`train/` and
`test/` are already gitignored; `pratyush/experiments/output/` should be
added to `.gitignore` too, since it's regenerable from source data).

## 7. References

- `train/<cell_type>/01_GT/TRA/man_track.txt` — the `man_track.txt` schema
  source (plain text, columns documented in §2).
- `pratyush/experiments/visualize.py` — the script that generates the visual
  evidence referenced in §6.
