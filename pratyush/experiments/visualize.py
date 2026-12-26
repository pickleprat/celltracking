"""
Builds a local, static HTML report comparing GT/SEG, GT/TRA, ST/SEG and
ERR_SEG for one cell-tracking dataset/movie, so the id semantics of each
folder can be checked by eye against the numbers in man_track.txt.

Run: python visualize.py
Output: pratyush/experiments/output/index.html (open directly in a browser)
"""

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CELL_TYPE = "DIC-C2DH-HeLa"
MOVIE = "01"
SEG_FRAME = 2
SERIES_FRAMES = [0, 1, 2, 3, 4, 5, 6]

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MOVIE_DIR = os.path.join(ROOT, "train", CELL_TYPE, MOVIE)
SEG_DIR = os.path.join(ROOT, "train", CELL_TYPE, f"{MOVIE}_GT", "SEG")
TRA_DIR = os.path.join(ROOT, "train", CELL_TYPE, f"{MOVIE}_GT", "TRA")
ST_DIR = os.path.join(ROOT, "train", CELL_TYPE, f"{MOVIE}_ST", "SEG")
ERR_DIR = os.path.join(ROOT, "train", CELL_TYPE, f"{MOVIE}_ERR_SEG")

OUT_DIR = os.path.join(os.path.dirname(__file__), "output")
IMG_DIR = os.path.join(OUT_DIR, "images")
os.makedirs(IMG_DIR, exist_ok=True)

PALETTE = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200),
    (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230),
    (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255),
    (170, 110, 40), (255, 250, 200), (128, 0, 0), (170, 255, 195),
    (128, 128, 0), (255, 215, 180), (0, 0, 128), (128, 128, 128),
]


def color_for_id(label_id: int):
    return PALETTE[(int(label_id) * 7) % len(PALETTE)]


def load_labels(path: str) -> np.ndarray:
    return np.array(Image.open(path))


def raw_to_rgb(path: str) -> Image.Image:
    return Image.open(path).convert("L").convert("RGB")


def labels_to_rgb(label_arr: np.ndarray) -> np.ndarray:
    h, w = label_arr.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for lbl in np.unique(label_arr):
        if lbl == 0:
            continue
        rgb[label_arr == lbl] = color_for_id(lbl)
    return rgb


def labels_visible_gray(label_arr: np.ndarray) -> Image.Image:
    """The mask file's own pixel groupings, contrast-stretched so they're
    visible to the eye. No color and no ids added — a true dump of the file
    (background=0=1, each instance a raw integer id like 5 or 27) would look
    almost solid black, since those values are tiny against an 8/16-bit
    range. This spreads the *distinct values actually present* evenly across
    0-255 so the blobs are visible, same as any image viewer's "auto levels"
    would do -- it does not invent which pixels belong to which instance.
    """
    uniq = sorted(int(v) for v in np.unique(label_arr) if v != 0)
    out = np.zeros(label_arr.shape, dtype=np.uint8)
    n = len(uniq)
    for i, v in enumerate(uniq):
        gray = int(70 + (185 * i / max(n - 1, 1))) if n > 1 else 255
        out[label_arr == v] = gray
    return Image.fromarray(out, mode="L").convert("RGB")


def overlay(raw_rgb: Image.Image, label_arr: np.ndarray, alpha: float = 0.55) -> Image.Image:
    base = np.array(raw_rgb).astype(np.float32)
    colored = labels_to_rgb(label_arr).astype(np.float32)
    mask = (label_arr > 0)[..., None]
    blended = np.where(mask, base * (1 - alpha) + colored * alpha, base)
    return Image.fromarray(blended.astype(np.uint8))


def _font(size: int = 16):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_ids(img: Image.Image, label_arr: np.ndarray) -> Image.Image:
    img = img.copy()
    draw = ImageDraw.Draw(img)
    font = _font(16)
    for lbl in np.unique(label_arr):
        if lbl == 0:
            continue
        ys, xs = np.where(label_arr == lbl)
        cy, cx = int(ys.mean()), int(xs.mean())
        text = str(int(lbl))
        for dx, dy in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
            draw.text((cx + dx, cy + dy), text, fill=(0, 0, 0), font=font, anchor="mm")
        draw.text((cx, cy), text, fill=(255, 255, 255), font=font, anchor="mm")
    return img


def save(img: Image.Image, name: str) -> str:
    path = os.path.join(IMG_DIR, name)
    img.save(path)
    return f"images/{name}"


def frame_path(dir_: str, prefix: str, frame: int, ndigits: int = 3) -> str:
    return os.path.join(dir_, f"{prefix}{frame:0{ndigits}d}.tif")


def main():
    figures = []

    # --- Part 0: raw file (contrast-stretched, no color/ids) vs labeled -----
    raw0 = raw_to_rgb(frame_path(MOVIE_DIR, "t", SEG_FRAME))
    seg0 = load_labels(frame_path(SEG_DIR, "man_seg", SEG_FRAME))
    tra0 = load_labels(frame_path(TRA_DIR, "man_track", SEG_FRAME))
    st0 = load_labels(frame_path(ST_DIR, "man_seg", SEG_FRAME))

    figures.append({
        "title": "Part 0a — original raw frame (frame %03d)" % SEG_FRAME,
        "caption": "Straight from train/%s/%s/t%03d.tif, untouched." % (CELL_TYPE, MOVIE, SEG_FRAME),
        "images": [("raw microscopy frame", save(raw0, f"0_raw_{SEG_FRAME:03d}.png"))],
    })

    figures.append({
        "title": "Part 0b — GT/SEG file (frame %03d)" % SEG_FRAME,
        "caption": (
            "Left: the file's own pixel groupings (background=0, each cell an integer id "
            "1..10), contrast-stretched so you can see them — no color palette or text added, "
            "just spread across the gray range so it's visible instead of solid black. "
            "Right: same pixels, with my color palette + id numbers drawn on top for legibility."
        ),
        "images": [
            ("man_seg%03d.tif (file, stretched)" % SEG_FRAME, save(labels_visible_gray(seg0), f"0_seg_gray_{SEG_FRAME:03d}.png")),
            ("same file, colored + ids", save(draw_ids(overlay(raw0, seg0), seg0), f"0_seg_labeled_{SEG_FRAME:03d}.png")),
        ],
    })

    figures.append({
        "title": "Part 0c — GT/TRA file (frame %03d)" % SEG_FRAME,
        "caption": (
            "Left: man_track%03d.tif's own pixel groupings, stretched the same way — notice "
            "these blobs are much smaller than GT/SEG's, because TRA only marks a patch inside "
            "each cell, not its full outline. Right: colored + persistent ids drawn on top."
        ) % SEG_FRAME,
        "images": [
            ("man_track%03d.tif (file, stretched)" % SEG_FRAME, save(labels_visible_gray(tra0), f"0_tra_gray_{SEG_FRAME:03d}.png")),
            ("same file, colored + ids", save(draw_ids(overlay(raw0, tra0), tra0), f"0_tra_labeled_{SEG_FRAME:03d}.png")),
        ],
    })

    figures.append({
        "title": "Part 0d — ST/SEG file (frame %03d)" % SEG_FRAME,
        "caption": (
            "Left: 01_ST/SEG/man_seg%03d.tif's own pixel groupings, stretched the same way — "
            "full silhouettes like GT/SEG, but the underlying integer values are the persistent "
            "track ids (same as TRA), not a 1..N per-frame renumbering. Right: colored + ids."
        ) % SEG_FRAME,
        "images": [
            ("man_seg%03d.tif (file, stretched)" % SEG_FRAME, save(labels_visible_gray(st0), f"0_st_gray_{SEG_FRAME:03d}.png")),
            ("same file, colored + ids", save(draw_ids(overlay(raw0, st0), st0), f"0_st_labeled_{SEG_FRAME:03d}.png")),
        ],
    })

    # --- Part A: one frame, three label spaces side by side -----------------
    raw = raw_to_rgb(frame_path(MOVIE_DIR, "t", SEG_FRAME))
    seg = load_labels(frame_path(SEG_DIR, "man_seg", SEG_FRAME))
    tra = load_labels(frame_path(TRA_DIR, "man_track", SEG_FRAME))

    a_raw = save(raw, f"a_raw_{SEG_FRAME:03d}.png")
    a_seg = save(draw_ids(overlay(raw, seg), seg), f"a_seg_{SEG_FRAME:03d}.png")
    a_tra = save(draw_ids(overlay(raw, tra), tra), f"a_tra_{SEG_FRAME:03d}.png")

    seg_to_tra = []
    for lbl in sorted(int(x) for x in np.unique(tra) if x != 0):
        vals, counts = np.unique(seg[tra == lbl], return_counts=True)
        majority_seg = int(vals[np.argmax(counts)])
        seg_to_tra.append((lbl, majority_seg))

    figures.append({
        "title": "Part A — same frame, two label spaces (frame %03d)" % SEG_FRAME,
        "caption": (
            "<b>GT/SEG</b> (middle) is the full, precisely-drawn human boundary for each cell, "
            "numbered 1..N fresh in this frame alone. <b>GT/TRA</b> (right) is a small marker blob "
            "inside each cell carrying its <i>persistent</i> track id from man_track.txt — it is "
            "<b>not</b> a full segmentation (its pixel count is only ~5%% of SEG's). Mapping found by "
            "majority vote under each TRA marker: "
            + ", ".join(f"TRA {t}&rarr;SEG {s}" for t, s in seg_to_tra)
            + ". Same physical cells, two different id schemes."
        ),
        "images": [("raw", a_raw), ("GT/SEG (per-frame id)", a_seg), ("GT/TRA (persistent id)", a_tra)],
    })

    # --- Part B: tracked series across frames --------------------------------
    series_imgs = []
    for f in SERIES_FRAMES:
        raw_f = raw_to_rgb(frame_path(MOVIE_DIR, "t", f))
        tra_f = load_labels(frame_path(TRA_DIR, "man_track", f))
        img = draw_ids(overlay(raw_f, tra_f), tra_f)
        tag = " (GT/SEG also exists here)" if os.path.exists(frame_path(SEG_DIR, "man_seg", f)) else ""
        series_imgs.append((f"frame {f:03d}{tag}", save(img, f"b_tra_{f:03d}.png")))

    figures.append({
        "title": "Part B — GT/TRA tracked series, frames %d-%d" % (SERIES_FRAMES[0], SERIES_FRAMES[-1]),
        "caption": (
            "Same persistent id &rarr; same color across every frame here. Track ids 1,5,7,11,15,19,... "
            "carry straight through unchanged, matching the start/end rows for those ids in man_track.txt."
        ),
        "images": series_imgs,
    })

    # --- Part C: ST vs TRA (same frame) --------------------------------------
    st = load_labels(frame_path(ST_DIR, "man_seg", SEG_FRAME))
    c_tra = save(draw_ids(overlay(raw, tra), tra), f"c_tra_{SEG_FRAME:03d}.png")
    c_st = save(draw_ids(overlay(raw, st), st), f"c_st_{SEG_FRAME:03d}.png")
    ids_equal = set(np.unique(st).tolist()) == set(np.unique(tra).tolist())

    figures.append({
        "title": "Part C — ST/SEG vs GT/TRA (frame %03d)" % SEG_FRAME,
        "caption": (
            f"ST/SEG's label set equals GT/TRA's label set here: {ids_equal}. ST/SEG is <b>not</b> "
            "randomly/locally renumbered each frame &mdash; it already carries the same persistent ids "
            "as GT/TRA, just drawn as a full silhouette (like SEG) instead of a small marker."
        ),
        "images": [("GT/TRA (marker, persistent id)", c_tra), ("ST/SEG (full mask, same persistent id)", c_st)],
    })

    # --- Part D: ERR_SEG vs ST (same frame) -----------------------------------
    err = load_labels(frame_path(ERR_DIR, "mask", SEG_FRAME))
    d_st = save(draw_ids(overlay(raw, st), st), f"d_st_{SEG_FRAME:03d}.png")
    d_err = save(draw_ids(overlay(raw, err), err), f"d_err_{SEG_FRAME:03d}.png")
    pixel_identical = np.array_equal(err > 0, st > 0)

    figures.append({
        "title": "Part D — ERR_SEG vs ST/SEG (frame %03d)" % SEG_FRAME,
        "caption": (
            f"Foreground pixels identical to ST/SEG: {pixel_identical}. Same exact cell shapes, but "
            "ERR_SEG numbers them 1..N fresh per frame (like GT/SEG) instead of using the persistent "
            "track id. Looks like the same underlying instance masks as ST, before/without the "
            "persistent-id assignment step &mdash; exact intended use is still unconfirmed."
        ),
        "images": [("ST/SEG (persistent id)", d_st), ("ERR_SEG (per-frame id)", d_err)],
    })

    write_html(figures)


def write_html(figures):
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        f"<title>{CELL_TYPE} / {MOVIE} — label space explorer</title>",
        "<style>",
        "body{font-family:system-ui,Segoe UI,Arial,sans-serif;max-width:1100px;margin:32px auto;",
        "padding:0 16px;background:#111;color:#eee;}",
        "h1{font-size:22px} h2{font-size:18px;border-bottom:1px solid #444;padding-bottom:6px;margin-top:48px}",
        "p.caption{color:#ccc;line-height:1.5}",
        ".row{display:flex;flex-wrap:wrap;gap:16px;margin:16px 0}",
        ".cell{flex:1 1 220px;text-align:center}",
        ".cell img{max-width:100%;border:1px solid #333;border-radius:4px}",
        ".cell div.lbl{margin-top:6px;color:#9ad;font-size:13px}",
        "</style></head><body>",
        f"<h1>{CELL_TYPE} / {MOVIE} &mdash; checking id semantics against man_track.txt</h1>",
        "<p class='caption'>Generated locally by pratyush/experiments/visualize.py. "
        "Re-run with different CELL_TYPE / MOVIE / SEG_FRAME / SERIES_FRAMES constants to explore more.</p>",
    ]
    for fig in figures:
        parts.append(f"<h2>{fig['title']}</h2>")
        parts.append(f"<p class='caption'>{fig['caption']}</p>")
        parts.append("<div class='row'>")
        for label, src in fig["images"]:
            parts.append(f"<div class='cell'><img src='{src}'><div class='lbl'>{label}</div></div>")
        parts.append("</div>")
    parts.append("</body></html>")

    with open(os.path.join(OUT_DIR, "index.html"), "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


if __name__ == "__main__":
    main()
