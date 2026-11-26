"""
Visualize what each template matching test scenario sees and finds.

Default (no args): runs synthetic + native + scaled-resize tests
--folder PATH:     runs ROI detection on all images in a folder (e.g. data/test_images)

Run with:
    uv run scripts/visualize_template_matching_tests.py
    uv run scripts/visualize_template_matching_tests.py --folder data/test_images
"""

import argparse
import os
import sys
import tempfile

import cv2
import easyocr
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cv_feature_extractor import process_roi_ocr
from template_matching import (
    get_gold_count_region,
    get_health_region,
    get_topright_4rois,
    template_matching,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_IMAGE_PATH = os.path.join(PROJECT_ROOT, "data", "test_image.png")
GOLD_TEMPLATE_PATH = os.path.join(PROJECT_ROOT, "templates", "lolGoldUI.png")
MINION_TEMPLATE_PATH = os.path.join(PROJECT_ROOT, "templates", "minionCountUI.png")

# Scale factors to test and their approximate resolution labels
SCALES = [1.0, 0.75, 0.5, 0.33]
SCALE_LABELS = {
    1.0: "~1440p",
    0.75: "~1080p",
    0.5: "~720p",
    0.33: "~480p",
}


def draw_bbox(ax, bbox, label, color="lime", linewidth=2, offset=(0, 0)):
    """Draw a bounding box on ax, with coordinates offset by (dx, dy) for cropped views."""
    if bbox is None:
        return
    x, y, w, h = bbox
    x -= offset[0]
    y -= offset[1]
    rect = patches.Rectangle(
        (x, y), w, h, linewidth=linewidth, edgecolor=color, facecolor="none"
    )
    ax.add_patch(rect)
    ax.text(
        x,
        y - 3,
        label,
        color=color,
        fontsize=6.5,
        fontweight="bold",
        bbox=dict(facecolor="black", alpha=0.6, pad=1, edgecolor="none"),
    )


def show_bgr(ax, img_bgr):
    ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))


def _make_features_dict():
    return {
        "gold_count":        {"raw": {}},
        "kills":             {"raw": {}},
        "deaths":            {"raw": {}},
        "assists":           {"raw": {}},
        "kda_score":         {"raw": {}},
        "minion_farm_count": {"raw": {}},
        "health_percentage": {"raw": {}},
        "health_current":    {"raw": {}},
        "health_max":        {"raw": {}},
    }


# Maps ROI name used in viz to the feature_name expected by process_roi_ocr
_ROI_FEATURE = {
    "gold count":   "gold_count",
    "health":       "health",
    "KDA":          "kda",
    "farm":         "minion_farm_count",
    "team deaths":  "team_death",
}


def ocr_roi(reader: easyocr.Reader, img: np.ndarray, roi: tuple, roi_name: str) -> str:
    """
    Crop roi from img, run it through process_roi_ocr (the real pipeline parsing logic),
    and return a formatted string of the parsed value(s).
    Falls back to raw OCR text if the feature name is not in the pipeline.
    """
    x, y, w, h = roi
    x, y = max(0, x), max(0, y)
    crop = img[y : y + h, x : x + w]
    if crop.size == 0:
        return "(empty)"

    feature_name = _ROI_FEATURE.get(roi_name)

    if feature_name is None:
        # Anchor ROI — no parsing, just show raw text
        results = reader.readtext(crop, detail=0)
        return " | ".join(str(r) for r in results) if results else "(no text)"

    f = _make_features_dict()
    success = process_roi_ocr(crop, feature_name, f, 0, reader)

    if not success:
        return "(parse failed)"

    if feature_name == "gold_count":
        return str(f["gold_count"]["raw"].get(0, "?"))
    elif feature_name == "minion_farm_count":
        return str(f["minion_farm_count"]["raw"].get(0, "?"))
    elif feature_name == "kda":
        k = f["kills"]["raw"].get(0, "?")
        d = f["deaths"]["raw"].get(0, "?")
        a = f["assists"]["raw"].get(0, "?")
        kda = f["kda_score"]["raw"].get(0)
        score = f"  kda={kda:.1f}" if kda is not None else ""
        return f"{k}/{d}/{a}{score}"
    elif feature_name == "health":
        cur = f["health_current"]["raw"].get(0, "?")
        mx  = f["health_max"]["raw"].get(0, "?")
        pct = f["health_percentage"]["raw"].get(0)
        pct_str = f"  {pct*100:.0f}%" if pct is not None else ""
        return f"{cur}/{mx}{pct_str}"
    elif feature_name == "team_death":
        return str(f.get("team_death", {}).get("raw", {}).get(0, "?"))

    return "(unknown)"


def crop_around_rois(img, rois, padding_px=30):
    """Return a crop of img that encompasses all rois with padding, and the (x0, y0) offset."""
    img_h, img_w = img.shape[:2]
    all_x = [r[0] for r in rois] + [r[0] + r[2] for r in rois]
    all_y = [r[1] for r in rois] + [r[1] + r[3] for r in rois]
    x0 = max(0, min(all_x) - padding_px)
    y0 = max(0, min(all_y) - padding_px)
    x1 = min(img_w, max(all_x) + padding_px)
    y1 = min(img_h, max(all_y) + padding_px)
    return img[y0:y1, x0:x1], (x0, y0)


# ── 1. Synthetic test ─────────────────────────────────────────────────────────


def viz_synthetic():
    pattern_x, pattern_y, pattern_size = 200, 150, 40
    source = np.ones((500, 600, 3), dtype=np.uint8) * 128
    pattern = np.zeros((pattern_size, pattern_size, 3), dtype=np.uint8)
    for i in range(pattern_size):
        for j in range(pattern_size):
            if (i // 4 + j // 4) % 2 == 0:
                pattern[i, j] = [255, 255, 255]
    source[
        pattern_y : pattern_y + pattern_size, pattern_x : pattern_x + pattern_size
    ] = pattern

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        tmp_path = f.name
    cv2.imwrite(tmp_path, pattern)

    bbox_found, score_found = template_matching(source, tmp_path, threshold=0.5)
    bbox_strict, score_strict = template_matching(source, tmp_path, threshold=0.999)
    os.unlink(tmp_path)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("1. Synthetic tests", fontsize=13, fontweight="bold")

    for ax, bbox, score, title in [
        (axes[0], bbox_found, score_found, "threshold=0.5 → match expected"),
        (axes[1], bbox_strict, score_strict, "threshold=0.999 → no match expected"),
    ]:
        show_bgr(ax, source)
        draw_bbox(
            ax,
            (pattern_x, pattern_y, pattern_size, pattern_size),
            "ground truth",
            color="deepskyblue",
        )
        if bbox:
            draw_bbox(ax, bbox, f"found (score={score:.3f})", color="lime")
            ax.set_title(f"{title}\n→ FOUND  score={score:.3f}", color="green")
        else:
            ax.set_title(f"{title}\n→ NOT FOUND  score={score:.3f}", color="red")
        ax.axis("off")

    plt.tight_layout()
    plt.show()


# ── 2. All derived ROIs at native resolution ──────────────────────────────────


def viz_native_rois():
    img = cv2.imread(TEST_IMAGE_PATH)
    assert img is not None

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    fig.suptitle(
        "2. All derived ROIs — native resolution", fontsize=13, fontweight="bold"
    )
    show_bgr(ax, img)

    try:
        gold_icon_roi, gold_count_roi = get_gold_count_region(img, GOLD_TEMPLATE_PATH)
        draw_bbox(ax, gold_icon_roi, "gold icon (anchor)", color="gold")
        draw_bbox(ax, gold_count_roi, "gold count (offset)", color="yellow")
        health_roi = get_health_region(img, gold_icon_roi)
        draw_bbox(ax, health_roi, "health (hardcoded ratio)", color="lime")
    except Exception as e:
        print(f"  Gold/health ROI error: {e}")

    try:
        result = get_topright_4rois(img, MINION_TEMPLATE_PATH)
        if result:
            labels = [
                "minion UI (anchor)",
                "team deaths (offset)",
                "KDA (offset)",
                "farm (offset)",
                "time (offset)",
            ]
            colors = ["cyan", "orange", "magenta", "deepskyblue", "white"]
            for roi, label, color in zip(result, labels, colors):
                draw_bbox(ax, roi, label, color=color)
    except Exception as e:
        print(f"  Top-right ROI error: {e}")

    ax.axis("off")
    plt.tight_layout()
    plt.show()


# ── 3. Derived ROIs across resolutions ────────────────────────────────────────
#
# Grid layout:
#   rows    = scale factor (4 resolutions)
#   col 0   = bottom-left crop: gold icon (anchor), gold count (offset), health (hardcoded)
#   col 1   = top-right crop:   minion anchor, team deaths, KDA, farm, time (all offsets)


def viz_derived_rois_at_scales():
    img = cv2.imread(TEST_IMAGE_PATH)
    assert img is not None
    orig_h, orig_w = img.shape[:2]

    fig, axes = plt.subplots(
        len(SCALES),
        2,
        figsize=(14, 4 * len(SCALES)),
        gridspec_kw={"wspace": 0.05, "hspace": 0.35},
    )
    fig.suptitle(
        "3. Derived ROIs at multiple resolutions\n"
        "Left: bottom-left UI (anchor=gold, offset=count, hardcoded=health)\n"
        "Right: top-right UI (anchor=minion, all others=offset)",
        fontsize=11,
        fontweight="bold",
    )

    for row, scale in enumerate(SCALES):
        resized = cv2.resize(img, (int(orig_w * scale), int(orig_h * scale)))
        res_h, res_w = resized.shape[:2]
        label = f"{scale}x  ({res_w}×{res_h}, {SCALE_LABELS[scale]})"

        ax_left = axes[row][0]
        ax_right = axes[row][1]

        # ── Bottom-left: gold icon, gold count, health ──
        gold_rois_found = []
        gold_status_parts = []
        gold_icon_roi = None

        try:
            gold_icon_roi, gold_count_roi = get_gold_count_region(
                resized, GOLD_TEMPLATE_PATH
            )
            gold_rois_found += [gold_icon_roi, gold_count_roi]
            gold_status_parts.append("anchor ✓  count ✓")
        except Exception:
            gold_status_parts.append("anchor ✗")

        if gold_icon_roi is not None:
            try:
                health_roi = get_health_region(resized, gold_icon_roi)
                hx, hy, hw, hh = health_roi
                if hx >= 0 and hy >= 0 and hx + hw <= res_w and hy + hh <= res_h:
                    gold_rois_found.append(health_roi)
                    gold_status_parts.append("health ✓")
                else:
                    gold_status_parts.append("health ✗ (out of bounds)")
            except Exception:
                gold_status_parts.append("health ✗ (error)")

        if gold_rois_found:
            crop, offset = crop_around_rois(
                resized, gold_rois_found, padding_px=max(10, int(20 * scale))
            )
            show_bgr(ax_left, crop)
            if gold_icon_roi is not None:
                draw_bbox(
                    ax_left, gold_icon_roi, "gold anchor", color="gold", offset=offset
                )
                draw_bbox(
                    ax_left, gold_count_roi, "gold count", color="yellow", offset=offset
                )
            if len(gold_rois_found) == 3:
                draw_bbox(
                    ax_left, gold_rois_found[2], "health", color="lime", offset=offset
                )
        else:
            ax_left.set_facecolor("black")
            ax_left.text(
                0.5,
                0.5,
                "no anchor found",
                transform=ax_left.transAxes,
                ha="center",
                va="center",
                color="red",
                fontsize=9,
            )

        ax_left.set_title(f"{label}\n{',  '.join(gold_status_parts)}", fontsize=7.5)
        ax_left.axis("off")

        # ── Top-right: minion anchor + 4 derived ROIs ──
        topright_status = ""
        try:
            result = get_topright_4rois(resized, MINION_TEMPLATE_PATH)
            if result:
                crop, offset = crop_around_rois(
                    resized, result, padding_px=max(10, int(20 * scale))
                )
                show_bgr(ax_right, crop)
                roi_labels = ["minion (anchor)", "team deaths", "KDA", "farm", "time"]
                roi_colors = ["cyan", "orange", "magenta", "deepskyblue", "white"]
                for roi, rlabel, rcolor in zip(result, roi_labels, roi_colors):
                    draw_bbox(ax_right, roi, rlabel, color=rcolor, offset=offset)
                topright_status = "anchor ✓  offsets ✓"
            else:
                topright_status = "anchor ✗"
                ax_right.set_facecolor("black")
        except Exception as e:
            topright_status = f"error: {e}"
            ax_right.set_facecolor("black")

        ax_right.set_title(f"{label}\n{topright_status}", fontsize=7.5)
        ax_right.axis("off")

    plt.tight_layout()
    plt.show()


# ── 4. ROI detection on all images in a folder ────────────────────────────────


def viz_folder_rois(folder_path: str):
    """
    Run ROI detection + EasyOCR on every image in folder_path and display results.

    Grid layout: one row per image, sorted by resolution (width × height).
      col 0 — bottom-left crop: gold anchor, gold count (OCR), health (OCR)
      col 1 — top-right crop:   minion anchor + KDA/farm/deaths (OCR)
    """
    IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
    image_files = sorted(
        [
            f
            for f in os.listdir(folder_path)
            if os.path.splitext(f)[1].lower() in IMAGE_EXTS
        ]
    )

    if not image_files:
        print(f"No images found in {folder_path}")
        return

    print("Initialising EasyOCR reader (first run downloads model weights)...")
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    print("  Done.")

    # Load and sort by pixel count (smallest to largest resolution)
    loaded = []
    for fname in image_files:
        path = os.path.join(folder_path, fname)
        img = cv2.imread(path)
        if img is None:
            print(f"  Could not load {fname}, skipping")
            continue
        loaded.append((img, fname))

    loaded.sort(key=lambda t: t[0].shape[0] * t[0].shape[1])

    n = len(loaded)
    if n == 0:
        print("No loadable images found.")
        return

    fig, axes = plt.subplots(
        n,
        2,
        figsize=(14, 4.5 * n),
        gridspec_kw={"wspace": 0.05, "hspace": 0.4},
        squeeze=False,
    )
    fig.suptitle(
        f"ROI detection on images in {folder_path}\n"
        "Left: bottom-left UI (gold anchor → count, health)  |  "
        "Right: top-right UI (minion anchor → KDA/farm/deaths)",
        fontsize=10,
        fontweight="bold",
    )

    for row, (img, fname) in enumerate(loaded):
        img_h, img_w = img.shape[:2]
        row_label = f"{fname}  ({img_w}×{img_h})"
        ax_left = axes[row][0]
        ax_right = axes[row][1]
        padding = max(10, int(min(img_w, img_h) * 0.02))

        # ── Bottom-left: gold anchor → gold count + health ──
        gold_rois = []
        gold_status = []
        gold_icon_roi = None
        gold_count_roi = None

        try:
            gold_icon_roi, gold_count_roi = get_gold_count_region(
                img, GOLD_TEMPLATE_PATH
            )
            gold_rois += [gold_icon_roi, gold_count_roi]
            gold_status.append("anchor ✓  count ✓")
        except Exception:
            gold_status.append("anchor ✗")

        health_roi = None
        if gold_icon_roi is not None:
            try:
                health_roi = get_health_region(img, gold_icon_roi)
                hx, hy, hw, hh = health_roi
                if hx >= 0 and hy >= 0 and hx + hw <= img_w and hy + hh <= img_h:
                    gold_rois.append(health_roi)
                    gold_status.append("health ✓")
                else:
                    health_roi = None
                    gold_status.append("health ✗ OOB")
            except Exception:
                gold_status.append("health ✗")

        if gold_rois:
            crop, off = crop_around_rois(img, gold_rois, padding_px=padding)
            show_bgr(ax_left, crop)
            if gold_icon_roi is not None:
                draw_bbox(
                    ax_left, gold_icon_roi, "gold anchor", color="gold", offset=off
                )
                gold_text = ocr_roi(reader, img, gold_count_roi, "gold count")
                draw_bbox(
                    ax_left,
                    gold_count_roi,
                    f"gold: {gold_text}",
                    color="yellow",
                    offset=off,
                )
            if health_roi is not None:
                health_text = ocr_roi(reader, img, health_roi, "health")
                draw_bbox(
                    ax_left,
                    health_roi,
                    f"health: {health_text}",
                    color="lime",
                    offset=off,
                )
        else:
            ax_left.set_facecolor("#111")
            ax_left.text(
                0.5,
                0.5,
                "no gold anchor found",
                transform=ax_left.transAxes,
                ha="center",
                va="center",
                color="red",
                fontsize=9,
            )

        ax_left.set_title(f"{row_label}\n{',  '.join(gold_status)}", fontsize=7.5)
        ax_left.axis("off")

        # ── Top-right: minion anchor + 4 derived offsets ──
        topright_status = ""
        try:
            result = get_topright_4rois(img, MINION_TEMPLATE_PATH)
            if result:
                crop, off = crop_around_rois(img, result, padding_px=padding)
                show_bgr(ax_right, crop)
                roi_labels = ["minion (anchor)", "team deaths", "KDA", "farm", "time"]
                roi_colors = ["cyan", "orange", "magenta", "deepskyblue", "white"]
                for roi, rlabel, rcolor in zip(result, roi_labels, roi_colors):
                    text = ocr_roi(reader, img, roi, rlabel)
                    draw_bbox(
                        ax_right, roi, f"{rlabel}: {text}", color=rcolor, offset=off
                    )
                topright_status = "anchor ✓  offsets ✓"
            else:
                topright_status = "anchor ✗"
                ax_right.set_facecolor("#111")
        except Exception as e:
            topright_status = f"error: {e}"
            ax_right.set_facecolor("#111")

        ax_right.set_title(f"{row_label}\n{topright_status}", fontsize=7.5)
        ax_right.axis("off")

    plt.tight_layout()
    plt.show()


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--folder",
        type=str,
        default=None,
        help="folder of images to run ROI detection on (e.g. data/test_images)",
    )
    args = parser.parse_args()

    if args.folder:
        folder = (
            args.folder
            if os.path.isabs(args.folder)
            else os.path.join(PROJECT_ROOT, args.folder)
        )
        print(f"Running ROI detection on images in: {folder}")
        viz_folder_rois(folder)
    else:
        print("1. Synthetic tests")
        viz_synthetic()

        print("2. Native resolution — all derived ROIs")
        viz_native_rois()

        print("3. Derived ROIs at multiple resolutions (resized from native)")
        viz_derived_rois_at_scales()
