"""Generate evaluation tables and plots from ground-truth comparison outputs.

Artifacts generated:
- evaluation_summary.csv
- per_video_summary.csv
- error_hist.png
- tolerance_heatmap.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from lol_highlight.eval import compare_ground_truth as cgt


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def write_evaluation_summary_csv(
    comparison: dict[str, Any],
    hit_rate_curve: dict[str, Any],
    out_csv: Path,
) -> None:
    """Write one row per event type with core metrics and Hit@threshold columns."""
    thresholds = [int(p["threshold_sec"]) for p in hit_rate_curve["points"]]
    threshold_to_point = {int(p["threshold_sec"]): p for p in hit_rate_curve["points"]}

    header = [
        "event_type",
        "tp",
        "fp",
        "fn",
        "precision",
        "recall",
        "f1",
        "mean_abs_error_sec",
        "sd_abs_error_sec",
        "mean_error_sec",
    ] + [f"hit@{t}s" for t in thresholds]

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for key in cgt.EVENT_KEYS:
            counts = comparison["totals"]["counts"][key]
            metrics = comparison["totals"]["metrics"][key]
            diff = comparison["totals"]["difference"][key]
            row = [
                key,
                counts["TP"],
                counts["FP"],
                counts["FN"],
                metrics["precision"],
                metrics["recall"],
                metrics["f1"],
                diff["mean_abs_error_sec"],
                diff["sd_abs_error_sec"],
                diff["mean_error_sec"],
            ]
            for t in thresholds:
                row.append(threshold_to_point[t][key]["hit_rate"])
            writer.writerow(row)


def write_per_video_summary_csv(comparison: dict[str, Any], out_csv: Path) -> None:
    """Write one row per video with macro summary and weakest event by F1."""
    header = [
        "file",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "avg_mean_abs_error_sec",
        "worst_event_by_f1",
        "worst_event_f1",
    ]

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for item in comparison["per_file"]:
            file_name = item["file"]
            precisions: list[float] = []
            recalls: list[float] = []
            f1s: list[float] = []
            maes: list[float] = []

            worst_event = None
            worst_f1 = 2.0

            for key in cgt.EVENT_KEYS:
                m = item["metrics"][key]
                d = item["difference"][key]
                precisions.append(float(m["precision"]))
                recalls.append(float(m["recall"]))
                f1_value = float(m["f1"])
                f1s.append(f1_value)

                mae = _safe_float(d["mean_abs_error_sec"])
                if mae is not None:
                    maes.append(mae)

                if f1_value < worst_f1:
                    worst_f1 = f1_value
                    worst_event = key

            writer.writerow(
                [
                    file_name,
                    round(_mean(precisions) or 0.0, 6),
                    round(_mean(recalls) or 0.0, 6),
                    round(_mean(f1s) or 0.0, 6),
                    round(_mean(maes), 6) if _mean(maes) is not None else None,
                    worst_event,
                    round(worst_f1, 6) if worst_event is not None else None,
                ]
            )


def collect_signed_diffs(
    ground_truth_dir: Path,
    cv_features_dir: Path,
    tolerance_sec: int,
) -> dict[str, list[float]]:
    """Recompute per-event signed diffs for matched pairs at a fixed tolerance."""
    gt_files = {p.name: p for p in ground_truth_dir.glob("*.json")}
    pred_files = {p.name: p for p in cv_features_dir.glob("*.json")}
    common = sorted(set(gt_files) & set(pred_files))

    diffs_by_event: dict[str, list[float]] = {key: [] for key in cgt.EVENT_KEYS}
    for name in common:
        gt_json = cgt._load_json(gt_files[name])
        pred_json = cgt._load_json(pred_files[name])

        for key in cgt.EVENT_KEYS:
            gt_values = cgt._normalize_seconds(gt_json.get(key, []))
            pred_values = cgt._normalize_seconds(pred_json.get(key, []))
            _, matched_diffs = cgt._match_events(gt_values, pred_values, tolerance_sec)
            diffs_by_event[key].extend(float(x) for x in matched_diffs)

    return diffs_by_event


def save_signed_error_hist(diffs_by_event: dict[str, list[float]], out_path: Path) -> None:
    """Plot error histograms (pred - gt) for kill/deaths/assists."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)

    for i, key in enumerate(cgt.EVENT_KEYS):
        diffs = diffs_by_event[key]
        ax = axes[i]
        if diffs:
            lo = int(min(diffs)) - 1
            hi = int(max(diffs)) + 1
            bins = list(range(lo, hi + 2))
            ax.hist(diffs, bins=bins, alpha=0.75, edgecolor="black")
        ax.axvline(0, color="red", linestyle="--", linewidth=1)
        ax.set_title(f"{key} error")
        ax.set_xlabel("pred - gt (sec)")
        if i == 0:
            ax.set_ylabel("count")
        ax.grid(alpha=0.25)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle("Timing Error Distribution (pred - gt)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_tolerance_heatmap(hit_rate_curve: dict[str, Any], out_path: Path) -> None:
    """Plot recall heatmap: rows are event types, cols are thresholds."""
    points = hit_rate_curve["points"]
    thresholds = [int(p["threshold_sec"]) for p in points]

    rows = list(cgt.EVENT_KEYS)
    matrix = []
    for key in rows:
        matrix.append([float(p[key]["hit_rate"]) for p in points])

    fig, ax = plt.subplots(figsize=(max(6, len(thresholds) * 0.9), 3.5))
    im = ax.imshow(matrix, aspect="auto", vmin=0.0, vmax=1.0)

    ax.set_xticks(range(len(thresholds)))
    ax.set_xticklabels([str(x) for x in thresholds])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    ax.set_xlabel("threshold (sec)")
    ax.set_title("Recall (Hit Rate) by Tolerance")

    for r, row in enumerate(matrix):
        for c, value in enumerate(row):
            ax.text(c, r, f"{value:.2f}", ha="center", va="center", color="white" if value < 0.6 else "black")

    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04, label="recall")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate evaluation CSV/plot artifacts")
    parser.add_argument("--ground-truth-dir", type=Path, default=Path("data/ground_truth"))
    parser.add_argument("--cv-features-dir", type=Path, default=Path("data/detected_events"))
    parser.add_argument("--tolerance-sec", type=int, default=2)
    parser.add_argument("--hit-rate-thresholds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/eval"))
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.tolerance_sec < 0:
        raise ValueError("--tolerance-sec must be >= 0")
    if any(x < 0 for x in args.hit_rate_thresholds):
        raise ValueError("--hit-rate-thresholds values must be >= 0")

    comparison = cgt.compare_folders(
        ground_truth_dir=args.ground_truth_dir,
        cv_features_dir=args.cv_features_dir,
        tolerance_sec=args.tolerance_sec,
    )
    hit_rate_curve = cgt.build_hit_rate_curve(
        ground_truth_dir=args.ground_truth_dir,
        cv_features_dir=args.cv_features_dir,
        thresholds_sec=args.hit_rate_thresholds,
    )

    eval_csv = args.out_dir / "evaluation_summary.csv"
    per_video_csv = args.out_dir / "per_video_summary.csv"
    hist_png = args.out_dir / "error_hist.png"
    heatmap_png = args.out_dir / "tolerance_heatmap.png"

    write_evaluation_summary_csv(comparison, hit_rate_curve, eval_csv)
    write_per_video_summary_csv(comparison, per_video_csv)

    diffs_by_event = collect_signed_diffs(
        ground_truth_dir=args.ground_truth_dir,
        cv_features_dir=args.cv_features_dir,
        tolerance_sec=args.tolerance_sec,
    )
    save_signed_error_hist(diffs_by_event, hist_png)
    save_tolerance_heatmap(hit_rate_curve, heatmap_png)

    print(f"Saved {eval_csv}")
    print(f"Saved {per_video_csv}")
    print(f"Saved {hist_png}")
    print(f"Saved {heatmap_png}")


if __name__ == "__main__":
    main()
