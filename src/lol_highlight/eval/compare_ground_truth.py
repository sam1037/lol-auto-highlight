"""Compare CV feature events against manual ground truth.

Current scope:
- Compute TP / FP / FN only
- Event types: kill, deaths, assists
- Input unit: seconds
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


EVENT_KEYS = ("kill", "deaths", "assists")


@dataclass
class ConfusionCounts:
	tp: int = 0
	fp: int = 0
	fn: int = 0

	def to_dict(self) -> dict[str, int]:
		return {"TP": self.tp, "FP": self.fp, "FN": self.fn}


def _safe_div(numerator: float, denominator: float) -> float:
	if denominator == 0:
		return 0.0
	return numerator / denominator


def _metrics_from_counts(counts: ConfusionCounts) -> dict[str, float]:
	precision = _safe_div(counts.tp, counts.tp + counts.fp)
	recall = _safe_div(counts.tp, counts.tp + counts.fn)
	f1 = _safe_div(2 * precision * recall, precision + recall)
	return {
		"precision": round(precision, 6),
		"recall": round(recall, 6),
		"f1": round(f1, 6),
	}


def _load_json(path: Path) -> dict[str, Any]:
	return json.loads(path.read_text(encoding="utf-8"))


def _normalize_seconds(raw_values: Any) -> list[int]:
	if not isinstance(raw_values, list):
		return []

	normalized: list[int] = []
	for value in raw_values:
		if isinstance(value, (int, float)):
			normalized.append(int(round(float(value))))
	return sorted(normalized)


def _match_events(gt_seconds: list[int], pred_seconds: list[int], tolerance_sec: int) -> tuple[ConfusionCounts, list[int]]:
	"""Greedy one-to-one matching by nearest timestamp within tolerance."""
	matched_pred: set[int] = set()
	diffs: list[int] = []
	tp = 0

	for gt in gt_seconds:
		best_idx = -1
		best_dist = tolerance_sec + 1

		for idx, pred in enumerate(pred_seconds):
			if idx in matched_pred:
				continue
			dist = abs(pred - gt)
			if dist <= tolerance_sec and dist < best_dist:
				best_dist = dist
				best_idx = idx

		if best_idx >= 0:
			matched_pred.add(best_idx)
			tp += 1
			diffs.append(pred_seconds[best_idx] - gt)

	fp = len(pred_seconds) - tp
	fn = len(gt_seconds) - tp
	return ConfusionCounts(tp=tp, fp=fp, fn=fn), diffs


def _difference_stats(gt_values: list[int], pred_values: list[int], matched_diffs: list[int]) -> dict[str, Any]:
	abs_diffs = [abs(x) for x in matched_diffs]
	matched_count = len(matched_diffs)

	if matched_count == 0:
		return {
			"count_diff": len(pred_values) - len(gt_values),
			"matched_count": 0,
			"mean_abs_error_sec": None,
			"max_abs_error_sec": None,
			"sd_abs_error_sec": None,
			"mean_error_sec": None,
		}

	mean_abs = sum(abs_diffs) / matched_count
	max_abs = max(abs_diffs)
	mean_signed = sum(matched_diffs) / matched_count
	var_abs = sum((x - mean_abs) ** 2 for x in abs_diffs) / matched_count
	var_signed = sum((x - mean_signed) ** 2 for x in matched_diffs) / matched_count
	sd_abs = math.sqrt(var_abs)
	sd_signed = math.sqrt(var_signed)

	return {
		"count_diff": len(pred_values) - len(gt_values),
		"matched_count": matched_count,
		"mean_abs_error_sec": round(mean_abs, 6),
		"max_abs_error_sec": round(float(max_abs), 6),
		"sd_abs_error_sec": round(sd_abs, 6),
		"mean_error_sec": round(mean_signed, 6),
	}


def _compare_single_file(gt_path: Path, pred_path: Path, tolerance_sec: int) -> dict[str, Any]:
	gt_json = _load_json(gt_path)
	pred_json = _load_json(pred_path)

	event_counts: dict[str, dict[str, int]] = {}
	event_metrics: dict[str, dict[str, float]] = {}
	event_differences: dict[str, dict[str, Any]] = {}
	for key in EVENT_KEYS:
		gt_values = _normalize_seconds(gt_json.get(key, []))
		pred_values = _normalize_seconds(pred_json.get(key, []))
		counts, matched_diffs = _match_events(gt_values, pred_values, tolerance_sec)
		event_counts[key] = counts.to_dict()
		event_metrics[key] = _metrics_from_counts(counts)
		event_differences[key] = _difference_stats(gt_values, pred_values, matched_diffs)
		event_differences[key]["_matched_diffs"] = matched_diffs

	return {
		"file": gt_path.name,
		"counts": event_counts,
		"metrics": event_metrics,
		"difference": event_differences,
	}


def _aggregate(per_file: list[dict[str, Any]]) -> dict[str, Any]:
	totals: dict[str, ConfusionCounts] = {key: ConfusionCounts() for key in EVENT_KEYS}
	total_abs_error_sum: dict[str, float] = {key: 0.0 for key in EVENT_KEYS}
	total_signed_error_sum: dict[str, float] = {key: 0.0 for key in EVENT_KEYS}
	total_max_abs_error: dict[str, float | None] = {key: None for key in EVENT_KEYS}
	total_matched_count: dict[str, int] = {key: 0 for key in EVENT_KEYS}
	total_count_diff: dict[str, int] = {key: 0 for key in EVENT_KEYS}

	for item in per_file:
		counts = item["counts"]
		diffs = item["difference"]
		for key in EVENT_KEYS:
			totals[key].tp += int(counts[key]["TP"])
			totals[key].fp += int(counts[key]["FP"])
			totals[key].fn += int(counts[key]["FN"])

			total_count_diff[key] += int(diffs[key]["count_diff"])
			matched_diffs = diffs[key]["_matched_diffs"]
			matched_count = len(matched_diffs)
			total_matched_count[key] += matched_count
			if matched_count > 0:
				abs_diffs = [abs(float(x)) for x in matched_diffs]
				total_abs_error_sum[key] += sum(abs_diffs)
				total_signed_error_sum[key] += sum(float(x) for x in matched_diffs)
				file_max_abs = max(abs_diffs)
				current_max = total_max_abs_error[key]
				if current_max is None or file_max_abs > current_max:
					total_max_abs_error[key] = file_max_abs

	totals_dict: dict[str, dict[str, int]] = {key: totals[key].to_dict() for key in EVENT_KEYS}
	metrics_dict: dict[str, dict[str, float]] = {key: _metrics_from_counts(totals[key]) for key in EVENT_KEYS}
	diff_dict: dict[str, dict[str, Any]] = {}
	for key in EVENT_KEYS:
		matched_total = total_matched_count[key]
		mean_abs = round(total_abs_error_sum[key] / matched_total, 6) if matched_total > 0 else None
		mean_signed = round(total_signed_error_sum[key] / matched_total, 6) if matched_total > 0 else None
		max_abs = round(float(total_max_abs_error[key]), 6) if total_max_abs_error[key] is not None else None

		all_diffs: list[float] = []
		all_abs_diffs: list[float] = []
		for item in per_file:
			matched = [float(x) for x in item["difference"][key]["_matched_diffs"]]
			all_diffs.extend(matched)
			all_abs_diffs.extend(abs(x) for x in matched)

		if matched_total > 0:
			mean_abs_raw = sum(all_abs_diffs) / matched_total
			var_abs = sum((x - mean_abs_raw) ** 2 for x in all_abs_diffs) / matched_total
			sd_abs = round(math.sqrt(var_abs), 6)
		else:
			sd_abs = None

		diff_dict[key] = {
			"count_diff": total_count_diff[key],
			"matched_count": matched_total,
			"mean_abs_error_sec": mean_abs,
			"max_abs_error_sec": max_abs,
			"sd_abs_error_sec": sd_abs,
			"mean_error_sec": mean_signed,
		}

	return {
		"counts": totals_dict,
		"metrics": metrics_dict,
		"difference": diff_dict,
	}


def compare_folders(ground_truth_dir: Path, cv_features_dir: Path, tolerance_sec: int) -> dict[str, Any]:
	gt_files = {p.name: p for p in ground_truth_dir.glob("*.json")}
	pred_files = {p.name: p for p in cv_features_dir.glob("*.json")}

	common = sorted(set(gt_files) & set(pred_files))
	missing_pred = sorted(set(gt_files) - set(pred_files))
	extra_pred = sorted(set(pred_files) - set(gt_files))

	per_file: list[dict[str, Any]] = []
	for name in common:
		per_file.append(_compare_single_file(gt_files[name], pred_files[name], tolerance_sec))

	totals = _aggregate(per_file)

	# Remove internal raw matching data before writing final report.
	for item in per_file:
		for key in EVENT_KEYS:
			item["difference"][key].pop("_matched_diffs", None)

	summary = {
		"unit": "seconds",
		"tolerance_sec": tolerance_sec,
		"matched_file_count": len(common),
		"missing_cv_files": missing_pred,
		"extra_cv_files": extra_pred,
		"totals": totals,
		"per_file": per_file,
	}
	return summary


def build_hit_rate_curve(
	ground_truth_dir: Path,
	cv_features_dir: Path,
	thresholds_sec: list[int],
) -> dict[str, Any]:
	"""Compute recall (hit rate) at each threshold for each event type."""
	curve_points: list[dict[str, Any]] = []

	for threshold in sorted(set(thresholds_sec)):
		result = compare_folders(
			ground_truth_dir=ground_truth_dir,
			cv_features_dir=cv_features_dir,
			tolerance_sec=threshold,
		)
		metrics = result["totals"]["metrics"]
		curve_points.append(
			{
				"threshold_sec": threshold,
				"kill": {"hit_rate": metrics["kill"]["recall"]},
				"deaths": {"hit_rate": metrics["deaths"]["recall"]},
				"assists": {"hit_rate": metrics["assists"]["recall"]},
			}
		)

	return {
		"definition": "Hit@δ = recall at tolerance δ seconds",
		"points": curve_points,
	}


def save_hit_rate_plot(hit_rate_curve: dict[str, Any], out_path: Path) -> None:
	"""Save a line chart of recall (hit rate) vs threshold."""
	points = hit_rate_curve["points"]
	thresholds = [int(item["threshold_sec"]) for item in points]
	kill_vals = [float(item["kill"]["hit_rate"]) for item in points]
	death_vals = [float(item["deaths"]["hit_rate"]) for item in points]
	assist_vals = [float(item["assists"]["hit_rate"]) for item in points]

	plt.figure(figsize=(8, 5))
	plt.plot(thresholds, kill_vals, marker="o", label="Kill Recall (Hit Rate)")
	plt.plot(thresholds, death_vals, marker="o", label="Deaths Recall (Hit Rate)")
	plt.plot(thresholds, assist_vals, marker="o", label="Assists Recall (Hit Rate)")
	plt.xlabel("Threshold δ (seconds)")
	plt.ylabel("Recall / Hit Rate")
	plt.ylim(0.0, 1.02)
	plt.grid(alpha=0.3)
	plt.legend()
	plt.title("Hit Rate at Threshold (δ)")

	out_path.parent.mkdir(parents=True, exist_ok=True)
	plt.tight_layout()
	plt.savefig(out_path, dpi=180)
	plt.close()


def _build_arg_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Compute TP/FP/FN for kill/deaths/assists from JSON folders")
	parser.add_argument(
		"--ground-truth-dir",
		type=Path,
		default=Path("data/ground_truth"),
		help="Directory containing manual ground-truth JSON files",
	)
	parser.add_argument(
		"--cv-features-dir",
		type=Path,
		default=Path("data/detected_events"),
		help="Directory containing detected KDA event JSON files (one per video id)",
	)
	parser.add_argument(
		"--tolerance-sec",
		type=int,
		default=2,
		help="Max absolute second difference to count as a match",
	)
	parser.add_argument(
		"--out",
		type=Path,
		default=None,
		help="Optional output path for comparison summary JSON",
	)
	parser.add_argument(
		"--hit-rate-thresholds",
		type=int,
		nargs="+",
		default=None,
		help="Optional thresholds (seconds) to compute Hit@δ curve, e.g. 1 3 5",
	)
	parser.add_argument(
		"--hit-rate-out",
		type=Path,
		default=None,
		help="Optional output JSON path for hit-rate curve",
	)
	parser.add_argument(
		"--hit-rate-plot-out",
		type=Path,
		default=None,
		help="Optional output PNG path for hit-rate curve plot",
	)
	return parser


def main() -> None:
	args = _build_arg_parser().parse_args()

	if args.tolerance_sec < 0:
		raise ValueError("--tolerance-sec must be >= 0")
	if not args.ground_truth_dir.exists():
		raise FileNotFoundError(f"Ground truth directory not found: {args.ground_truth_dir}")
	if not args.cv_features_dir.exists():
		raise FileNotFoundError(f"CV features directory not found: {args.cv_features_dir}")

	result = compare_folders(
		ground_truth_dir=args.ground_truth_dir,
		cv_features_dir=args.cv_features_dir,
		tolerance_sec=args.tolerance_sec,
	)

	output = json.dumps(result, indent=2, ensure_ascii=False)
	if args.out:
		args.out.parent.mkdir(parents=True, exist_ok=True)
		args.out.write_text(output + "\n", encoding="utf-8")
		print(f"Saved comparison summary to {args.out}")
	else:
		print(output)

	if args.hit_rate_thresholds is not None:
		if any(x < 0 for x in args.hit_rate_thresholds):
			raise ValueError("All --hit-rate-thresholds values must be >= 0")

		hit_rate_curve = build_hit_rate_curve(
			ground_truth_dir=args.ground_truth_dir,
			cv_features_dir=args.cv_features_dir,
			thresholds_sec=args.hit_rate_thresholds,
		)

		if args.hit_rate_out:
			args.hit_rate_out.parent.mkdir(parents=True, exist_ok=True)
			args.hit_rate_out.write_text(
				json.dumps(hit_rate_curve, indent=2, ensure_ascii=False) + "\n",
				encoding="utf-8",
			)
			print(f"Saved hit-rate curve JSON to {args.hit_rate_out}")
		else:
			print(json.dumps(hit_rate_curve, indent=2, ensure_ascii=False))

		if args.hit_rate_plot_out:
			save_hit_rate_plot(hit_rate_curve, args.hit_rate_plot_out)
			print(f"Saved hit-rate curve plot to {args.hit_rate_plot_out}")


if __name__ == "__main__":
	main()