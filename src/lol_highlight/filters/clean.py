"""
Data cleaning and rate calculation for time-series feature data.
Ported from feature_data_getter.py with adaptations for new schema.
"""

# ? should we name this timeseries processor instead

import copy
import json
import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, RANSACRegressor

from lol_highlight.models import CVFeatures, RawCVFeatures

logger = logging.getLogger(__name__)


class CleanFilter:
    def __init__(self) -> None:
        pass

    def run(self, raw_cv_features: RawCVFeatures) -> CVFeatures:
        # process_timeseries edits its input in place: give it a copy, so the
        # (frozen) RawCVFeatures is left untouched
        data = process_timeseries(copy.deepcopy(raw_cv_features.to_json()))
        # JSON round trip: same shape as a saved file (string frame keys), so the
        # extracted and the --cv-features paths hand score identical data
        return CVFeatures.from_json(json.loads(json.dumps(data)))


# ? todo sample freq and wind size?
def median_filter(data_dict, wind_size=3) -> dict:
    s = pd.Series(data_dict)
    smoothed = s.rolling(window=wind_size, center=True, min_periods=1).median()

    return smoothed.to_dict()


def remove_outliers_ransac(data_dict: dict) -> dict:
    """
    Remove outliers by fitting a robust linear trend using RANSAC.
    Suited for monotonically increasing features like health_max.

    RANSAC finds the largest inlier subset consistent with a line,
    ignoring outliers during fitting — unlike polyfit which is skewed
    by spikes and produces a looser threshold.

    Args:
        data_dict: Dictionary of frame_idx -> value

    Returns:
        Filtered dictionary with outliers removed
    """
    if len(data_dict) < 3:
        return data_dict

    frames = np.array([int(k) for k in data_dict.keys()], dtype=float).reshape(-1, 1)
    values = np.array([float(v) for v in data_dict.values()])

    ransac = RANSACRegressor(estimator=LinearRegression(), random_state=0)
    ransac.fit(frames, values)
    inlier_mask = ransac.inlier_mask_

    keys = list(data_dict.keys())
    filtered = {
        int(frames[i]): data_dict[keys[i]] for i in range(len(keys)) if inlier_mask[i]
    }

    logger.debug(f"  RANSAC: removed {len(data_dict) - len(filtered)}/{len(data_dict)}")
    return filtered


def clean_feature_data(timeseries_dict: dict, feature_name: str) -> dict:
    """
    Apply feature-specific outlier removal

    Args:
        timeseries_dict: Dictionary of frame_idx -> value
        feature_name: Name of the feature being cleaned

    Returns:
        Cleaned dictionary with outliers removed
    """
    if not timeseries_dict:
        return {}

    if feature_name in ["gold_count", "minion_farm_count", "health_bar_width_raw"]:
        return median_filter(timeseries_dict)

    elif feature_name in ["health_current", "health_max", "health_percentage"]:
        # Health numeric features: validate ranges first
        cleaned = {}
        for frame_idx, value in timeseries_dict.items():
            if feature_name == "health_percentage":
                # Validate: 0 <= percentage <= 100
                if isinstance(value, (int, float)) and 0 <= value <= 100:
                    cleaned[int(frame_idx)] = float(value)
            else:
                # health_current and health_max: positive integers
                if isinstance(value, (int, float)) and value >= 0:
                    cleaned[int(frame_idx)] = int(value)

        if feature_name == "health_max" and cleaned:
            return median_filter(remove_outliers_ransac(cleaned))
        if feature_name == "health_current" and cleaned:
            return median_filter(cleaned)
        if feature_name == "health_percentage" and cleaned:
            return median_filter(cleaned)

        return cleaned

    elif feature_name in ["kills", "deaths", "assists", "kda_score"]:
        # KDA numeric features: validate non-negative
        cleaned = {}
        for frame_idx, value in timeseries_dict.items():
            if isinstance(value, (int, float)) and value >= 0:
                if feature_name == "kda_score":
                    cleaned[int(frame_idx)] = float(value)
                else:
                    cleaned[int(frame_idx)] = int(value)

        # Apply outlier removal for K/D/A counts
        if feature_name in ["kills", "deaths", "assists"] and cleaned:
            return median_filter(cleaned)
        return cleaned

    elif feature_name == "team_death":
        # Parse and validate team death counts
        cleaned = {}
        for frame_idx, value in timeseries_dict.items():
            # Parse "9 vs 2" -> validate format
            if isinstance(value, str):
                parts = value.split(" vs ")
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    cleaned[int(frame_idx)] = value
        return cleaned

    # Default: return as-is
    return timeseries_dict


# ============================================================================
# RATE CALCULATION (from feature_data_getter.py lines 457-478)
# ============================================================================


def calculate_feature_change_rate(data_dict: dict) -> Tuple[List[float], List[float]]:
    """
    Calculate feature change rate using finite differences.

    Args:
        data_dict: Dictionary of frame_idx -> value

    Returns:
        Two lists: (midpoint_frames, rates)
        - midpoint_frames: Frame indices at midpoints between samples
        - rates: Rate of change (value/frame)
    """
    if len(data_dict) < 2:
        return [], []

    # JSON round-trips turn int keys into strings; normalise to int for arithmetic
    normalized = {int(k): v for k, v in data_dict.items()}
    frame_indices = sorted(normalized.keys())
    values = [float(normalized[f]) for f in frame_indices]

    rates = []
    midpoint_frames = []

    for i in range(1, len(frame_indices)):
        delta_value = values[i] - values[i - 1]
        delta_frames = frame_indices[i] - frame_indices[i - 1]

        if delta_frames > 0:
            rate = delta_value / delta_frames
            rates.append(rate)
            midpoint_frames.append((frame_indices[i] + frame_indices[i - 1]) / 2)

    return midpoint_frames, rates


# ============================================================================
# PUBLIC API (NEW - Wrapper functions for new schema)
# ============================================================================


def clean_timeseries(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Clean all features in the timeseries data by removing outliers.
    Modifies the input dict by adding "clean" key to each feature.

    Args:
        data: Dictionary with structure:
            {
                "metadata": {...},
                "gold_count": {"raw": {frame: value}},
                "kills": {"raw": {frame: value}},
                ...
            }

    Returns:
        Same dictionary with "clean" key added to each feature
    """
    logger.info("\n=== Cleaning Time-Series Data ===")

    for feature_name, feature_data in data.items():
        if feature_name == "metadata":
            continue

        if "raw" in feature_data and isinstance(feature_data["raw"], dict):
            raw_count = len(feature_data["raw"])
            cleaned = clean_feature_data(feature_data["raw"], feature_name)
            clean_count = len(cleaned)

            feature_data["clean"] = cleaned

            removed = raw_count - clean_count
            # Count values modified (not removed) e.g. by median filter
            raw_norm = {
                int(k): float(v)
                for k, v in feature_data["raw"].items()
                if isinstance(v, (int, float))
            }
            clean_norm = {
                int(k): float(v)
                for k, v in cleaned.items()
                if isinstance(v, (int, float))
            }
            modified = sum(
                1
                for k in raw_norm
                if k in clean_norm and abs(raw_norm[k] - clean_norm[k]) > 1e-6
            )
            parts = [f"{removed} removed"]
            if modified:
                parts.append(f"{modified} smoothed")
            logger.info(
                f"  {feature_name}: {raw_count} -> {clean_count} samples ({', '.join(parts)})"
            )

    # Pass 2: compute health_percentage from cleaned health_bar_width_raw
    # health_bar_width_raw stores raw green column counts per frame.
    # Max of cleaned values = 100% health bar width → divide each frame by that.
    clean_bar_width = data.get("health_bar_width_raw", {}).get("clean", {})
    if clean_bar_width:
        max_width = max(clean_bar_width.values())
        if max_width > 0:
            computed = {
                frame: min(100.0, (w / max_width) * 100.0)
                for frame, w in clean_bar_width.items()
            }
            if "health_percentage" not in data:
                data["health_percentage"] = {}
            data["health_percentage"]["clean"] = computed
            logger.info(
                f"  health_percentage: computed from health_bar_width_raw "
                f"(max_width={max_width}) — {len(computed)} samples"
            )

    return data


def calculate_rates(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Calculate rate of change for numeric features.
    Modifies the input dict by adding "rates" key to numeric features.

    Args:
        data: Dictionary with "clean" data for each feature

    Returns:
        Same dictionary with "rates" key added to numeric features
    """
    logger.info("\n=== Calculating Rates of Change ===")

    # Features that should have rates calculated
    numeric_features = [
        "gold_count",
        "minion_farm_count",
        "health_current",
        "health_max",
        "health_percentage",
        "kills",
        "deaths",
        "assists",
        "kda_score",
    ]

    for feature_name in numeric_features:
        if feature_name not in data:
            continue

        if "clean" not in data[feature_name]:
            logger.warning(
                f"  {feature_name}: No clean data, skipping rate calculation"
            )
            continue

        rate_frames, rates = calculate_feature_change_rate(data[feature_name]["clean"])

        if rates:
            # Convert to dict format: {frame_idx: rate}
            data[feature_name]["rates"] = {
                int(f): r for f, r in zip(rate_frames, rates)
            }
            logger.info(f"  {feature_name}: {len(rates)} rate samples calculated")
        else:
            logger.debug(f"  {feature_name}: Insufficient data for rate calculation")

    return data


def process_timeseries(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convenience function: clean → calculate rates.

    Args:
        data: Raw feature data from cv_feature_extractor

    Returns:
        Fully processed data with "clean" and "rates" keys
    """
    logger.info("\n=== Processing Time-Series Data ===")
    cleaned = clean_timeseries(data)
    enriched = calculate_rates(cleaned)
    logger.info("=== Processing Complete ===\n")
    return enriched
