"""
Heatmap-based highlight selection algorithm.

Pipeline: cv_features + vad → signal DataFrame → preprocess → normalize →
          weight → smooth → importance score → water-level threshold → segments

Replaces the rule-based simple_interesting_segments_selector from highlightAlgo.py.
"""

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import convolve1d

from lol_highlight.filters.score.adaptive_threshold import water_level_threshold
from lol_highlight.models import (
    CVFeatures,
    HighlightSegments,
    ScoreDebugData,
    Signal,
    VADSegments,
)

HIGHLIGHT_ALGO_VERSION = "0.1.1"

logger = logging.getLogger(__name__)

# ── Default constants ───────────────────────────────────────────────────────

DEFAULT_BIN_SIZE = 0.5  # seconds

SIGNALS = {
    "gold": ("gold_count", "rates"),
    "health": ("health_percentage", "rates"),
    "minion": ("minion_farm_count", "rates"),
    "kills": ("kills", "rates"),
    "deaths": ("deaths", "rates"),
    "assists": ("assists", "rates"),
}


@dataclass(frozen=True, slots=True)
class ScoreSettings:
    """Settings for the score filter. Values come from config.py presets."""

    signal_importances: Mapping[Signal, float]  # weight per signal; 1 ≈ baseline
    kernel_params: Mapping[
        Signal, tuple[float, float]
    ]  # (sigma_pre_sec, sigma_post_sec)
    merge_gap: float = 3.0  # merge segments with gap <= this (s)
    min_duration: float = 0.25  # drop segments shorter than this (s)
    normalization_percentile: float = 0.75
    extend_vad_boundaries: bool = True  # extend segments to cover full VAD speech spans
    # Highlight length: binary-search for target_ratio, unless threshold is set
    # (fixed theta, no search). -r / -t on the CLI override these.
    target_ratio: float = 0.45
    threshold: float | None = None


# fliter class
class ScoreFilter:
    def __init__(self, settings: ScoreSettings) -> None:
        self.settings = settings

    def run(
        self, cv_features: CVFeatures, vad_segments: VADSegments
    ) -> tuple[HighlightSegments, ScoreDebugData]:
        s = self.settings
        # threshold wins when set; otherwise binary-search for target_ratio
        if s.threshold is not None:
            length = {"threshold": s.threshold}
        else:
            length = {"target_duration_ratio": s.target_ratio}
        segments, weighted_df, smoothed_df, importance_score, theta = (
            heatmap_highlight_selector(
                cv_features_data=cv_features.to_json(),
                vad_data=vad_segments.to_json(),
                signal_importances=s.signal_importances,
                kernel_params=s.kernel_params,
                normalization_percentile=s.normalization_percentile,
                merge_gap=s.merge_gap,
                min_duration=s.min_duration,
                extend_vad_boundaries=s.extend_vad_boundaries,
                return_intermediates=True,
                **length,
            )
        )
        debug = ScoreDebugData(theta, weighted_df, smoothed_df, importance_score)
        return HighlightSegments.from_json(segments), debug


# ── Pipeline functions ──────────────────────────────────────────────────────


def build_signal_dataframe(
    cv_features_data: dict,
    vad_data: list | None = None,
    bin_size: float = DEFAULT_BIN_SIZE,
) -> pd.DataFrame:
    """
    Convert CV features JSON + VAD segments into a regular-grid DataFrame.

    Returns:
        DataFrame with rows = signal names, columns = time in seconds.
    """
    fps = cv_features_data.get("metadata", {}).get("fps", 30.0)
    duration = cv_features_data.get("metadata", {}).get("video_duration", 0.0)
    if duration == 0.0:
        # fallback: infer from max frame key
        all_frames = []
        for key, subkey in SIGNALS.values():
            rates = cv_features_data.get(key, {}).get(subkey, {})
            all_frames.extend(int(k) for k in rates)
        duration = max(all_frames) / fps if all_frames else 0.0

    regular_grid = np.arange(0, duration + bin_size, bin_size)

    series = {}
    for label, (key, subkey) in SIGNALS.items():
        raw = cv_features_data.get(key, {}).get(subkey, {})
        series[label] = pd.Series({int(k) / fps: float(v) for k, v in raw.items()})

    # VAD binary signal
    vad_signal = np.zeros(len(regular_grid))
    if vad_data:
        for seg in vad_data:
            b_start = math.floor(seg["start"] / bin_size)
            b_end = math.ceil(seg["end"] / bin_size)
            b_end = min(b_end, len(vad_signal) - 1)
            vad_signal[b_start : b_end + 1] = 1.0
    series["vad"] = pd.Series(vad_signal, index=regular_grid)

    df = pd.DataFrame(series).fillna(0.0).T
    df.columns = df.columns.astype(float)

    # Snap to regular grid
    df = df.reindex(
        columns=regular_grid, method="nearest", tolerance=bin_size / 2
    ).fillna(0.0)
    df.columns = df.columns.astype(float)

    return df


def preprocess(
    df: pd.DataFrame, respawn_pct: float = 0.95, gold_neg_discount: float = 0.1
) -> pd.DataFrame:
    """
    Preprocess signal rates so all outputs >= 0.

    - kills, deaths, assists, minion: clip negatives to 0
    - gold: keep positives + discount negatives, threshold out noise
    - health: remove respawn spikes, then abs()
    - vad: pass through
    """
    out = df.copy().astype(float)

    for sig in ["minion", "kills", "deaths", "assists"]:
        if sig in out.index:
            out.loc[sig] = out.loc[sig].clip(lower=0)

    if "gold" in out.index:
        g = out.loc["gold"]
        out.loc["gold"] = g.clip(lower=0) + g.clip(upper=0).abs() * gold_neg_discount
        row_max = out.loc["gold"].max()
        out.loc["gold"] = out.loc["gold"].where(out.loc["gold"] >= row_max * 0.01, 0)

    if "health" in out.index:
        h = out.loc["health"]
        pos = h.clip(lower=0)
        respawn_cutoff = (
            pos[pos > 0].quantile(respawn_pct) if (pos > 0).any() else float("inf")
        )
        h_clean = h.where(pos < respawn_cutoff, 0.0)
        out.loc["health"] = h_clean.abs()

    return out


def normalize(df: pd.DataFrame, percentile: float = 0.75) -> pd.DataFrame:
    """
    Per-row percentile normalization to [0, 1].

    Divides each row by its `percentile`-th value of non-zero entries, then
    clips to 1.0. Prevents a single extreme spike from flattening all moderate
    events (the problem with plain max-norm).
    Falls back to max if there are no non-zero values in the percentile range.
    """
    out = df.copy().astype(float)
    for row_label in out.index:
        row = out.loc[row_label]
        nonzero = row[row > 0]
        if nonzero.empty:
            continue
        p = nonzero.quantile(percentile)
        if p == 0:
            p = nonzero.max()
        if p == 0:
            continue
        out.loc[row_label] = (row / p).clip(upper=1.0)
    return out.fillna(0)


def apply_weights(
    df: pd.DataFrame, signal_importances: Mapping[Signal, float]
) -> pd.DataFrame:
    """Multiply each signal row by its importance weight."""
    weight_series = pd.Series(dict(signal_importances))
    # Only use weights for signals present in the dataframe
    weight_series = weight_series.reindex(df.index, fill_value=1.0)
    return df.mul(weight_series, axis=0)


def _make_asym_gaussian(sigma_pre_sec, sigma_post_sec, resolution_sec, truncate=3.0):
    steps_pre = sigma_pre_sec / resolution_sec
    steps_post = sigma_post_sec / resolution_sec
    left_size = int(truncate * steps_pre)
    right_size = int(truncate * steps_post)
    left = np.exp(-0.5 * (np.arange(-left_size, 0) / steps_pre) ** 2)
    center = np.array([1.0])
    right = np.exp(-0.5 * (np.arange(1, right_size + 1) / steps_post) ** 2)
    kernel = np.concatenate([left, center, right])
    return kernel, left_size  # also return left_size for origin correction


def smooth_signals(
    df: pd.DataFrame,
    bin_size: float,
    kernel_params: Mapping[Signal, tuple[float, float]],
) -> pd.DataFrame:
    """Apply per-signal asymmetric Gaussian smoothing."""
    params = kernel_params
    smoothed = df.copy().astype(float)
    for signal in df.index:
        if signal in params:
            sp, sq = params[signal]
            kernel, left_size = _make_asym_gaussian(sp, sq, bin_size)
            origin = left_size - len(kernel) // 2
            smoothed.loc[signal] = convolve1d(
                df.loc[signal].values, kernel, mode="constant", cval=0.0, origin=origin
            )
    return smoothed


def compute_importance_score(smoothed_df: pd.DataFrame) -> pd.Series:
    """Sum all signal rows into a single importance score series."""
    return smoothed_df.sum(axis=0)


def extend_segments_to_vad_boundaries(segments: list, vad_data: list | None) -> list:
    """
    If any VAD segment overlaps with a highlight segment, extend the segment to include the full VAD.
    Ensures segments don't cut off mid-speech.

    Args:
        segments: list of {"start_seconds", "end_seconds", ...}
        vad_data: list of {"start": float, "end": float}

    Returns:
        Modified segments with extended boundaries
    """
    if not vad_data:
        return segments

    result = []
    for seg in segments:
        seg_start, seg_end = seg["start_seconds"], seg["end_seconds"]

        # Check if any VAD overlaps with this segment
        for vad in vad_data:
            # Overlap exists if: vad_start < seg_end AND vad_end > seg_start
            if vad["start"] < seg_end and vad["end"] > seg_start:
                # Extend segment to include full VAD
                seg_start = min(seg_start, vad["start"])
                seg_end = max(seg_end, vad["end"])

        seg["start_seconds"] = max(0.0, seg_start)
        seg["end_seconds"] = seg_end
        seg["duration"] = seg["end_seconds"] - seg["start_seconds"]
        result.append(seg)

    return result


def add_start_and_end_segments(segments: list, video_duration: float) -> list:
    """
    Add game start (first 5% or 10s) and game end (last 5% or 10s) segments.
    Used when highlights are very sparse to provide context.

    Args:
        segments: list of highlight segments
        video_duration: total video duration in seconds

    Returns:
        Segments with start/end padding added
    """
    seg_length = min(0.05 * video_duration, 10.0)

    start_seg = {
        "start_seconds": 0.0,
        "end_seconds": seg_length,
        "duration": seg_length,
        "source": ["game_start"],
        "dominant_signal": None,
    }
    end_seg = {
        "start_seconds": max(0.0, video_duration - seg_length),
        "end_seconds": video_duration,
        "duration": seg_length,
        "source": ["game_end"],
        "dominant_signal": None,
    }

    return [start_seg] + segments + [end_seg]


# ── Main entry point ────────────────────────────────────────────────────────


DEFAULT_FIXED_THRESHOLD = 1.0


def heatmap_highlight_selector(
    cv_features_data: dict,
    *,
    signal_importances: Mapping[Signal, float],
    kernel_params: Mapping[Signal, tuple[float, float]],
    vad_data: list | None = None,
    target_duration_ratio: float | None = None,
    target_seconds: float | None = None,
    threshold: float | None = None,
    bin_size: float = DEFAULT_BIN_SIZE,
    normalization_percentile: float = 0.75,
    merge_gap: float = 3.0,
    min_duration: float = 0.25,
    tolerance: float = 2.0,
    extend_vad_boundaries: bool = True,
    return_intermediates: bool = False,
):
    """
    Full heatmap-based highlight selection pipeline.

    Exactly one of target_duration_ratio or threshold should be provided:
      - target_duration_ratio: binary-search for a water level that yields this fraction
        of the video as highlights (e.g. 0.10 = 10%).
      - threshold: use a fixed importance threshold directly (no binary search).
    If neither is given, falls back to threshold=DEFAULT_FIXED_THRESHOLD (1.0).

    Args:
        cv_features_data: CV features JSON dict (from cv_feature_extractor + timeseries_processing)
        vad_data: VAD segments list [{"start": float, "end": float}, ...]
        target_duration_ratio: desired highlight length as fraction of video duration
        threshold: fixed importance threshold (every moment with score > threshold is included)
        bin_size: time grid resolution in seconds
        signal_importances: per-signal weight overrides
        kernel_params: per-signal (sigma_pre, sigma_post) overrides
        normalization_percentile: percentile of non-zero values used to normalise each signal
            row to [0, 1]. Higher values (e.g. 0.80) give moderate signals more headroom
            before clipping; lower values make normalisation more aggressive. (default: 0.75)
        merge_gap: merge segments with gap <= this many seconds
        min_duration: drop segments shorter than this
        tolerance: binary-search stop condition |actual - target| <= tolerance seconds
        extend_vad_boundaries: if True, expand each segment to cover any overlapping VAD
            speech span (prevents cuts mid-sentence). Set False for music/CS montages
            where speech continuity is not a concern. (default: True)
        return_intermediates: if True, return (segments, weighted_df, smoothed_df,
            importance_score, theta) instead of just segments — useful for visualisation

    Returns:
        segments (list) — or (segments, weighted_df, smoothed_df, importance_score, theta)
        if return_intermediates=True
    """
    n_binary_search_modes = sum(
        x is not None for x in [target_duration_ratio, target_seconds, threshold]
    )
    if n_binary_search_modes > 1:
        raise ValueError(
            "Provide at most one of: target_duration_ratio, target_seconds, threshold."
        )

    from lol_highlight.filters.score.adaptive_threshold import (
        annotate_segments,
        extract_segments,
    )
    from lol_highlight.filters.score.legacy_rules import merge_and_prune

    # 1. Build signal DataFrame
    df = build_signal_dataframe(cv_features_data, vad_data, bin_size)
    logger.info(f"Signal DataFrame: {df.shape[0]} signals x {df.shape[1]} time bins")

    # 2. Preprocess
    df = preprocess(df)

    # 3. Normalize
    df = normalize(df, percentile=normalization_percentile)

    # 4. Apply weights
    weighted_df = apply_weights(df, signal_importances)

    # 5. Smooth
    smoothed_df = smooth_signals(weighted_df, bin_size, kernel_params)

    # 6. Compute importance score
    importance_score = compute_importance_score(smoothed_df)

    video_duration = cv_features_data.get("metadata", {}).get("video_duration", 0.0)
    if video_duration == 0.0:
        video_duration = float(importance_score.index[-1])

    vad_applied_in_loop = False

    if target_duration_ratio is not None or target_seconds is not None:
        # Binary-search for threshold that hits the target duration
        if target_seconds is None:
            target_seconds = video_duration * target_duration_ratio  # type: ignore[operator]
        if target_duration_ratio is None:
            target_duration_ratio = (
                target_seconds / video_duration if video_duration > 0 else 0.0
            )

        # Subtract fixed start+end padding from target so the binary search
        # converges to the right θ before padding is added back afterward.
        # TODO fix edge case highlight druation < 45s
        padding_duration = 2 * min(0.05 * video_duration, 10.0)
        adjusted_target = max(0.0, target_seconds - padding_duration)

        logger.info(
            f"Video duration: {video_duration:.1f}s, "
            f"target highlight: {target_seconds:.1f}s ({target_duration_ratio * 100:.1f}%), "
            f"adjusted (minus padding): {adjusted_target:.1f}s"
        )

        # VAD extension runs inside each binary-search iteration so θ
        # converges to the correct post-VAD duration, preventing overshoot.
        def _loop_postprocess(segs):
            if extend_vad_boundaries:
                segs = extend_segments_to_vad_boundaries(segs, vad_data)
            return merge_and_prune(
                segs, min_seg_duration=min_duration, min_gap=merge_gap
            )

        segments, theta = water_level_threshold(
            importance_score,
            target_seconds=adjusted_target,
            tolerance=tolerance,
            merge_gap=merge_gap,
            min_duration=min_duration,
            signal_df=smoothed_df,
            postprocess_fn=_loop_postprocess,
            debug=False,
        )
        vad_applied_in_loop = True
    else:
        # Fixed threshold — no binary search
        theta = threshold if threshold is not None else DEFAULT_FIXED_THRESHOLD
        logger.info(f"Using fixed threshold θ={theta}")
        raw_segs = extract_segments(importance_score, theta, resolution_sec=bin_size)
        segments = merge_and_prune(
            raw_segs, min_seg_duration=min_duration, min_gap=merge_gap
        )
        annotate_segments(segments, smoothed_df)

    # Post-process: start and end segments
    actual_total = sum(s["duration"] for s in segments)

    if actual_total >= 45:  # only add start and end paddings for long enough highlight
        segments = add_start_and_end_segments(segments, video_duration)

    # Post-process: VAD boundary extension (skipped for binary-search path —
    # already applied inside the loop so θ converges to post-VAD duration).
    if extend_vad_boundaries and not vad_applied_in_loop:
        segments = extend_segments_to_vad_boundaries(segments, vad_data)

    # Merge overlaps created by VAD extension or start/end padding
    segments = merge_and_prune(
        segments, min_seg_duration=min_duration, min_gap=merge_gap
    )
    actual_total = sum(s["duration"] for s in segments)

    logger.info(
        f"Threshold theta={theta:.4f}, {len(segments)} segments, "
        f"total={actual_total:.1f}s"
    )

    if return_intermediates:
        return segments, weighted_df, smoothed_df, importance_score, theta
    return segments
