"""
This file aims to develop water-level threshold

why: user control output highlight length -> find a corresponding threshold with binary search

input: 1D importance heatmap as a pd series, ideal highlight length in seconds
output: highlight data consisting of discrete segments to be incldued in the highlight, as a list.
debug: print the threshold found and corresponding highlight length in each iteration

sample importance heatmap: read from `output/importance_score_pickle.pkl`

highlight schema:
```json
[
  {
    "start_seconds": 117.5,
    "end_seconds": 122.5,
    "duration": 5.0,
    "dominant_signal": "kills"
  }
]
```

Note: source/change_type/change_delta are not available here — only the summed importance score
is known at this stage. Use annotate_segments() with signal_df to get dominant_signal per segment.
"""

import logging
import pickle

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def merge_and_prune(highlight_segments, min_seg_duration=0.5, min_gap=3.0):
    """
    Merge two segments of small in-btw gap, and prune segments of too short duration.
    return the processed highlight segemnts
    """
    # Pass 1: merge segments with small gaps
    merged = []
    for segment in highlight_segments:
        if merged:
            last_segment = merged[-1]
            gap = segment["start_seconds"] - last_segment["end_seconds"]
            if gap <= min_gap:
                last_segment["end_seconds"] = segment["end_seconds"]
                src_a = last_segment.get("source", [])
                src_b = segment.get("source", [])
                if isinstance(src_a, str):
                    src_a = [src_a]
                if isinstance(src_b, str):
                    src_b = [src_b]
                last_segment["source"] = list(set(src_a + src_b))
                merged[-1] = last_segment
                continue
        merged.append(segment)

    # Pass 2: prune short segments
    result = [
        seg
        for seg in merged
        if seg["end_seconds"] - seg["start_seconds"] >= min_seg_duration
    ]

    for seg in result:
        seg["duration"] = seg["end_seconds"] - seg["start_seconds"]

    return result


def extract_segments(
    score: pd.Series, threshold: float, resolution_sec: float | None = None
) -> list:
    """
    Extract contiguous time segments where score > threshold.

    Args:
        score: pd.Series with float time index (seconds), values = importance score
        threshold: water level θ
        resolution_sec: time grid step in seconds; if provided, segment boundaries are
                        extended by half a step so each sample covers its full interval.
                        Inferred from median index diff if None.

    Returns:
        List of {"start_seconds", "end_seconds", "duration"}
    """
    if resolution_sec is None:
        diffs = np.diff(score.index.to_numpy())
        resolution_sec = float(np.median(diffs)) if len(diffs) > 0 else 0.0
    half_step = resolution_sec / 2.0

    above = (score > threshold).to_numpy()
    times = score.index.to_numpy()

    segments = []
    in_seg = False
    seg_start: float = 0.0

    for i, (t, a) in enumerate(zip(times, above)):
        if a and not in_seg:
            seg_start = float(t) - half_step
            in_seg = True
        elif not a and in_seg:
            seg_end = float(times[i - 1]) + half_step
            segments.append(
                {"start_seconds": max(0.0, seg_start), "end_seconds": seg_end}
            )
            in_seg = False

    if in_seg:
        segments.append(
            {
                "start_seconds": max(0.0, seg_start),
                "end_seconds": float(times[-1]) + half_step,
            }
        )

    for seg in segments:
        seg["duration"] = seg["end_seconds"] - seg["start_seconds"]

    return segments


# todo improve this
def annotate_segments(segments: list, signal_df: pd.DataFrame) -> list:
    """
    For each segment, add 'dominant_signal': the signal row with the highest mean
    score in that time window.

    Args:
        segments: list of {"start_seconds", "end_seconds", ...}
        signal_df: DataFrame (rows=signal names, columns=time in seconds)
    """
    for seg in segments:
        start, end = seg["start_seconds"], seg["end_seconds"]
        window = signal_df.loc[:, start:end]
        if window.empty or window.shape[1] == 0:
            seg["dominant_signal"] = None
        else:
            seg["dominant_signal"] = window.mean(axis=1).idxmax()
    return segments


def water_level_threshold(
    score: pd.Series,
    target_seconds: float,
    tolerance: float = 2.0,
    max_iter: int = 60,
    merge_gap: float = 3.0,
    min_duration: float = 0.25,
    signal_df: pd.DataFrame | None = None,
    postprocess_fn=None,
    debug: bool = True,
) -> tuple:
    """
    Binary-search for water level θ such that total highlight duration ≈ target_seconds.

    Args:
        score:          1D importance score, pd.Series (index = time in seconds)
        target_seconds: desired total highlight duration in seconds
        tolerance:      stop when |actual_duration - target| <= tolerance
        max_iter:       max binary search iterations
        merge_gap:      merge segments with gap <= this many seconds
        min_duration:   drop segments shorter than this
        signal_df:      if provided, annotate each segment with its dominant signal
        postprocess_fn: optional callable(segments) → segments applied after merge_and_prune
                        in each iteration (e.g. VAD boundary extension). The returned
                        duration is what the binary search optimises against.
        debug:          print iteration info

    Returns:
        (segments, theta) — list of highlight dicts and the found threshold
    """
    resolution_sec = (
        float(np.median(np.diff(score.index.to_numpy()))) if len(score) > 1 else 0.0
    )

    lo = float(score.min())
    hi = float(score.max())

    def _evaluate(segs):
        segs = merge_and_prune(segs, min_duration, merge_gap)
        if postprocess_fn is not None:
            segs = postprocess_fn(segs)
        return segs

    # Edge case: even at min threshold total < target → warn and return all
    segs_at_min = _evaluate(extract_segments(score, lo, resolution_sec))
    total_at_min = sum(s["duration"] for s in segs_at_min)
    if total_at_min < target_seconds:
        logger.warning(
            "Even at minimum threshold (%.4f), total duration %.1fs < target %.1fs. "
            "Returning all segments.",
            lo,
            total_at_min,
            target_seconds,
        )
        if signal_df is not None:
            annotate_segments(segs_at_min, signal_df)
        return segs_at_min, lo

    theta = (lo + hi) / 2.0
    final_segments = []

    # binary search
    for i in range(max_iter):
        theta = (lo + hi) / 2.0
        candidate = _evaluate(extract_segments(score, theta, resolution_sec))
        total = sum(s["duration"] for s in candidate)

        if debug:
            print(
                f"  iter {i + 1:>3}: θ={theta:.4f}  total={total:.1f}s  "
                f"target={target_seconds:.1f}s  segments={len(candidate)}"
            )

        final_segments = candidate

        if abs(total - target_seconds) <= tolerance:
            break

        if total > target_seconds:
            lo = theta  # too much → raise water level
        else:
            hi = theta  # too little → lower water level

    if signal_df is not None:
        annotate_segments(final_segments, signal_df)

    actual_total = sum(s["duration"] for s in final_segments)
    logger.info(
        "Water-level threshold: θ=%.4f → %d segments, total=%.1fs (target=%.1fs)",
        theta,
        len(final_segments),
        actual_total,
        target_seconds,
    )
    return final_segments, theta


if __name__ == "__main__":
    import os

    pickle_path = "outputs/importance_score_pickle.pkl"
    if not os.path.exists(pickle_path):
        print(
            f"Pickle not found at {pickle_path}. Generate it from heatmap.ipynb first."
        )
        exit(1)

    with open(pickle_path, "rb") as f:
        data = pickle.load(f)

    # Support two formats:
    #   (a) plain pd.Series  — just the importance score
    #   (b) dict with keys "importance_score" and optionally "signal_df"
    if isinstance(data, pd.Series):
        importance_score = data
        signal_df = None
    elif isinstance(data, dict):
        importance_score = data["importance_score"]
        signal_df = data.get("signal_df", None)
    else:
        raise ValueError(f"Unexpected pickle type: {type(data)}")

    video_duration = importance_score.index[-1]
    target = video_duration * 0.10  # aim for ~12% of video as highlights

    print(f"Video duration: {video_duration:.1f}s")
    print(
        f"Target highlight duration: {target:.1f}s ({target / video_duration * 100:.1f}% of video)"
    )
    print()

    segments, theta = water_level_threshold(
        importance_score,
        target_seconds=target,
        tolerance=2.0,
        merge_gap=3.0,
        min_duration=1.0,
        signal_df=signal_df,
        debug=True,
    )

    print(f"\nFinal threshold θ = {theta:.4f}")
    print(f"Selected {len(segments)} segments:")
    total = 0.0
    for i, seg in enumerate(segments):
        dom = seg.get("dominant_signal", "?")
        print(
            f"  [{i + 1:>2}] {seg['start_seconds']:7.1f}s – {seg['end_seconds']:7.1f}s  "
            f"({seg['duration']:.1f}s)  dominant={dom}"
        )
        total += seg["duration"]
    print(f"\nTotal: {total:.1f}s  ({total / video_duration * 100:.1f}% of video)")

    # save the segments to a json file
    import json

    output_path = "outputs/water_highlights.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(segments, f, indent=4)
    print(f"\nSaved {len(segments)} segments to {output_path}")
