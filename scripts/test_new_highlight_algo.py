"""
Smoke test for the heatmap-based highlight selector.

Loads existing CV features + VAD JSON, runs the pipeline, and validates output.
"""

import json
import os
import sys

from lol_highlight.config import get_config
from lol_highlight.filters.score.filter import heatmap_highlight_selector

VALID_SIGNALS = {"gold", "health", "minion", "kills", "deaths", "assists", "vad"}


def run_test(cv_path: str, vad_path: str | None, target_ratio: float = 0.10):
    print(f"Loading CV features: {cv_path}")
    with open(cv_path) as f:
        cv_data = json.load(f)

    vad_data = None
    if vad_path and os.path.exists(vad_path):
        print(f"Loading VAD data: {vad_path}")
        with open(vad_path) as f:
            vad_data = json.load(f)
    else:
        print("No VAD data provided or file not found, running without VAD.")

    video_duration = cv_data.get("metadata", {}).get("video_duration", 0.0)
    if video_duration == 0.0:
        # Infer from max frame key, same fallback as the module
        fps = cv_data.get("metadata", {}).get("fps", 30.0)
        all_frames = []
        for key in cv_data:
            if key == "metadata":
                continue
            rates = cv_data[key].get("rates", {})
            all_frames.extend(int(k) for k in rates)
        if all_frames:
            video_duration = max(all_frames) / fps
    target_seconds = video_duration * target_ratio
    print(f"Video duration: {video_duration:.1f}s")
    print(f"Target highlight: {target_seconds:.1f}s ({target_ratio * 100:.0f}%)")
    print()

    settings = get_config("default").score
    segments = heatmap_highlight_selector(
        cv_data,
        vad_data=vad_data,
        target_duration_ratio=target_ratio,
        signal_importances=settings.signal_importances,
        kernel_params=settings.kernel_params,
    )

    # ── Validate ────────────────────────────────────────────────────────
    errors = []

    if not isinstance(segments, list):
        errors.append(f"Expected list, got {type(segments)}")
        print_errors(errors)
        return

    if len(segments) == 0:
        errors.append("No segments returned")
        print_errors(errors)
        return

    total_duration = 0.0
    for i, seg in enumerate(segments):
        # Required keys
        for key in ("start_seconds", "end_seconds", "duration"):
            if key not in seg:
                errors.append(f"Segment {i}: missing key '{key}'")

        if "start_seconds" in seg and "end_seconds" in seg:
            if seg["end_seconds"] <= seg["start_seconds"]:
                errors.append(
                    f"Segment {i}: end ({seg['end_seconds']}) <= start ({seg['start_seconds']})"
                )

        if "duration" in seg:
            if seg["duration"] <= 0:
                errors.append(f"Segment {i}: duration <= 0 ({seg['duration']})")
            total_duration += seg["duration"]

        # dominant_signal should be present and valid
        if "dominant_signal" not in seg:
            errors.append(f"Segment {i}: missing 'dominant_signal'")
        elif (
            seg["dominant_signal"] is not None
            and seg["dominant_signal"] not in VALID_SIGNALS
        ):
            errors.append(
                f"Segment {i}: unknown dominant_signal '{seg['dominant_signal']}'"
            )

        # No overlap with previous segment
        if i > 0 and "start_seconds" in seg:
            prev_end = segments[i - 1].get("end_seconds", 0)
            if seg["start_seconds"] < prev_end - 0.01:  # small tolerance
                errors.append(
                    f"Segment {i}: overlaps with previous "
                    f"(start={seg['start_seconds']:.1f} < prev_end={prev_end:.1f})"
                )

    # Total duration check
    if video_duration > 0:
        ratio_actual = total_duration / video_duration
        # Allow some slack — the binary search has a tolerance param
        if abs(total_duration - target_seconds) > max(10.0, target_seconds * 0.3):
            errors.append(
                f"Total duration {total_duration:.1f}s far from target {target_seconds:.1f}s"
            )

    # ── Print results ───────────────────────────────────────────────────
    print(f"Selected {len(segments)} segments:")
    for i, seg in enumerate(segments):
        dom = seg.get("dominant_signal", "?")
        print(
            f"  [{i + 1:>2}] {seg['start_seconds']:7.1f}s - {seg['end_seconds']:7.1f}s  "
            f"({seg['duration']:5.1f}s)  dominant={dom}"
        )

    print(f"\nTotal: {total_duration:.1f}s", end="")
    if video_duration > 0:
        print(f"  ({total_duration / video_duration * 100:.1f}% of video)")
    else:
        print()

    print_errors(errors)


def print_errors(errors):
    if errors:
        print(f"\nFAILED — {len(errors)} error(s):")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)
    else:
        print("\nPASSED — all validations OK")


if __name__ == "__main__":
    # Use the bundled extracted data (no footage needed). Pass a video id to pick another one.
    video_id = sys.argv[1] if len(sys.argv) > 1 else "poppy"
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    base = os.path.join(data_dir, "cv_features")
    cv_path = os.path.join(base, f"{video_id}.json")
    vad_path = os.path.join(data_dir, "vad", f"{video_id}.json")

    if not os.path.exists(cv_path):
        print(f"Test data not found: {cv_path}")
        print("Available CV feature files:")
        for f in sorted(os.listdir(base)):
            if f.endswith(".json"):
                print(f"  {f[:-5]}")
        sys.exit(1)

    run_test(cv_path, vad_path)
