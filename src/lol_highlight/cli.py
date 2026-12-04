# This file shall take a lol gameplay video as input, and use the modules we have built to create highlights.

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import replace

from lol_highlight.config import Config, get_config, list_configs
from lol_highlight.filters import vad
from lol_highlight.filters.clean import process_timeseries
from lol_highlight.filters.cut import cut_video_smartcut
from lol_highlight.filters.cv_features.filter import extract_features
from lol_highlight.filters.score.filter import (
    HIGHLIGHT_ALGO_VERSION,
    heatmap_highlight_selector,
)


def _apply_cli_overrides(config: Config, args: argparse.Namespace) -> Config:
    """Return a copy of the preset with every CLI flag that was given applied."""
    cv = config.cv
    if args.cv_workers is not None:
        cv = replace(cv, workers=args.cv_workers)

    vad_settings = config.vad
    if args.vad_speech_pad_ms is not None:
        vad_settings = replace(vad_settings, speech_pad_ms=args.vad_speech_pad_ms)
    if args.vad_min_silence_ms is not None:
        vad_settings = replace(vad_settings, min_silence_ms=args.vad_min_silence_ms)

    score = config.score
    if args.target_ratio is not None:
        score = replace(score, target_ratio=args.target_ratio, threshold=None)
    if args.threshold is not None:
        score = replace(score, threshold=args.threshold)

    return replace(config, cv=cv, vad=vad_settings, score=score)


def main() -> None:
    overall_start_time = time.time()

    # 1. parse args and configure logger
    parser = argparse.ArgumentParser(description="Automatic Gameplay Highlight Clipper")
    parser.add_argument(
        "-i",
        "--input_video",
        type=str,
        default=None,
        help=(
            "Path to the input gameplay video file. Optional when both --cv-features "
            "and --vad-data are given; the video-cutting step is then skipped."
        ),
    )
    parser.add_argument(
        "-o",
        "--output-parent-dir",
        type=str,
        default="outputs",
        help="Parent directory for output; a timestamped subdirectory is created inside (default: outputs)",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Path to log file (default: output/logs/{video_name}_{N}.log)",
    )
    parser.add_argument(
        "--cv-workers",
        type=int,
        default=None,
        help="Number of parallel workers for CV feature extraction (default: from --config, 4)",
    )
    parser.add_argument(
        "--vad-speech-pad-ms",
        type=int,
        default=None,
        help="Padding added around each detected speech segment in ms "
        "(default: from --config, 100)",
    )
    parser.add_argument(
        "--vad-min-silence-ms",
        type=int,
        default=None,
        help="Minimum silence duration to split speech segments in ms "
        "(default: from --config, 600)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress terminal output (log to file only)",
    )

    # Options for saving intermediate data
    parser.add_argument(
        "--save-cv-features",
        action="store_true",
        default=True,
        help="Save CV features to JSON (default: True)",
    )
    parser.add_argument(
        "--save-vad-features",
        action="store_true",
        default=True,
        help="Save VAD data to JSON (default: True)",
    )
    parser.add_argument(
        "--no-save-cv-features",
        action="store_false",
        dest="save_cv_features",
        help="Don't save CV features",
    )
    parser.add_argument(
        "--save-event-timeline",
        action="store_true",
        default=True,
        help="Save VLM event timeline to JSON (default: True)",
    )
    parser.add_argument(
        "--no-save-event-timeline",
        action="store_false",
        dest="save_event_timeline",
        help="Don't save event timeline",
    )
    parser.add_argument(
        "--visualize-cv",
        default=True,
        action="store_true",
        help="Generate visualization plots for CV features",
    )
    parser.add_argument(
        "--visualize-heatmap",
        action="store_true",
        default=True,
        help="Save heatmap + importance score plot after highlight selection",
    )
    parser.add_argument(
        "--visualize-template-matching",
        action="store_true",
        default=True,
        help="Save template matching ROI visualization (default: True)",
    )
    parser.add_argument(
        "--no-visualize-template-matching",
        dest="visualize_template_matching",
        action="store_false",
        help="Skip template matching visualization",
    )

    parser.add_argument(
        "-sv",
        "--skip-video",
        action="store_true",
        default=False,
        help="Skip cutting the highlight video (steps 1-3 still run; only the final cut is skipped)",
    )

    # Pre-computed data — skip extraction if provided
    parser.add_argument(
        "--cv-features",
        type=str,
        default=None,
        help="Path to existing CV features JSON (skips CV extraction)",
    )
    parser.add_argument(
        "--vad-data",
        type=str,
        default=None,
        help="Path to existing VAD data JSON (skips VAD extraction)",
    )

    # Algorithm configuration preset
    parser.add_argument(
        "--config",
        type=str,
        default="default",
        metavar="NAME",
        help=(
            "Named preset with the settings for every filter (signal weights, smoothing, "
            "segment parameters, default highlight length, CV and VAD settings). "
            "Flags such as -r/-d/-t, --cv-workers and --vad-* override it. "
            f"Available: {', '.join(list_configs())}. "
            "(default: default)"
        ),
    )

    # Highlight selection mode — mutually exclusive
    highlight_mode = parser.add_mutually_exclusive_group()
    highlight_mode.add_argument(
        "-r",
        "--target-ratio",
        type=float,
        default=None,
        metavar="RATIO",
        help="Target highlight duration as a fraction of video length (e.g. 0.10 for 10%%). "
        "Uses water-level binary search.",
    )
    highlight_mode.add_argument(
        "-d",
        "--duration",
        type=str,
        default=None,
        metavar="DURATION",
        help="Target highlight duration as seconds (e.g. 90) or mm:ss (e.g. 1:30). "
        "Uses water-level binary search.",
    )
    highlight_mode.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=None,
        metavar="THETA",
        help="Fixed importance threshold — include every moment with score > THETA. "
        "Skips binary search. Default: the preset's target ratio (0.45) "
        "if no -r/-d/-t is given.",
    )

    args = parser.parse_args()

    # Resolve the config preset, then apply CLI overrides (presets are frozen)
    try:
        config: Config = get_config(args.config)
    except ValueError as e:
        parser.error(str(e))
    config = _apply_cli_overrides(config, args)

    # Parse --duration into seconds
    target_seconds: float | None = None
    if args.duration is not None:
        if ":" in args.duration:
            parts = args.duration.split(":")
            target_seconds = int(parts[0]) * 60 + float(parts[1])
        else:
            target_seconds = float(args.duration)

    # Highlight length: -d (seconds) > threshold > target ratio
    # (only one of -r/-d/-t can be given; without any, the preset's target_ratio is used)
    target_ratio: float | None = None
    threshold: float | None = None
    if target_seconds is None:
        if config.score.threshold is not None:
            threshold = config.score.threshold
        else:
            target_ratio = config.score.target_ratio

    # Without a video, run from pre-extracted data only (no cutting)
    if args.input_video is None:
        if not (args.cv_features and args.vad_data):
            parser.error(
                "-i/--input_video is required unless both --cv-features and --vad-data are given"
            )
        if not args.skip_video:
            print(
                "No input video given: running from extracted data, skipping the video-cutting step."
            )
            args.skip_video = True

    # Run name: the video's file name, or the CV features file name when there is no video
    name_source = args.input_video or args.cv_features
    video_basename = os.path.splitext(os.path.basename(name_source))[0]
    short_prefix = video_basename[:5]

    # Build output subdirectory: output/z{DDMM_HHmm}_{video_name}
    timestamp = time.strftime("%d%m_%H%M")
    args.output_parent_dir = os.path.join(
        args.output_parent_dir,
        f"z{timestamp}_v{HIGHLIGHT_ALGO_VERSION}_{video_basename}",
    )

    os.makedirs(args.output_parent_dir, exist_ok=True)

    # Check video codec — smartcut only supports H.264 (it seems).
    # Only needed when the video will actually be cut.
    if not args.skip_video:
        try:
            codec = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=codec_name",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    args.input_video,
                ],
                text=True,
            ).strip()
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            print(f"Error: could not determine video codec: {e}")
            sys.exit(1)

        if codec != "h264":
            print(
                f"Error: unsupported video codec '{codec}'. Only H.264 (h264) is supported at the moment."
            )
            sys.exit(1)

    # Configure logging to both file and terminal
    # log_dir = os.path.join(args.output_parent_dir, "logs")
    log_dir = args.output_parent_dir
    os.makedirs(log_dir, exist_ok=True)

    if args.log_file:
        log_file = args.log_file
    else:
        # Generate log filename with video name and handle duplicates
        log_counter = 1
        log_file = os.path.join(log_dir, f"{short_prefix}_{log_counter}.log")
        while os.path.exists(log_file):
            log_counter += 1
            log_file = os.path.join(log_dir, f"{short_prefix}_{log_counter}.log")

    # Clear any existing handlers from the root logger
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(logging.INFO)

    # Create formatters and handlers
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    # File handler
    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    # Console handler (optional)
    if not args.quiet:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

    logger = logging.getLogger(__name__)

    logger.info("Starting Automatic Gameplay Highlight Clipper")
    logger.info(f"[!] using highlight algorithm version: {HIGHLIGHT_ALGO_VERSION}")
    logger.info(f"Input video: {args.input_video}")
    logger.info(f"Output directory: {args.output_parent_dir}")
    logger.info(f"Logging to: {log_file}")
    if target_ratio is not None:
        logger.info(f"highlight mode: target ratio = {target_ratio:.0%}")
    elif target_seconds is not None:
        logger.info(
            f"highlight mode: target duration = {target_seconds:.0f}s ({args.duration})"
        )
    else:
        logger.info(f"highlight mode: fixed threshold = {threshold}")
    logger.info("=" * 30)

    # Step 2: process the video to understand it: merged event timeline, timeseries feature data etc.
    # TODO remove event timeline cuz no longer in use
    logger.info("Step 2.1: Processing video to generate event timeline...")
    step2_start_time = time.time()
    local_file_path = args.input_video
    # not using qwen timeline at the moment
    # merged_event_timeline = split_and_process_video(local_file_path, chunk_duration=65, overlap=0)
    merged_event_timeline = []
    step2_duration = time.time() - step2_start_time
    logger.info(f"Step 2.1 completed in {step2_duration:.2f} seconds")

    # Save event timeline if requested
    if args.save_event_timeline and merged_event_timeline:
        event_timeline_path = os.path.join(
            args.output_parent_dir, f"{short_prefix}_event_timeline.json"
        )
        with open(event_timeline_path, "w") as f:
            json.dump(merged_event_timeline, f, indent=2)
        logger.info(f"✓ Event timeline saved to {event_timeline_path}")

    logger.info("Step 2.2: Processing video to get timeseries feature data...")
    step2_1_start_time = time.time()
    if args.cv_features:
        logger.info(f"Loading pre-computed CV features from {args.cv_features}")
        with open(args.cv_features) as f:
            cv_feature_data = json.load(f)
        step2_2_duration = time.time() - step2_1_start_time
        logger.info(
            f"Step 2.2 completed in {step2_2_duration:.2f} seconds (loaded from file)"
        )
    else:
        cv_feature_data = extract_features(
            local_file_path,
            sample_interval_sec=config.cv.sample_interval_sec,
            n_workers=config.cv.workers,
            visualize_template_matching=args.visualize_template_matching,
            output_dir=args.output_parent_dir,
        )
        cv_feature_data = process_timeseries(cv_feature_data)
        step2_2_duration = time.time() - step2_1_start_time
        logger.info(f"Step 2.2 completed in {step2_2_duration:.2f} seconds")

    # vad
    logger.info("Step 2.3: Voice activity detection...")
    vad_start_time = time.time()
    if args.vad_data:
        logger.info(f"Loading pre-computed VAD data from {args.vad_data}")
        with open(args.vad_data) as f:
            vad_data = json.load(f)
        vad_duration = time.time() - vad_start_time
        logger.info(
            f"Step 2.3 completed in {vad_duration:.2f} seconds (loaded from file)"
        )
    else:
        vad_data = vad.detect_speech_timestamps(
            source_video_path=local_file_path,
            speech_pad_ms=config.vad.speech_pad_ms,
            min_silence_duration_ms=config.vad.min_silence_ms,
        )
        if args.save_vad_features and vad_data:
            vad_data_path = os.path.join(
                args.output_parent_dir, f"{short_prefix}_vad_data.json"
            )
            with open(vad_data_path, "w") as f:
                json.dump(vad_data, f, indent=2)
            logger.info(f"✓ VAD data saved to {vad_data_path}")
        vad_duration = time.time() - vad_start_time
        logger.info(f"Step 2.3 completed in {vad_duration:.2f} seconds")

    # Save CV features if requested
    if args.save_cv_features and cv_feature_data:
        cv_features_path = os.path.join(
            args.output_parent_dir, f"{short_prefix}_cv_features.json"
        )
        with open(cv_features_path, "w") as f:
            json.dump(cv_feature_data, f, indent=2)
        logger.info(f"✓ CV features saved to {cv_features_path}")

    # Visualize CV features if requested
    if args.visualize_cv and cv_feature_data:
        logger.info("Generating CV feature visualizations...")
        viz_start = time.time()
        viz_output_path = os.path.join(
            args.output_parent_dir, f"{short_prefix}_cv_analysis.png"
        )
        try:
            from lol_highlight.viz.plots import plot_feature_analysis

            plot_feature_analysis(
                cv_feature_data, output_path=viz_output_path, show_plot=False
            )
            viz_duration = time.time() - viz_start
            logger.info(
                f"✓ Visualization saved to {viz_output_path} ({viz_duration:.2f}s)"
            )
        except ImportError:
            logger.warning("visualization module not available, skipping visualization")
        except Exception as e:
            logger.error(f"Failed to generate visualization: {e}")

    # 3. call highlight algorithm to get segments of interest
    logger.info("Step 3: Running highlight selection algorithm...")
    step3_start_time = time.time()
    weighted_df = smoothed_df = importance_score = theta = None
    logger.info(f"Algorithm config: '{config.name}'")
    result = heatmap_highlight_selector(
        cv_features_data=cv_feature_data,
        vad_data=vad_data,
        target_duration_ratio=target_ratio,
        target_seconds=target_seconds,
        threshold=threshold,
        signal_importances=config.score.signal_importances,
        kernel_params=config.score.kernel_params,
        normalization_percentile=config.score.normalization_percentile,
        merge_gap=config.score.merge_gap,
        min_duration=config.score.min_duration,
        extend_vad_boundaries=config.score.extend_vad_boundaries,
        return_intermediates=args.visualize_heatmap,
    )
    if args.visualize_heatmap:
        interesting_segments, weighted_df, smoothed_df, importance_score, theta = result
    else:
        interesting_segments = result
    step3_duration = time.time() - step3_start_time
    logger.info(f"Step 3 completed in {step3_duration:.2f} seconds")
    logger.info(f"Found {len(interesting_segments)} interesting segments")

    # Heatmap visualization
    if args.visualize_heatmap:
        logger.info("Generating heatmap visualization...")
        try:
            from lol_highlight.viz.plots import (
                plot_heatmap_analysis,
                plot_signal_distributions,
            )

            plot_heatmap_analysis(
                weighted_df,
                smoothed_df,
                importance_score,
                segments=interesting_segments,
                output_path=os.path.join(
                    args.output_parent_dir, f"{short_prefix}_heatmap_analysis.png"
                ),
                show_plot=False,
                threshold=theta,
            )
            logger.info(f"✓ Heatmap analysis saved to {args.output_parent_dir}")

            plot_signal_distributions(
                weighted_df,
                output_path=os.path.join(
                    args.output_parent_dir, f"{short_prefix}_signal_distributions.png"
                ),
                show_plot=False,
            )
            logger.info(f"✓ Signal distributions saved to {args.output_parent_dir}")
        except Exception as e:
            logger.error(f"Failed to generate heatmap visualization: {e}")

    # Save selected highlights
    highlights_path = os.path.join(
        args.output_parent_dir, f"{short_prefix}_highlights.json"
    )
    with open(highlights_path, "w") as f:
        json.dump(interesting_segments, f, indent=2)
    logger.info(f"✓ Selected highlights saved to {highlights_path}")

    # Save algorithm config used for this run
    config_path = os.path.join(
        args.output_parent_dir, f"{short_prefix}_algo_config.json"
    )
    with open(config_path, "w") as f:
        json.dump(config.to_json(), f, indent=2)
    logger.info(f"✓ Algorithm config saved to {config_path}")

    # 4. call cutter module to cut the video and save to output
    step4_duration = 0.0
    output_video_path = os.path.join(
        args.output_parent_dir, f"{short_prefix}_highlighted.mp4"
    )
    if args.skip_video:
        logger.info("Step 4: Skipped (--skip-video)")
    else:
        logger.info("Step 4: Cutting and concatenating video segments...")
        step4_start_time = time.time()
        cut_video_smartcut(local_file_path, interesting_segments, output_video_path)
        step4_duration = time.time() - step4_start_time
        logger.info(f"Step 4 completed in {step4_duration:.2f} seconds")

    overall_duration = time.time() - overall_start_time
    if not args.skip_video:
        logger.info(f"✓ Highlighted video saved to {output_video_path}")
    logger.info("=" * 60)
    logger.info(
        f"TOTAL EXECUTION TIME: {overall_duration:.2f} seconds ({overall_duration / 60:.2f} minutes)"
    )
    logger.info(
        f"  - VLM event extraction: {step2_duration:.2f}s ({step2_duration / overall_duration * 100:.1f}%)"
    )
    logger.info(
        f"  - CV feature extraction: {step2_2_duration:.2f}s ({step2_2_duration / overall_duration * 100:.1f}%)"
    )
    logger.info(
        f"  - VAD: {vad_duration:.2f}s ({vad_duration / overall_duration * 100:.1f}%)"
    )
    logger.info(
        f"  - Highlight selection: {step3_duration:.2f}s ({step3_duration / overall_duration * 100:.1f}%)"
    )
    logger.info(
        f"  - Video cutting: {step4_duration:.2f}s ({step4_duration / overall_duration * 100:.1f}%)"
    )
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
