# Command-line entry point: parse flags, build the Config and RunOptions, set up
# logging, then hand everything to pipeline.run_pipeline.

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

from lol_highlight.config import Config, get_config, list_configs
from lol_highlight.filters.score.filter import HIGHLIGHT_ALGO_VERSION
from lol_highlight.pipeline import RunOptions, make_run_paths, run_pipeline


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


def _parse_duration(text: str) -> float:
    """'90' → 90.0, '1:30' → 90.0"""
    if ":" in text:
        minutes, seconds = text.split(":")
        return int(minutes) * 60 + float(seconds)
    return float(text)


def _setup_logging(log_file: Path, quiet: bool) -> None:
    """File + console handlers on the root logger; modules log via getLogger(__name__)."""
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    if not quiet:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Automatic Gameplay Highlight Clipper")
    parser.add_argument(
        "-i",
        "--input_video",
        type=str,
        default=None,
        help=(
            "Input gameplay video: a local file or a URL. Optional when both "
            "--cv-features and --vad-data are given; the cut is then skipped."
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
        help="Path to log file (default: {run dir}/{prefix}_{N}.log)",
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
    parser.add_argument(
        "--no-viz",
        dest="visualize",
        action="store_false",
        help="Skip all plots (CV analysis, heatmap, signal distributions, template matching)",
    )
    parser.add_argument(
        "--no-cut",
        "-sv",
        "--skip-video",
        dest="no_cut",
        action="store_true",
        help="Skip cutting the highlight video (everything else still runs)",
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
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    # Resolve the config preset, then apply CLI overrides (presets are frozen)
    try:
        config: Config = get_config(args.config)
    except ValueError as e:
        parser.error(str(e))
    config = _apply_cli_overrides(config, args)

    if args.input_video is None and not (args.cv_features and args.vad_data):
        parser.error(
            "-i/--input_video is required unless both --cv-features and --vad-data are given"
        )

    options = RunOptions(
        source=args.input_video,
        output_dir=Path(args.output_parent_dir),
        config=config,
        cv_features_path=Path(args.cv_features) if args.cv_features else None,
        vad_data_path=Path(args.vad_data) if args.vad_data else None,
        target_duration_sec=_parse_duration(args.duration) if args.duration else None,
        cut=not args.no_cut,
        visualize=args.visualize,
    )

    # The run folder is made here, so the log file can live in it too
    paths = make_run_paths(options)
    paths.run_dir.mkdir(parents=True, exist_ok=True)
    if args.log_file:
        log_file = Path(args.log_file)
    else:
        n = 1
        while (log_file := paths.file(f"{n}.log")).exists():
            n += 1
    _setup_logging(log_file, args.quiet)

    logger = logging.getLogger(__name__)
    logger.info("Starting Automatic Gameplay Highlight Clipper")
    logger.info(f"[!] using highlight algorithm version: {HIGHLIGHT_ALGO_VERSION}")
    logger.info(f"Input video: {options.source}")
    logger.info(f"Output directory: {paths.run_dir}")
    logger.info(f"Logging to: {log_file}")
    logger.info(f"Algorithm config: '{config.name}'")
    if options.target_duration_sec is not None:
        logger.info(
            f"highlight mode: target duration = {options.target_duration_sec:.0f}s"
        )
    elif config.score.threshold is not None:
        logger.info(f"highlight mode: fixed threshold = {config.score.threshold}")
    else:
        logger.info(f"highlight mode: target ratio = {config.score.target_ratio:.0%}")
    if options.source is None:
        logger.info("No input video given: running from extracted data, no cut.")
    logger.info("=" * 30)

    try:
        run_pipeline(options, paths)
    except (FileNotFoundError, ValueError) as e:
        logger.error(str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
