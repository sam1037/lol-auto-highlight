"""
Runs main.py for each video in data/raw_footage (or specified files),
saves outputs to data/saved_output, and generates CV feature visualizations.
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).parent.parent.resolve()
DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "raw_footage" / "unprocessed"
PROCESSED_DIR = REPO_ROOT / "data" / "raw_footage" / "processed"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "output"


def run_video(video_path: Path, output_dir: Path, quiet: bool):
    output_dir.mkdir(parents=True, exist_ok=True)
    video_name = video_path.stem

    logger.info(f"{'=' * 60}")
    logger.info(f"Processing: {video_path.name}")
    logger.info(f"{'=' * 60}")

    # Run main.py
    cmd = [
        "uv",
        "run",
        str(REPO_ROOT / "src" / "main.py"),
        "--input_video",
        str(video_path),
        "--output-dir",
        str(output_dir),
        "--visualize-cv",
    ]
    if quiet:
        cmd.append("--quiet")

    result = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if result.returncode != 0:
        logger.error(
            f"main.py failed for {video_path.name} (exit code {result.returncode})"
        )
        return False

    # Run visualize_features.py on the saved cv_features JSON
    cv_features_path = output_dir / f"{video_name}_cv_features.json"
    viz_output_path = output_dir / f"{video_name}_cv_analysis.png"

    if cv_features_path.exists():
        logger.info(f"Generating visualization for {cv_features_path.name}...")
        viz_cmd = [
            "uv",
            "run",
            str(REPO_ROOT / "scripts" / "visualize_features.py"),
            str(cv_features_path),
            "--output",
            str(viz_output_path),
            "--no-show",
        ]
        viz_result = subprocess.run(viz_cmd, cwd=str(REPO_ROOT))
        if viz_result.returncode != 0:
            logger.warning(f"Visualization failed for {video_path.name}")
        else:
            logger.info(f"Visualization saved to {viz_output_path}")
    else:
        logger.warning(
            f"CV features file not found, skipping visualization: {cv_features_path}"
        )

    # Move video to processed dir
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    dest = PROCESSED_DIR / video_path.name
    video_path.rename(dest)
    logger.info(f"Moved {video_path.name} -> {dest}")

    return True


def main():
    parser = argparse.ArgumentParser(
        description="Batch pipeline runner for gameplay highlight generation"
    )
    parser.add_argument(
        "videos",
        nargs="*",
        type=str,
        help="Video file paths to process. If omitted, processes all .mp4 files in data/raw_footage.",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress main.py terminal output (logs to file only)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    if args.videos:
        video_paths = [Path(v) for v in args.videos]
    else:
        video_paths = sorted(DEFAULT_INPUT_DIR.glob("*.mp4"))
        if not video_paths:
            logger.error(f"No .mp4 files found in {DEFAULT_INPUT_DIR}")
            sys.exit(1)

    logger.info(f"Found {len(video_paths)} video(s) to process")

    success, failed = 0, []
    for video_path in video_paths:
        if not video_path.exists():
            logger.error(f"File not found: {video_path}")
            failed.append(str(video_path))
            continue
        ok = run_video(video_path, output_dir, args.quiet)
        if ok:
            success += 1
        else:
            failed.append(str(video_path))

    logger.info(f"{'=' * 60}")
    logger.info(f"Done. {success}/{len(video_paths)} succeeded.")
    if failed:
        logger.warning(f"Failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
