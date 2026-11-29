#!/usr/bin/env python3
"""
Highlight generator that accepts one or more video URLs as input.

Downloads the video(s), then runs the full highlight generation pipeline.

Usage:
    uv run scripts/highlight_from_url.py <URL> [options]
    uv run scripts/highlight_from_url.py <URL1> <URL2> <URL3> [options]
    uv run scripts/highlight_from_url.py <URL> -r 0.10
    uv run scripts/highlight_from_url.py <URL> -t 1.5 --skip-video
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import yt_dlp

COOKIES_PATH = "scripts/cookies.txt"
COOKIES_HELP = (
    f"Error: YouTube cookies file not found at {COOKIES_PATH}.\n"
    "YouTube often blocks downloads without a signed-in session. Export your browser's\n"
    "youtube.com cookies in Netscape format (e.g. with a 'Get cookies.txt' browser extension,\n"
    "or `yt-dlp --cookies-from-browser chrome --cookies scripts/cookies.txt`) and save them\n"
    f"to {COOKIES_PATH}. This file is gitignored; never commit it."
)


def require_cookies():
    if not os.path.exists(COOKIES_PATH):
        print(COOKIES_HELP, file=sys.stderr)
        sys.exit(1)

# TODO error handling: e.g. if fail in making highlight, remove the downloaded raw footage


def download_video_and_get_path(url, output_dir="data/raw_footage/", resolution="1080"):
    """
    Download a video from URL and return the path to the downloaded file.

    Args:
        url: Video URL (YouTube etc.)
        output_dir: Directory to save the video
        resolution: Resolution to download (default: 1080)

    Returns:
        Path to the downloaded video file
    """
    require_cookies()
    os.makedirs(output_dir, exist_ok=True)

    ydl_opts = {
        "format": f"bestvideo[height<={resolution}][ext=mp4][vcodec^=avc]+bestaudio[ext=m4a]/bestvideo[height<={resolution}][ext=mp4]+bestaudio[ext=m4a]/best[height<={resolution}][ext=mp4]/best",
        "outtmpl": os.path.join(output_dir, "%(title)s.%(ext)s"),
        "cookiefile": COOKIES_PATH,
        "remote_components": ["ejs:github"],
        "quiet": False,
        "writeinfojson": True,
        "skip_download": False,
    }

    try:
        print(f"📥 Downloading video from {url}...")
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            filename = ydl.prepare_filename(info)
            downloaded_path = os.path.join(output_dir, filename)

            # The actual file might be at this path
            if os.path.exists(downloaded_path):
                print(f"✓ Downloaded to: {downloaded_path}")
                return downloaded_path

            # Fallback: look for the most recently modified mp4 in the directory
            mp4_files = sorted(
                Path(output_dir).glob("*.mp4"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if mp4_files:
                downloaded_path = str(mp4_files[0])
                print(f"✓ Downloaded to: {downloaded_path}")
                return downloaded_path

            raise RuntimeError("Could not determine downloaded file path")

    except Exception as e:
        print(f"❌ Error downloading video: {e}")
        sys.exit(1)


def run_main_pipeline(video_path, main_args):
    """
    Run the main.py pipeline on the downloaded video.

    Args:
        video_path: Path to the video file
        main_args: List of additional arguments to pass to main.py
    """
    cmd = ["uv", "run", "lol-highlight", "-i", video_path] + main_args

    print("\n🎬 Starting highlight generation pipeline...")
    print(f"   Command: {' '.join(cmd)}\n")

    try:
        result = subprocess.run(cmd, check=False)
        return result.returncode
    except Exception as e:
        print(f"❌ Error running pipeline: {e}")
        return 1


def main():
    parser = argparse.ArgumentParser(
        description="Download a video from URL and generate highlights",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single URL with default settings (50% ratio)
  uv run scripts/highlight_from_url.py "https://www.youtube.com/watch?v=..."

  # Single URL with target ratio
  uv run scripts/highlight_from_url.py "https://www.youtube.com/watch?v=..." -r 0.10

  # Multiple URLs (processed sequentially)
  uv run scripts/highlight_from_url.py "https://url1" "https://url2" "https://url3" -r 0.20

  # With fixed threshold (no binary search)
  uv run scripts/highlight_from_url.py "https://www.youtube.com/watch?v=..." -t 1.5

  # Skip video cutting (analysis only)
  uv run scripts/highlight_from_url.py "https://www.youtube.com/watch?v=..." --skip-video

  # Keep raw videos for multiple URLs
  uv run scripts/highlight_from_url.py "https://url1" "https://url2" --keep-raw
        """,
    )

    # Download options
    parser.add_argument(
        "urls",
        type=str,
        nargs="+",
        help="Video URL(s) (YouTube, etc.). Can specify multiple URLs.",
    )
    parser.add_argument(
        "--download-dir",
        type=str,
        default="data/raw_footage/",
        help="Directory to save downloaded video (default: data/raw_footage/)",
    )
    parser.add_argument(
        "--res",
        type=str,
        default="1080",
        help="Resolution to download (default: 1080)",
    )
    parser.add_argument(
        "--keep-raw",
        "-kr",
        action="store_true",
        default=False,
        help="Keep the downloaded raw footage (default: delete after processing)",
    )

    # Output options
    parser.add_argument(
        "-o",
        "--output-parent-dir",
        type=str,
        default="outputs",
        help="Parent directory for output; a timestamped subdirectory is created inside (default: outputs)",
    )

    # Highlight selection mode (mutually exclusive)
    highlight_mode = parser.add_mutually_exclusive_group()
    highlight_mode.add_argument(
        "-r",
        "--target-ratio",
        type=float,
        default=None,
        help="Target highlight duration as fraction of video (e.g. 0.10 for 10%%)",
    )
    highlight_mode.add_argument(
        "-d",
        "--duration",
        type=str,
        default=None,
        help="Target highlight duration as seconds or mm:ss format (e.g. 90 or 1:30)",
    )
    highlight_mode.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=None,
        help="Fixed importance threshold (skips binary search)",
    )

    # Pipeline options
    parser.add_argument(
        "-sv",
        "--skip-video",
        action="store_true",
        default=False,
        help="Skip video cutting (analysis only)",
    )
    parser.add_argument(
        "--cv-workers",
        type=int,
        default=4,
        help="Number of parallel workers for CV extraction (default: 4)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress terminal output (log to file only)",
    )

    # Visualization options
    parser.add_argument(
        "--visualize-cv",
        action="store_true",
        default=True,
        help="Generate CV feature visualizations",
    )
    parser.add_argument(
        "--visualize-heatmap",
        action="store_true",
        default=True,
        help="Generate heatmap visualization",
    )
    parser.add_argument(
        "--visualize-template-matching",
        action="store_true",
        default=True,
        help="Generate template matching ROI visualization",
    )
    parser.add_argument(
        "--no-visualize-cv",
        dest="visualize_cv",
        action="store_false",
        help="Skip CV visualizations",
    )
    parser.add_argument(
        "--no-visualize-heatmap",
        dest="visualize_heatmap",
        action="store_false",
        help="Skip heatmap visualization",
    )
    parser.add_argument(
        "--no-visualize-template-matching",
        dest="visualize_template_matching",
        action="store_false",
        help="Skip template matching visualization",
    )

    args = parser.parse_args()

    # Build arguments for main.py (reusable for all URLs)
    main_args = [
        "--output-parent-dir",
        args.output_parent_dir,
        "--cv-workers",
        str(args.cv_workers),
    ]

    if args.quiet:
        main_args.append("--quiet")

    if args.skip_video:
        main_args.append("--skip-video")

    if args.visualize_cv:
        main_args.append("--visualize-cv")
    else:
        main_args.append("--no-visualize-cv")

    if args.visualize_heatmap:
        main_args.append("--visualize-heatmap")
    else:
        main_args.append("--no-visualize-heatmap")

    if args.visualize_template_matching:
        main_args.append("--visualize-template-matching")
    else:
        main_args.append("--no-visualize-template-matching")

    # Add highlight selection mode
    if args.target_ratio is not None:
        main_args.extend(["-r", str(args.target_ratio)])
    elif args.duration is not None:
        main_args.extend(["-d", args.duration])
    elif args.threshold is not None:
        main_args.extend(["-t", str(args.threshold)])

    # Process each URL
    total_start_time = time.time()
    results = []
    overall_returncode = 0

    for idx, url in enumerate(args.urls, 1):
        print(f"\n{'=' * 60}")
        print(f"Processing video {idx}/{len(args.urls)}: {url}")
        print("=" * 60)

        # Download the video
        download_start_time = time.time()
        try:
            video_path = download_video_and_get_path(
                url,
                output_dir=args.download_dir,
                resolution=args.res,
            )
        except Exception as e:
            print(f"❌ Failed to download video: {e}")
            results.append({"url": url, "status": "FAILED", "error": str(e)})
            overall_returncode = 1
            continue

        download_duration = time.time() - download_start_time
        print(
            f"⏱️  Download completed in {download_duration:.2f}s ({download_duration / 60:.2f}m)\n"
        )

        # Run the pipeline
        pipeline_start_time = time.time()
        returncode = run_main_pipeline(video_path, main_args)
        pipeline_duration = time.time() - pipeline_start_time

        video_total = download_duration + pipeline_duration

        if returncode == 0:
            status = "✓ SUCCESS"
            print("\n" + "-" * 60)
            print(
                f"⏱️  Download: {download_duration:.2f}s ({download_duration / 60:.2f}m)"
            )
            print(
                f"⏱️  Pipeline: {pipeline_duration:.2f}s ({pipeline_duration / 60:.2f}m)"
            )
            print(f"⏱️  Video total: {video_total:.2f}s ({video_total / 60:.2f}m)")
            print("-" * 60)

            # Clean up raw footage if requested
            if not args.keep_raw:
                try:
                    os.remove(video_path)
                    print(f"🗑️  Cleaned up raw footage: {video_path}\n")
                except Exception as e:
                    print(f"⚠️  Could not delete raw footage: {e}\n")
        else:
            status = "❌ FAILED"
            overall_returncode = 1

        results.append(
            {
                "url": url,
                "status": status,
                "download_time": download_duration,
                "pipeline_time": pipeline_duration,
                "total_time": video_total,
            }
        )

    # Summary for multiple videos
    if len(args.urls) > 1:
        total_duration = time.time() - total_start_time
        print(f"\n{'=' * 60}")
        print("BATCH SUMMARY")
        print("=" * 60)
        for i, result in enumerate(results, 1):
            if result["status"] == "✓ SUCCESS":
                print(f"{i}. ✓ {result['url'][:60]:<60}")
                print(
                    f"   ⏱️  {result['total_time']:.2f}s ({result['total_time'] / 60:.2f}m)"
                )
            else:
                print(f"{i}. ❌ {result['url'][:60]:<60}")
                if "error" in result:
                    print(f"   Error: {result['error']}")
        print(
            f"\n⏱️  Total batch time: {total_duration:.2f}s ({total_duration / 60:.2f}m)"
        )
        print("=" * 60)

    # open the parent folder than contains the output in finder
    subprocess.run(["open", args.output_parent_dir])

    sys.exit(overall_returncode)


if __name__ == "__main__":
    main()
