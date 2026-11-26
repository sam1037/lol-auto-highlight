"""
Capture test images at multiple resolutions from YouTube video(s) using yt-dlp + ffmpeg.
Extracts a single frame at a given timestamp for each resolution.

Usage:
    uv run scripts/capture_test_images.py <url> [<url> ...]
    uv run scripts/capture_test_images.py <url> --timestamp 00:02:30 --output-dir data/test_images
    uv run scripts/capture_test_images.py <url> --resolutions 720 1080 1440
"""

import argparse
import os
import re
import subprocess

import yt_dlp

DEFAULT_RESOLUTIONS = [480, 720, 1080, 1440, 2160]
DEFAULT_TIMESTAMP = "00:03:00"
DEFAULT_OUTPUT_DIR = "data/test_images"
COOKIES_PATH = "scripts/cookies.txt"


def get_video_stream_url(
    url: str, max_height: int
) -> tuple[str | None, str, int | None]:
    """
    Get the direct video stream URL for the best quality at or below max_height.

    Returns:
        (stream_url, video_title, actual_height) — stream_url is None if no format found.
    """
    ydl_opts = {
        "format": f"bestvideo[height<={max_height}]",
        "quiet": True,
        "no_warnings": True,
    }
    if os.path.exists(COOKIES_PATH):
        ydl_opts["cookiefile"] = COOKIES_PATH

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            stream_url = info.get("url")
            title = info.get("title", "unknown")
            actual_height = info.get("height")
            return stream_url, title, actual_height
    except yt_dlp.utils.DownloadError as e:
        print(f"    yt-dlp: {e}")
        return None, "unknown", None


def extract_frame(stream_url: str, timestamp: str, output_path: str) -> bool:
    """
    Extract a single frame from a stream URL at the given timestamp using ffmpeg.
    Uses input-side seeking (-ss before -i) for fast seek on remote streams.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        timestamp,
        "-i",
        stream_url,
        "-frames:v",
        "1",
        "-q:v",
        "2",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0


def sanitize_filename(title: str) -> str:
    return re.sub(r"[^\w\-]", "_", title)[:40].strip("_")


def capture_for_url(url: str, resolutions: list[int], timestamp: str, output_dir: str):
    print(f"\nURL: {url}")

    seen_heights: set[int] = set()

    for requested_height in resolutions:
        print(f"  [{requested_height}p] getting stream url...", end=" ", flush=True)
        stream_url, title, actual_height = get_video_stream_url(url, requested_height)

        if stream_url is None:
            print(f"no stream found ≤{requested_height}p, skipping")
            continue

        if actual_height in seen_heights:
            print(
                f"actual height {actual_height}p already captured, skipping duplicate"
            )
            continue
        seen_heights.add(actual_height)

        safe_title = sanitize_filename(title)
        filename = f"{safe_title}_{actual_height}p.png"
        output_path = os.path.join(output_dir, filename)

        print(
            f"actual={actual_height}p, extracting frame at {timestamp}...",
            end=" ",
            flush=True,
        )
        success = extract_frame(stream_url, timestamp, output_path)

        if success:
            print(f"saved → {output_path}")
        else:
            print("ffmpeg failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Capture test images at multiple resolutions from YouTube video(s)."
    )
    parser.add_argument(
        "urls",
        metavar="URL",
        type=str,
        nargs="+",
        help="one or more YouTube video URLs",
    )
    parser.add_argument(
        "--timestamp",
        type=str,
        default=DEFAULT_TIMESTAMP,
        help=f"timestamp to capture frame at (default: {DEFAULT_TIMESTAMP})",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--resolutions",
        type=int,
        nargs="+",
        default=DEFAULT_RESOLUTIONS,
        metavar="HEIGHT",
        help=f"max heights to capture (default: {DEFAULT_RESOLUTIONS})",
    )

    args = parser.parse_args()

    for url in args.urls:
        capture_for_url(url, args.resolutions, args.timestamp, args.output_dir)
