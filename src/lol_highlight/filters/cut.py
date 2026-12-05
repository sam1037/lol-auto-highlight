"""
This module is responsible for cutting a video based on segments of interest, presumably provided by the algo.

Input: the raw video, and a representation of segments of interest in the video.

representation of segments of interest example:
[
  {
    "start_seconds": 15.0,
    "end_seconds": 45.0,
  },
  {
    "start_seconds": 130.0,
    "end_seconds": 150.0
  }
]

Output: the edited video that only contains the segments of interest.
"""

import argparse
import json
import logging
import subprocess
import time
from pathlib import Path

import ffmpeg

from lol_highlight.models import HighlightSegments, VideoInfo

logger = logging.getLogger(__name__)


class CutFilter:
    def __init__(self) -> None:
        pass

    def validate(self, video: VideoInfo) -> None:
        """Raise ValueError unless the video is H.264, the only codec smartcut handles.

        Separate from run() so the pipeline can fail fast, before the slow filters.
        """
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
                    str(video.path),
                ],
                text=True,
            ).strip()
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            raise ValueError(
                f"Could not determine video codec of {video.path}: {e}"
            ) from e
        if codec != "h264":
            raise ValueError(
                f"Unsupported video codec {codec!r} in {video.path}: only H.264 is supported"
            )

    def run(
        self,
        video: VideoInfo,
        highlight_segments: HighlightSegments,
        output_path: Path,
    ) -> Path:
        cut_video_smartcut(video.path, highlight_segments.to_json(), output_path)
        return output_path


def cut_video_smartcut(input_video_path, segments_of_interest, output_video_path):
    """
    Mimics the interface of `cut_video` from src/cutter.py, but uses the smartcut CLI to perform smart cut instead of stream copy
    """
    # Ensure input exists
    input_path = Path(input_video_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_video_path}")

    # Ensure output directory exists
    output_path = Path(output_video_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Prepare keep strings: "10,20,40,50"
    keep_list = []
    total_duration = 0
    # Similar validation to validate_segments
    sorted_segments = sorted(segments_of_interest, key=lambda x: x["start_seconds"])
    for i, seg in enumerate(sorted_segments):
        # logger.info(
        #     f"Segment {i + 1}/{len(sorted_segments)}: {seg['start_seconds']}s -> {seg['end_seconds']}s"
        # )
        keep_list.append(str(seg["start_seconds"]))
        keep_list.append(str(seg["end_seconds"]))
        total_duration += -seg["start_seconds"] + seg["end_seconds"]
    keep_args = ",".join(keep_list)

    # log total duration
    logger.info(f"Total duration of segments to keep: {total_duration:.2f} seconds")
    cmd = [
        "uv",
        "run",
        "smartcut",
        str(input_path),
        str(output_path),
        "--keep",
        keep_args,
        "--log-level",
        "warning",
    ]

    # print(f"Executing: {' '.join(cmd)}")
    start_time = time.time()

    try:
        # Run smartcut
        result = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True
        )
        elapsed = time.time() - start_time
        print("✓ Video cutting completed successfully via smartcut!")
        print(f"Time taken: {elapsed:.2f} seconds")
        print(f"Output file size: {output_path.stat().st_size / (1024 * 1024):.2f} MB")

    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to execute smartcut (Exit {e.returncode})")
        print("--- STDERR ---")
        print(e.stderr)
        raise e


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    parser = argparse.ArgumentParser(
        description="Cut video based on highlight segments."
    )
    parser.add_argument(
        "--segments", required=True, help="Path to highlights JSON file"
    )
    parser.add_argument("--input", required=True, help="Path to input video")
    parser.add_argument("--output", required=True, help="Path to output video")
    args = parser.parse_args()

    with open(args.segments, "r") as f:
        segments = json.load(f)

    try:
        start_time = time.time()
        cut_video_smartcut(args.input, segments, args.output)
        end_time = time.time()

        probe_out = ffmpeg.probe(args.output)
        out_duration = float(probe_out["format"]["duration"])

        print(f"Output video length: {out_duration:.2f}s")
        print(f"Time taken to cut: {end_time - start_time:.2f}s")
        logger.info(f"Video cutting completed successfully for {args.input}!")
    except Exception as e:
        logger.error(f"Video cutting failed: {e}")
