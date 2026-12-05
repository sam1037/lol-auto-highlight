# this module analysis the audio information of the raw footage to allow the highlight algo to cut the video based on audio information, such as always include the segements when the stream is talking.
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from numpy import mean, median
from silero_vad import get_speech_timestamps, load_silero_vad, read_audio

from lol_highlight.models import VADSegments, VideoInfo


@dataclass(frozen=True, slots=True)
class VADSettings:
    """Settings for the vad filter. Values come from config.py presets."""

    speech_pad_ms: int = 100  # padding added around each detected speech segment
    min_silence_ms: int = 600  # minimum silence that splits two speech segments


class VADFilter:
    def __init__(self, settings: VADSettings = VADSettings()) -> None:
        self.settings = settings

    def run(self, video: VideoInfo) -> VADSegments:
        timestamps = detect_speech_timestamps(
            source_video_path=str(video.path),
            speech_pad_ms=self.settings.speech_pad_ms,
            min_silence_duration_ms=self.settings.min_silence_ms,
        )
        return VADSegments.from_json(timestamps)


def _run_command(command: list[str]) -> str:
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return result.stdout.strip()


# Load video and extract audio at 16kHz
def _extract_audio_for_vad(source_video_path: str, wav_output_path: str) -> None:
    _run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            source_video_path,
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            wav_output_path,
        ]
    )


def detect_speech_timestamps(
    source_video_path: str,
    speech_pad_ms: int = 100,
    min_silence_duration_ms: int = 600,
) -> list[dict[str, float]]:
    with tempfile.TemporaryDirectory() as tmp_dir:
        wav_path = Path(tmp_dir) / "vad_input.wav"
        _extract_audio_for_vad(source_video_path, str(wav_path))

        model = load_silero_vad()
        wav = read_audio(str(wav_path))
        return get_speech_timestamps(
            wav,
            model,
            return_seconds=True,
            speech_pad_ms=speech_pad_ms,
            min_silence_duration_ms=min_silence_duration_ms,
        )


def print_speech_stat(speech_timestamp: list[dict[str, float]]) -> None:
    if not speech_timestamp:
        print("Speech segments: 0")
        print("Mean speech length: 0.000s")
        print("Median speech length: 0.000s")
        print("Min speech length: 0.000s")
        print("Max speech length: 0.000s")
        print("Avg speech gap: 0.000s")
        return

    ordered_segments = sorted(speech_timestamp, key=lambda segment: segment["start"])
    speech_lengths = [
        max(0.0, segment["end"] - segment["start"]) for segment in ordered_segments
    ]

    speech_gaps: list[float] = []
    for index in range(len(ordered_segments) - 1):
        gap = ordered_segments[index + 1]["start"] - ordered_segments[index]["end"]
        speech_gaps.append(max(0.0, gap))

    avg_gap = mean(speech_gaps) if speech_gaps else 0.0

    print(f"Speech segments: {len(ordered_segments)}")
    print(f"Mean speech length: {mean(speech_lengths):.3f}s")
    print(f"Median speech length: {median(speech_lengths):.3f}s")
    print(f"Min speech length: {min(speech_lengths):.3f}s")
    print(f"Max speech length: {max(speech_lengths):.3f}s")

    print(f"Mean speech gap: {avg_gap:.3f}s")
    print(f"Median speech gap: {median(speech_gaps) if speech_gaps else 0.0:.3f}s")
    print(f"Min speech gap: {min(speech_gaps) if speech_gaps else 0.0:.3f}s")
    print(f"Max speech gap: {max(speech_gaps) if speech_gaps else 0.0:.3f}s")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run Silero VAD on a video and print speech stats."
    )
    parser.add_argument("video", help="Path to input video")
    parser.add_argument(
        "-o",
        "--output",
        default="outputs/speech_timestamps.json",
        help="Output JSON path",
    )
    args = parser.parse_args()

    start_time = time.time()
    source_video = args.video
    speech_timestamp = detect_speech_timestamps(source_video)
    print_speech_stat(speech_timestamp)
    # print(speech_timestamp)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(speech_timestamp, f, indent=4)
    # create_speech_only_video(source_video, "data/audio/speech_only.mp4")
    # create_no_speech_video(source_video, "data/audio/no_speech.mp4")
    end_time = time.time()
    print(f"Execution time: {end_time - start_time:.2f} seconds")
