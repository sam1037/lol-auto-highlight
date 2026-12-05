"""Tests for the PR #1 review fixes: run naming, -d validation, download handling, CLI flags.

No network or video needed: yt-dlp is replaced with a fake.
"""

import json
from pathlib import Path

import pytest
import yt_dlp

from lol_highlight.cli import _build_parser
from lol_highlight.config import get_config
from lol_highlight.filters import ingest
from lol_highlight.filters.ingest import IngestFilter, IngestSettings
from lol_highlight.pipeline import RunOptions, RunPaths, _run_name, run_pipeline

DATA = Path(__file__).parent.parent / "data"


# ── run naming ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "source, expected",
    [
        ("https://www.youtube.com/watch?v=abc_D-1", "abc_D-1"),
        ("https://www.youtube.com/watch?v=abc&list=PL1", "abc"),
        ("https://youtu.be/xyz9", "xyz9"),
        ("https://example.com/my:clip.mp4", "my_clip"),
        ("videos/my game.mp4", "my game"),
    ],
)
def test_run_name(source, expected):
    assert _run_name(source) == expected


# ── -d with no usable duration ───────────────────────────────────────────────


def test_duration_with_zero_video_duration_raises_value_error(tmp_path):
    cv = json.loads((DATA / "cv_features" / "poppy.json").read_text())
    cv["metadata"]["video_duration"] = 0
    cv_path = tmp_path / "cv.json"
    cv_path.write_text(json.dumps(cv))

    options = RunOptions(
        source=None,
        output_dir=tmp_path,
        config=get_config("default"),
        cv_features_path=cv_path,
        vad_data_path=DATA / "vad" / "poppy.json",
        target_duration_sec=90,
        visualize=False,
    )
    with pytest.raises(ValueError, match="video_duration"):
        run_pipeline(options, RunPaths(tmp_path / "run", "poppy"))


# ── download ─────────────────────────────────────────────────────────────────


class FakeYDL:
    """Stands in for yt_dlp.YoutubeDL; `info` / `error` are set per test."""

    info: dict = {}
    error: Exception | None = None
    downloaded = False

    def __init__(self, opts):
        FakeYDL.opts = opts

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def extract_info(self, url, download):
        assert download is False  # must look before downloading
        if FakeYDL.error:
            raise FakeYDL.error
        return FakeYDL.info

    def process_ie_result(self, info, download):
        FakeYDL.downloaded = True
        return {**info, "requested_downloads": [{"filepath": "/tmp/clip_1080p.mp4"}]}


@pytest.fixture
def fake_ydl(monkeypatch):
    FakeYDL.info, FakeYDL.error, FakeYDL.downloaded = {}, None, False
    monkeypatch.setattr(ingest.yt_dlp, "YoutubeDL", FakeYDL)
    return FakeYDL


@pytest.fixture
def filt(tmp_path):
    return IngestFilter(IngestSettings(download_dir=str(tmp_path)))


def test_download_returns_downloaded_file(fake_ydl, filt):
    fake_ydl.info = {"_type": "video", "id": "abc"}
    assert filt._download("https://youtu.be/abc") == Path("/tmp/clip_1080p.mp4")
    assert fake_ydl.downloaded


def test_download_rejects_playlist_before_downloading(fake_ydl, filt):
    fake_ydl.info = {"_type": "playlist", "entries": []}
    with pytest.raises(ValueError, match="Playlist"):
        filt._download("https://www.youtube.com/playlist?list=PL1")
    assert not fake_ydl.downloaded


def test_download_error_becomes_value_error(fake_ydl, filt):
    fake_ydl.error = yt_dlp.utils.DownloadError("Requested format is not available")
    with pytest.raises(ValueError, match="no mp4"):
        filt._download("https://youtu.be/abc")


def test_download_options_are_mp4_only_and_single_video(fake_ydl, filt):
    fake_ydl.info = {"_type": "video"}
    filt._download("https://youtu.be/abc")
    fmt = fake_ydl.opts["format"]
    assert fake_ydl.opts["noplaylist"] is True
    assert all("ext=mp4" in alt for alt in fmt.split("/"))  # no bare /best


# ── flags the scripts pass must exist in the CLI ─────────────────────────────


def test_cli_accepts_flags_used_by_scripts():
    parser = _build_parser()
    # scripts/highlight_from_url.py
    args = parser.parse_args(
        ["-o", "outputs", "--cv-workers", "4", "--quiet", "--skip-video", "--no-viz"]
    )
    assert args.no_cut and not args.visualize
    # scripts/run_pipeline.py
    parser.parse_args(["--input_video", "v.mp4", "-o", "outputs", "--quiet"])
