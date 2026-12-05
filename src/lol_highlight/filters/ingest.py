# this file should gather the video, from local or from download, provide video metadata

import logging
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import cv2
import yt_dlp

from lol_highlight.models import VideoInfo

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class IngestSettings:
    """Settings for the ingest filter: only used when the source is a URL."""

    download_dir: str = "data/raw_footage"  # str, so Config.to_json() stays JSON-safe
    max_height: int = 1080  # download resolution cap


class IngestFilter:
    def __init__(self, settings: IngestSettings = IngestSettings()) -> None:
        self.settings = settings

    def run(self, source: str) -> VideoInfo:
        if _is_url(source):
            logger.info("URL detected, downloading %s", source)
            path = self._download(source)
        else:
            path = Path(source).expanduser().resolve()
        return _ingest_from_path(path)

    def _download(self, url: str) -> Path:
        """Download one video with yt-dlp, preferring H.264 in mp4 (what cut needs)."""
        h = self.settings.max_height
        out_dir = Path(self.settings.download_dir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        ydl_opts = {
            "format": (
                f"bestvideo[height<=?{h}][ext=mp4][vcodec^=avc]+bestaudio[ext=m4a]"
                f"/bestvideo[height<=?{h}][ext=mp4]+bestaudio[ext=m4a]"
                f"/best[height<=?{h}][ext=mp4]"  # mp4 only: ingest rejects others
            ),
            "outtmpl": str(out_dir / f"%(title)s_{h}p.%(ext)s"),
            "merge_output_format": "mp4",
            "noplaylist": True,  # a playlist URL downloads only its current video
            "quiet": True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            try:
                # look first, download second: a playlist-only URL would otherwise
                # download every video before we notice
                info = ydl.extract_info(url, download=False)
                if info.get("_type") == "playlist":
                    raise ValueError(f"Playlist URLs aren't supported: {url}")
                info = ydl.process_ie_result(info, download=True)
            except yt_dlp.utils.DownloadError as e:
                raise ValueError(
                    f"Download failed for {url} (no mp4 at or below {h}p?): {e}"
                ) from e
        downloads = info.get("requested_downloads")
        if not downloads:
            raise ValueError(f"No video file downloaded from {url}")
        path = Path(downloads[0]["filepath"])
        logger.info("Downloaded to %s", path)
        return path


def _is_url(source: str) -> bool:
    return urlparse(source).scheme in {"http", "https"}


def _ingest_from_path(path: Path) -> VideoInfo:
    # checks the container only; the H.264 codec check lives in cut (only smartcut needs it)
    if not path.is_file():  # False if missing or a directory
        raise FileNotFoundError(f"Video not found: {path}")
    if path.suffix.lower() != ".mp4":
        raise ValueError(f"Unsupported format {path.suffix!r}, expected .mp4: {path}")

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        cap.release()

    if fps <= 0 or frame_count <= 0:
        raise ValueError(
            f"Invalid video metadata (fps={fps}, frames={frame_count}): {path}"
        )

    video = VideoInfo(path=path, fps=fps, duration=frame_count / fps)
    logger.info(
        "Ingested %s: %.2f fps, %.0f frames, %.1f s",
        path,
        video.fps,
        frame_count,
        video.duration,
    )
    return video
