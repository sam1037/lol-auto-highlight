# this file should gather the video, from local or from download, provide video metadata

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2

from lol_highlight.models import VideoInfo

logger = logging.getLogger(__name__)


# TODO ingest setting (whats this for?) e.g. download resolution, download footage dir
@dataclass(frozen=True, slots=True)
class IngestSettings: ...


class IngestFilter:
    def __init__(self, settings: IngestSettings) -> None:
        # TODO ingestSetting as class attribute
        self.settings = settings

    def run(self, source: str) -> VideoInfo:
        if _is_url(source):
            logger.info("URL detected, downloading from source")
            path: Path = self._download(source)
        else:
            path: Path = Path(source)
        return ingest_from_path(path)

    # todo
    # method instead, as it will need ingestSetting, which will be a class field
    def _download(self, source: str):
        return Path()


# todo
def _is_url(source: str):
    return False


def ingest_from_path(
    path: Path,
) -> VideoInfo:
    # ? assume abs path?
    # ? how to resolve path TODO
    # TODO resolve path
    # validate the path, check if valid footage and valid video format (currently only support h.264)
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
