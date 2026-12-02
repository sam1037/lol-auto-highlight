# this file should gather the vidoe, from local or from donwload, provide video metadata

from pathlib import Path

import cv2

from lol_highlight.models import VideoInfo

# todo handle ingest from vidoe

# ? hows this gonna be used?
# cli, - i flag for local footage, - sth for online video to download and run the pipeline?


def ingest(source: str) -> VideoInfo:
    if _is_url(source):
        path: Path = _download(source)
    else:
        path: Path = Path(source)
    return ingest_from_path(path)


# todo
def _is_url(source: str):
    return False


# todo
def _download(source: str):
    return Path()


def ingest_from_path(
    path: Path,
) -> VideoInfo:  # ? err handling # this is go return err lol
    # ? assume abs path?
    # ? how to resolve path
    # validate the path, check if valid footage and valid video format (currently only support h.264)
    if not path.exists() or not path.is_file or not path.suffix.lower() == "mp4":
        raise RuntimeError("Incorrect file path")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("Error opening the video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    duration = frame_count / fps if fps > 0 else 0

    return VideoInfo(path=path, fps=fps, duration=duration)
