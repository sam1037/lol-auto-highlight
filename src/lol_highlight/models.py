from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self, get_args

import pandas as pd

Signal = Literal["gold", "health", "minion", "kills", "deaths", "assists", "vad"]
Feature = Literal[
    "gold_count",
    "kills",
    "deaths",
    "assists",
    "kda_score",
    "minion_farm_count",
    "health_bar_width_raw",
    "health_percentage",
    "health_current",
    "health_max",
]
FEATURES: frozenset[str] = frozenset(get_args(Feature))


def _feature(name: str) -> Feature:
    if name not in FEATURES:
        raise ValueError(f"unknown CV feature {name!r}")
    return name  # type: ignore[return-value]


# Video info
@dataclass(frozen=True, slots=True)
class VideoInfo:
    path: Path
    fps: float
    duration: float  # in sec

    @property
    def filename(self) -> str:
        return self.path.stem


# features
StageName = Literal["raw", "clean", "rates"]
# frame number → value, as stored in the JSON (keys are strings, e.g. "60").
# Sparse: frames where extraction failed are missing. Filters must not mutate it.
JsonSeries = Mapping[str, float]


# cv metadata: how the CV features were produced. Saved with them, so a loaded
# file (--cv-features) is self-contained.
@dataclass(frozen=True, slots=True)
class CVMetadata:
    fps: float
    video_path: str
    sample_interval_sec: float
    video_duration: float  # in sec

    @classmethod
    def from_video(cls, video: VideoInfo, sample_interval_sec: float) -> Self:
        return cls(video.fps, str(video.path), sample_interval_sec, video.duration)

    def to_json(self) -> dict[str, Any]:
        return {
            "fps": self.fps,
            "video_path": self.video_path,
            "sample_interval_sec": self.sample_interval_sec,
            "video_duration": self.video_duration,
        }

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> Self:
        return cls(
            fps=d["fps"],
            video_path=d["video_path"],
            sample_interval_sec=d["sample_interval_sec"],
            video_duration=d["video_duration"],
        )


def _features_to_json(
    metadata: CVMetadata, features: Mapping[Feature, Mapping[StageName, JsonSeries]]
) -> dict[str, Any]:
    # JSON layout: "metadata" and one key per feature, side by side
    return {"metadata": metadata.to_json(), **features}


def _features_from_json(
    d: Mapping[str, Any],
) -> tuple[CVMetadata, dict[Feature, Mapping[StageName, JsonSeries]]]:
    metadata = CVMetadata.from_json(d["metadata"])
    features: dict[Feature, Mapping[StageName, JsonSeries]] = {
        _feature(name): stages for name, stages in d.items() if name != "metadata"
    }
    return metadata, features


# raw cv features: output of cv_features, only the "raw" stage per feature
@dataclass(frozen=True, slots=True)
class RawCVFeatures:
    metadata: CVMetadata
    features: Mapping[Feature, Mapping[StageName, JsonSeries]]  # {"raw": {...}}

    def to_json(self) -> dict[str, Any]:
        return _features_to_json(self.metadata, self.features)

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> Self:
        return cls(*_features_from_json(d))


# cv features: output of clean, "raw" + "clean" + "rates" per feature
# (health_bar_width_raw has no "rates")
@dataclass(frozen=True, slots=True)
class CVFeatures:
    metadata: CVMetadata
    features: Mapping[Feature, Mapping[StageName, JsonSeries]]

    def to_json(self) -> dict[str, Any]:
        return _features_to_json(self.metadata, self.features)

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> Self:
        return cls(*_features_from_json(d))


# segment
@dataclass(frozen=True, slots=True)
class Segment:
    start: float  # in sec
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True, slots=True)
class HighlightSegment(Segment):
    # honestly could remove this source and dom singal later on
    source: tuple[str, ...] | None = None
    dominant_signal: Signal | None = None

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "start_seconds": self.start,
            "end_seconds": self.end,
            "duration": self.duration,
        }
        if self.source is not None:  # None → key absent; () → []
            out["source"] = list(self.source)
        out["dominant_signal"] = self.dominant_signal
        return out

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Self:
        src = d.get("source")
        return cls(
            start=d["start_seconds"],
            end=d["end_seconds"],
            source=tuple(src) if src is not None else None,
            dominant_signal=d.get("dominant_signal"),
        )  # "duration" is ignored: it's derived


# vad segments
@dataclass(frozen=True, slots=True)
class VADSegments:
    segments: tuple[Segment, ...]

    def to_json(self) -> list[dict[str, float]]:  # today's file is a bare list
        return [{"start": s.start, "end": s.end} for s in self.segments]

    @classmethod
    def from_json(cls, data: list[dict[str, float]]) -> Self:
        return cls(tuple(Segment(d["start"], d["end"]) for d in data))


# highlight
@dataclass(frozen=True, slots=True)
class HighlightSegments:
    segments: tuple[HighlightSegment, ...]

    def to_json(self) -> list[dict[str, Any]]:  # today's file is a bare list
        return [s.to_json() for s in self.segments]

    @classmethod
    def from_json(cls, data: list[dict[str, Any]]) -> Self:
        return cls(tuple(HighlightSegment.from_json(d) for d in data))


# score debug data
@dataclass(frozen=True, slots=True)
class ScoreDebugData:
    theta: float
    weighted_df: pd.DataFrame  # rows = signals, col = time bins in i believe 0.5s
    smoothed_df: pd.DataFrame
    importance_score: pd.Series
