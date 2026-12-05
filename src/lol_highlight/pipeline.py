# this file runs the whole pipeline: it creates the filters, connects them, times
# them, and writes every output file (except the highlight video, which cut writes)

import json
import logging
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import lol_highlight.models as models
from lol_highlight.config import Config
from lol_highlight.filters.clean import CleanFilter
from lol_highlight.filters.cut import CutFilter
from lol_highlight.filters.cv_features.filter import CVFeaturesFilter
from lol_highlight.filters.ingest import IngestFilter
from lol_highlight.filters.score.filter import HIGHLIGHT_ALGO_VERSION, ScoreFilter
from lol_highlight.filters.vad import VADFilter

logger = logging.getLogger(__name__)


# run option class
@dataclass(frozen=True, slots=True)
class RunOptions:
    source: str | None
    output_dir: Path  # parent dir; each run gets its own subdirectory (RunPaths)
    config: Config
    cv_features_path: Path | None = None
    vad_data_path: Path | None = None
    target_duration_sec: float | None = None
    cut: bool = True
    visualize: bool = True


# where one run writes its files
@dataclass(frozen=True, slots=True)
class RunPaths:
    run_dir: Path  # e.g. outputs/z0412_1610_v0.1.1_poppy
    prefix: str  # first 5 chars of the run name, e.g. "poppy"

    def file(self, suffix: str) -> Path:
        return self.run_dir / f"{self.prefix}_{suffix}"


def make_run_paths(run_options: RunOptions) -> RunPaths:
    """Name the run after the video (or the CV features file when there is no video)."""
    name_source = run_options.source or run_options.cv_features_path
    if name_source is None:
        raise ValueError("Need source or cv_features_path to name the run")
    name = Path(str(name_source)).stem
    timestamp = time.strftime("%d%m_%H%M")
    run_dir = run_options.output_dir / f"z{timestamp}_v{HIGHLIGHT_ALGO_VERSION}_{name}"
    return RunPaths(run_dir=run_dir, prefix=name[:5])


# logs how long the block took and records it in timings
@contextmanager
def _timed(name: str, timings: dict[str, float]) -> Generator[None]:
    start = time.perf_counter()
    yield
    timings[name] = time.perf_counter() - start
    logger.info("%s took %.2f s", name, timings[name])


def _save_json(data: Any, path: Path) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    logger.info("✓ Saved %s", path)


def _validate(run_options: RunOptions) -> None:
    if run_options.source is None and not (
        run_options.cv_features_path and run_options.vad_data_path
    ):
        raise ValueError("Need source, or both cv_features_path and vad_data_path")
    if (
        run_options.target_duration_sec is not None
        and run_options.target_duration_sec <= 0
    ):
        raise ValueError(
            f"target_duration_sec must be > 0, got {run_options.target_duration_sec}"
        )


# entry point
def run_pipeline(
    run_options: RunOptions, paths: RunPaths | None = None
) -> models.HighlightSegments:
    """Run every filter in order and write the outputs into paths.run_dir.

    paths: pass the one cli.py already made (it logs into the same folder);
    defaults to make_run_paths(run_options).
    """
    _validate(run_options)
    paths = paths or make_run_paths(run_options)
    paths.run_dir.mkdir(parents=True, exist_ok=True)
    config = run_options.config
    timings: dict[str, float] = {}
    total_start = time.perf_counter()

    # ingest
    videoInfo: models.VideoInfo | None = None
    if run_options.source:
        with _timed("ingest", timings):
            videoInfo = IngestFilter(config.ingest).run(run_options.source)

    # fail fast: check the codec before the slow filters, not at the end
    cutFilter = CutFilter()
    if run_options.cut and videoInfo is not None:
        cutFilter.validate(videoInfo)

    # cv feat extraction, then clean and calculate rate of change
    # (filters are created only when used: cv and vad load models in setup)
    cv_features: models.CVFeatures
    if run_options.cv_features_path:
        logger.info("Loading CV features from %s", run_options.cv_features_path)
        with open(run_options.cv_features_path) as f:
            cv_features = models.CVFeatures.from_json(json.load(f))
    else:
        if videoInfo is None:
            raise ValueError("Shouldn't happen, shouldn't reach here")
        with _timed("cv_features", timings):
            debug_dir = paths.run_dir if run_options.visualize else None
            raw_cv_features = CVFeaturesFilter(config.cv).run(videoInfo, debug_dir)
        with _timed("clean", timings):
            cv_features = CleanFilter().run(raw_cv_features)
    _save_json(cv_features.to_json(), paths.file("cv_features.json"))

    # vad extraction
    vad_segments: models.VADSegments
    if run_options.vad_data_path:
        logger.info("Loading VAD data from %s", run_options.vad_data_path)
        with open(run_options.vad_data_path) as f:
            vad_segments = models.VADSegments.from_json(json.load(f))
    else:
        if videoInfo is None:
            raise ValueError("Shouldn't happen, shouldn't reach here")
        with _timed("vad", timings):
            vad_segments = VADFilter(config.vad).run(videoInfo)
    _save_json(vad_segments.to_json(), paths.file("vad_data.json"))

    # hl algo to calculate interesting score; -d (seconds) becomes a ratio here,
    # because only now is the video duration known
    score_settings = config.score
    if run_options.target_duration_sec is not None:
        ratio = run_options.target_duration_sec / cv_features.metadata.video_duration
        score_settings = replace(score_settings, target_ratio=ratio, threshold=None)
        config = replace(config, score=score_settings)  # so algo_config.json shows it
    with _timed("score", timings):
        highlight_segments, score_debug_data = ScoreFilter(score_settings).run(
            cv_features, vad_segments
        )
    logger.info("Found %d highlight segments", len(highlight_segments.segments))
    _save_json(highlight_segments.to_json(), paths.file("highlights.json"))
    _save_json(config.to_json(), paths.file("algo_config.json"))

    if run_options.visualize:
        _visualize(cv_features, highlight_segments, score_debug_data, paths)

    # ! TODO later change names of the filters to more comprehensible, e.g. cleanFilter actually calc rate of change as well, scoreFilter also bad name

    # cut filter if not skipped
    if run_options.cut and videoInfo is not None:
        with _timed("cut", timings):
            out = cutFilter.run(
                videoInfo, highlight_segments, paths.file("highlighted.mp4")
            )
        logger.info("✓ Highlighted video saved to %s", out)
    else:
        logger.info(
            "Cut skipped (%s)", "no video" if videoInfo is None else "cut=False"
        )

    total = time.perf_counter() - total_start
    logger.info("=" * 60)
    logger.info("TOTAL: %.2f s (%.2f min)", total, total / 60)
    for name, seconds in timings.items():
        logger.info("  - %s: %.2f s (%.1f%%)", name, seconds, seconds / total * 100)
    logger.info("=" * 60)

    return highlight_segments


def _visualize(
    cv_features: models.CVFeatures,
    highlights: models.HighlightSegments,
    debug: models.ScoreDebugData,
    paths: RunPaths,
) -> None:
    """Save the plots. A failing plot is logged, never fatal."""
    try:
        from lol_highlight.viz.plots import (
            plot_feature_analysis,
            plot_heatmap_analysis,
            plot_signal_distributions,
        )

        plot_feature_analysis(
            cv_features.to_json(),
            output_path=str(paths.file("cv_analysis.png")),
            show_plot=False,
        )
        plot_heatmap_analysis(
            debug.weighted_df,
            debug.smoothed_df,
            debug.importance_score,
            segments=highlights.to_json(),
            output_path=str(paths.file("heatmap_analysis.png")),
            show_plot=False,
            threshold=debug.theta,
        )
        plot_signal_distributions(
            debug.weighted_df,
            output_path=str(paths.file("signal_distributions.png")),
            show_plot=False,
        )
        logger.info("✓ Plots saved to %s", paths.run_dir)
    except Exception as e:
        logger.error("Failed to generate plots: %s", e)
