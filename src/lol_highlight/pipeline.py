# this file run the whole pipeline by using the filters and connect them together. It also call logger
# TODO abstract code out from cli.py

import logging
from dataclasses import dataclass, replace
from pathlib import Path

import lol_highlight.models as models
from lol_highlight.config import Config
from lol_highlight.filters.clean import CleanFilter
from lol_highlight.filters.cut import CutFilter
from lol_highlight.filters.cv_features.filter import CVFeaturesFilter
from lol_highlight.filters.ingest import IngestFilter
from lol_highlight.filters.score.filter import ScoreFilter
from lol_highlight.filters.vad import VADFilter

# logger
logger = logging.getLogger(__name__)

# ? helpers
# todo time for log with time (make it a decrorator?)
# todo helper for output folder name, prefix name etc
# ? move these to a separate file?


# run option class
@dataclass(frozen=True, slots=True)
class RunOptions:
    source: str | None
    output_dir: Path
    config: Config
    cv_features_path: Path | None = None
    vad_data_path: Path | None = None
    target_duration_sec: float | None = None
    cut: bool = True


# entry point
def run_pipeline(run_options: RunOptions) -> models.HighlightSegments:
    # validate e.g. no source then must provide cv feat and vad data
    if run_options.source is None and not (
        run_options.cv_features_path and run_options.vad_data_path
    ):
        raise ValueError("Need source, or both cv_features_path and vad_data_path")

    # TODO config instance create, override from run options if needed
    ...

    # create the filter instances
    ingest = IngestFilter(run_options.config.ingest)
    cvFilter = CVFeaturesFilter(run_options.config.cv)
    vadFilter = VADFilter(run_options.config.vad)
    cleanFilter = CleanFilter()
    # scoreFilter = ScoreFilter(run_options.config.score)
    cutFilter = CutFilter()

    # ingest
    videoInfo = ingest.run(run_options.source) if run_options.source else None

    # cv feat extraction and clean and calculate rate of change
    cv_features: models.CVFeatures
    if run_options.cv_features_path:
        cv_features = ...  # todo load from json
    else:
        if not videoInfo:
            raise ValueError("Shouldn't happen, shouldn't reach here")
        raw_cv_features = cvFilter.run(videoInfo)
        cv_features = cleanFilter.run(raw_cv_features)

    # vad extraction
    vad_segments: models.VADSegments
    if run_options.vad_data_path:
        vad_segments = ...  # todo
    else:
        if not videoInfo:
            raise ValueError("Shouldn't happen, shouldn't reach here")
        vad_segments = vadFilter.run(videoInfo)

    # hl algo to calculate interesting score
    score_settings = run_options.config.score
    if run_options.target_duration_sec is not None:
        ratio = run_options.target_duration_sec / cv_features.metadata.video_duration
        score_settings = replace(score_settings, target_ratio=ratio, threshold=None)
    scoreFilter = ScoreFilter(score_settings)

    highlight_segments, score_debug_data = scoreFilter.run(cv_features, vad_segments)

    # ! TODO later change names of the filters to more comprehensible, e.g. cleanFilter actually calc rate of change as well, scoreFilter also bad name

    # cut filter if not skipped
    if not run_options.cut or not videoInfo:
        logger.info("TODO")
    else:
        cutFilter.run(
            videoInfo, highlight_segments, run_options.output_dir
        )  # TODO fix output dir

    # TODO handle output file save here in pipeline.py
    # TODO handle viz if turn on the corresponding flags

    return highlight_segments
