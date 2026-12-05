"""
Global configuration: named presets that bundle each filter's settings.

Each filter owns its settings class (ScoreSettings, CVSettings, VADSettings), so
filters never import this module. Only cli.py / pipeline.py read a preset and pass
each filter its section.

Usage:
    from lol_highlight.config import get_config, list_configs

    config = get_config("kda_focus")
    config.score.signal_importances   # → score filter
    config.cv.sample_interval_sec     # → cv_features filter
    config.vad.speech_pad_ms          # → vad filter

Presets are frozen; override a value with dataclasses.replace:
    config = replace(config, score=replace(config.score, target_ratio=0.1))
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from lol_highlight.filters.cv_features.filter import CVSettings
from lol_highlight.filters.ingest import IngestSettings
from lol_highlight.filters.score.filter import ScoreSettings
from lol_highlight.filters.vad import VADSettings


@dataclass(frozen=True, slots=True)
class Config:
    """A named preset: one settings section per filter."""

    name: str
    score: ScoreSettings
    ingest: IngestSettings = field(default_factory=IngestSettings)
    cv: CVSettings = field(default_factory=CVSettings)
    vad: VADSettings = field(default_factory=VADSettings)

    def to_json(self) -> dict[str, Any]:
        """JSON-serialisable dict (nested by filter). Kernel tuples become lists."""
        return asdict(self)


# ── Preset definitions ────────────────────────────────────────────────────────
# Presets differ only in score settings; cv / vad use the defaults.

# todo add ingest settings
_DEFAULT = Config(
    name="default",
    score=ScoreSettings(
        signal_importances={
            "gold": 1,
            "health": 1.2,
            "minion": 0.5,
            "kills": 5,
            "deaths": 4,
            "assists": 4,
            "vad": 0.8,
        },
        kernel_params={
            "gold": (1.5, 1),
            "health": (1.5, 1),
            "minion": (1, 1),
            "kills": (10, 5),
            "deaths": (8, 5),
            "assists": (8, 5),
            "vad": (0.3, 0.3),
        },
        merge_gap=3.0,
        min_duration=0.25,
        normalization_percentile=0.75,
    ),
)

_KDA_FOCUS = Config(
    name="kda_focus",
    # Emphasises kills/deaths/assists — good for combat/fight highlight reels.
    # Wider kill kernels spread excitement further back in time;
    # tighter merge_gap keeps only tightly-clustered fight windows.
    score=ScoreSettings(
        signal_importances={
            "gold": 0.5,
            "health": 1.0,
            "minion": 0.2,
            "kills": 8,
            "deaths": 6,
            "assists": 6,
            "vad": 0.4,
        },
        kernel_params={
            "gold": (1.0, 0.5),
            "health": (1.0, 0.5),
            "minion": (0.5, 0.5),
            "kills": (12, 8),
            "deaths": (10, 8),
            "assists": (10, 6),
            "vad": (0.2, 0.2),
        },
        merge_gap=2.0,
        min_duration=0.5,
        normalization_percentile=0.75,
    ),
)

_VAD_HEAVY = Config(
    name="vad_heavy",
    # Prioritises voice activity — keeps commentary and reaction moments.
    # Wide vad kernel (1.0s each side) expands around speech;
    # larger merge_gap groups conversational runs together.
    score=ScoreSettings(
        signal_importances={
            "gold": 0.8,
            "health": 1.0,
            "minion": 0.4,
            "kills": 4,
            "deaths": 3,
            "assists": 3,
            "vad": 3.0,
        },
        kernel_params={
            "gold": (1.5, 1),
            "health": (1.5, 1),
            "minion": (1, 1),
            "kills": (8, 4),
            "deaths": (6, 4),
            "assists": (6, 4),
            "vad": (1.0, 1.0),
        },
        merge_gap=4.0,
        min_duration=0.5,
        normalization_percentile=0.75,
    ),
)

_FARMING_MONTAGE = Config(
    name="farming_montage",
    score=ScoreSettings(
        signal_importances={
            "gold": 0,
            "health": 0,
            "minion": 3.0,
            "kills": 0,
            "deaths": 0,
            "assists": 0,
            "vad": 0,
        },
        kernel_params={
            "gold": (2.0, 1.5),
            "health": (1.0, 0.5),
            "minion": (0.1, 0.01),
            "kills": (6, 3),
            "deaths": (5, 3),
            "assists": (5, 3),
            "vad": (0.2, 0.2),
        },
        merge_gap=0,
        min_duration=0,
        normalization_percentile=0.75,
        extend_vad_boundaries=False,  # CS montage — don't expand clips around speech
    ),
)


# ── Registry ──────────────────────────────────────────────────────────────────

_REGISTRY: dict[str, Config] = {
    cfg.name: cfg for cfg in [_DEFAULT, _KDA_FOCUS, _VAD_HEAVY, _FARMING_MONTAGE]
}


def get_config(name: str) -> Config:
    """
    Look up a named preset.

    Raises:
        ValueError: if name is not recognised, with a list of valid names.
    """
    if name not in _REGISTRY:
        raise ValueError(f"Unknown config '{name}'. Valid names: {list_configs()}")
    return _REGISTRY[name]


def list_configs() -> list[str]:
    """Return all available preset names."""
    return sorted(_REGISTRY.keys())
