"""
Algorithm configuration presets for heatmap_highlight_selector.

Usage:
    from lol_highlight.config import get_config, list_configs

    config = get_config("kda_focus")
    segments = heatmap_highlight_selector(
        ...,
        signal_importances=config.signal_importances,
        kernel_params=config.kernel_params,
        normalization_percentile=config.normalization_percentile,
        merge_gap=config.merge_gap,
        min_duration=config.min_duration,
    )
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class AlgoConfig:
    """
    Named configuration profile for heatmap_highlight_selector.

    Controls signal weights, Gaussian smoothing kernels, and segment
    post-processing. Thresholding mode (target_ratio / target_seconds /
    threshold) is intentionally excluded — that remains CLI-driven.
    """

    name: str
    signal_importances: dict[str, float]
    kernel_params: dict[str, tuple[float, float]]
    merge_gap: float = 3.0
    min_duration: float = 0.25
    normalization_percentile: float = 0.75
    extend_vad_boundaries: bool = True  # extend segments to cover full VAD speech spans

    def to_dict(self) -> dict:
        """Return a JSON-serialisable dict. Tuple kernel values become lists — fine for JSON."""
        return asdict(self)


# ── Preset definitions ────────────────────────────────────────────────────────

_DEFAULT = AlgoConfig(
    name="default",
    # Mirrors SIGNAL_IMPORTANCES_BY_VERSION["0.1.4"] exactly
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
)

_DEV = AlgoConfig(
    name="dev",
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
)

_KDA_FOCUS = AlgoConfig(
    name="kda_focus",
    # Emphasises kills/deaths/assists — good for combat/fight highlight reels.
    # Wider kill kernels spread excitement further back in time;
    # tighter merge_gap keeps only tightly-clustered fight windows.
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
)

_VAD_HEAVY = AlgoConfig(
    name="vad_heavy",
    # Prioritises voice activity — keeps commentary and reaction moments.
    # Wide vad kernel (1.0s each side) expands around speech;
    # larger merge_gap groups conversational runs together.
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
)

_FARMING_MONTAGE = AlgoConfig(
    name="farming_montage",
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
)


# ── Registry ──────────────────────────────────────────────────────────────────

_REGISTRY: dict[str, AlgoConfig] = {
    cfg.name: cfg for cfg in [_DEFAULT, _KDA_FOCUS, _VAD_HEAVY, _FARMING_MONTAGE]
}

# Legacy version strings from SIGNAL_IMPORTANCES_BY_VERSION → named preset
_VERSION_ALIASES: dict[str, str] = {
    "0.1.2": "default",
    "0.1.3": "default",
    "0.1.4": "default",
}


def get_config(name: str) -> AlgoConfig:
    """
    Resolve a config name or legacy version string to an AlgoConfig.

    Args:
        name: a named preset ("default", "kda_focus", "vad_heavy",
              "farming_montage") or a legacy version alias ("0.1.2"–"0.1.4").

    Returns:
        The matching AlgoConfig instance.

    Raises:
        ValueError: if name is not recognised, with a list of valid names.
    """
    resolved = _VERSION_ALIASES.get(name, name)
    if resolved not in _REGISTRY:
        valid = sorted(_REGISTRY.keys()) + sorted(_VERSION_ALIASES.keys())
        raise ValueError(f"Unknown config '{name}'. Valid names: {valid}")
    return _REGISTRY[resolved]


def list_configs() -> list[str]:
    """Return all available named preset names (does not include version aliases)."""
    return sorted(_REGISTRY.keys())
