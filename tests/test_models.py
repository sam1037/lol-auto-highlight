"""Round-trip tests: from_json(x).to_json() must reproduce today's JSON exactly."""

import json
from pathlib import Path

import pytest

from lol_highlight.models import CVFeatures, HighlightSegments, RawCVFeatures, VADSegments

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_HIGHLIGHTS = sorted((ROOT / "tests" / "fixtures" / "golden").glob("*.json"))
VAD_FILES = sorted((ROOT / "data" / "vad").glob("*.json"))
CV_FILES = sorted((ROOT / "data" / "cv_features").glob("*.json"))


def _load(path: Path):
    with open(path) as f:
        return json.load(f)


@pytest.mark.parametrize("path", GOLDEN_HIGHLIGHTS, ids=lambda p: p.stem)
def test_highlights_round_trip(path):
    data = _load(path)
    assert HighlightSegments.from_json(data).to_json() == data


@pytest.mark.parametrize("path", VAD_FILES, ids=lambda p: p.stem)
def test_vad_segments_round_trip(path):
    data = _load(path)
    assert VADSegments.from_json(data).to_json() == data


@pytest.mark.parametrize("path", CV_FILES, ids=lambda p: p.stem)
def test_cv_features_round_trip(path):
    data = _load(path)
    assert CVFeatures.from_json(data).to_json() == data


@pytest.mark.parametrize("path", CV_FILES, ids=lambda p: p.stem)
def test_raw_cv_features_round_trip(path):
    full = _load(path)
    data = {"metadata": full["metadata"]} | {
        name: {"raw": stages["raw"]} for name, stages in full.items() if name != "metadata"
    }
    assert RawCVFeatures.from_json(data).to_json() == data


def test_unknown_feature_is_rejected():
    data = _load(CV_FILES[0]) | {"gold": {"raw": {}}}  # score label, not a CV feature
    with pytest.raises(ValueError, match="unknown CV feature 'gold'"):
        CVFeatures.from_json(data)
