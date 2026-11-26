import numpy as np
import pytest

from cv_feature_extractor import process_roi_ocr


class MockReader:
    """Mock EasyOCR reader — returns pre-specified strings without running OCR."""

    def __init__(self, return_values: list[str]):
        self._return_values = return_values

    def readtext(self, img, detail=0):
        return self._return_values


def make_features_dict():
    return {
        "gold_count": {"raw": {}},
        "kills": {"raw": {}},
        "deaths": {"raw": {}},
        "assists": {"raw": {}},
        "kda_score": {"raw": {}},
        "minion_farm_count": {"raw": {}},
        "health_percentage": {"raw": {}},
        "health_current": {"raw": {}},
        "health_max": {"raw": {}},
    }


DUMMY_FRAME = np.zeros((10, 10, 3), dtype=np.uint8)
FRAME_IDX = 42


# ── gold_count ────────────────────────────────────────────────────────────────

class TestGoldCountParsing:
    def test_plain_number(self):
        f = make_features_dict()
        assert process_roi_ocr(DUMMY_FRAME, "gold_count", f, FRAME_IDX, MockReader(["1234"])) is True
        assert f["gold_count"]["raw"][FRAME_IDX] == 1234

    def test_comma_separated(self):
        f = make_features_dict()
        assert process_roi_ocr(DUMMY_FRAME, "gold_count", f, FRAME_IDX, MockReader(["1,234"])) is True
        assert f["gold_count"]["raw"][FRAME_IDX] == 1234

    def test_dot_separated(self):
        f = make_features_dict()
        assert process_roi_ocr(DUMMY_FRAME, "gold_count", f, FRAME_IDX, MockReader(["1.234"])) is True
        assert f["gold_count"]["raw"][FRAME_IDX] == 1234

    def test_invalid_text_returns_false(self):
        f = make_features_dict()
        assert process_roi_ocr(DUMMY_FRAME, "gold_count", f, FRAME_IDX, MockReader(["abc"])) is False
        assert FRAME_IDX not in f["gold_count"]["raw"]

    def test_empty_results_returns_false(self):
        f = make_features_dict()
        assert process_roi_ocr(DUMMY_FRAME, "gold_count", f, FRAME_IDX, MockReader([])) is False


# ── kda ───────────────────────────────────────────────────────────────────────

class TestKDAParsing:
    def test_valid_kda(self):
        f = make_features_dict()
        assert process_roi_ocr(DUMMY_FRAME, "kda", f, FRAME_IDX, MockReader(["3/1/5"])) is True
        assert f["kills"]["raw"][FRAME_IDX] == 3
        assert f["deaths"]["raw"][FRAME_IDX] == 1
        assert f["assists"]["raw"][FRAME_IDX] == 5
        assert f["kda_score"]["raw"][FRAME_IDX] == pytest.approx(8.0)

    def test_zero_deaths_no_division_error(self):
        """Deaths=0 uses max(deaths, 1)=1, so kda = (5+3)/1 = 8.0."""
        f = make_features_dict()
        assert process_roi_ocr(DUMMY_FRAME, "kda", f, FRAME_IDX, MockReader(["5/0/3"])) is True
        assert f["kda_score"]["raw"][FRAME_IDX] == pytest.approx(8.0)

    def test_spaces_around_slashes(self):
        f = make_features_dict()
        assert process_roi_ocr(DUMMY_FRAME, "kda", f, FRAME_IDX, MockReader(["3 / 1 / 5"])) is True
        assert f["kills"]["raw"][FRAME_IDX] == 3

    def test_invalid_format_returns_false(self):
        f = make_features_dict()
        assert process_roi_ocr(DUMMY_FRAME, "kda", f, FRAME_IDX, MockReader(["3-1-5"])) is False

    def test_non_numeric_returns_false(self):
        f = make_features_dict()
        assert process_roi_ocr(DUMMY_FRAME, "kda", f, FRAME_IDX, MockReader(["a/b/c"])) is False


# ── minion_farm_count ─────────────────────────────────────────────────────────

class TestMinionFarmParsing:
    def test_valid_number(self):
        f = make_features_dict()
        assert process_roi_ocr(DUMMY_FRAME, "minion_farm_count", f, FRAME_IDX, MockReader(["142"])) is True
        assert f["minion_farm_count"]["raw"][FRAME_IDX] == 142

    def test_invalid_returns_false(self):
        f = make_features_dict()
        assert process_roi_ocr(DUMMY_FRAME, "minion_farm_count", f, FRAME_IDX, MockReader(["xyz"])) is False


# ── health ────────────────────────────────────────────────────────────────────

class TestHealthParsing:
    def test_slash_format(self):
        f = make_features_dict()
        assert process_roi_ocr(DUMMY_FRAME, "health", f, FRAME_IDX, MockReader(["892/1470", "+110"])) is True
        assert f["health_current"]["raw"][FRAME_IDX] == 892
        assert f["health_max"]["raw"][FRAME_IDX] == 1470
        assert f["health_percentage"]["raw"][FRAME_IDX] == pytest.approx(892 / 1470)

    def test_two_number_format(self):
        f = make_features_dict()
        assert process_roi_ocr(DUMMY_FRAME, "health", f, FRAME_IDX, MockReader(["1338", "2654", "+120"])) is True
        assert f["health_current"]["raw"][FRAME_IDX] == 1338
        assert f["health_max"]["raw"][FRAME_IDX] == 2654
        assert f["health_percentage"]["raw"][FRAME_IDX] == pytest.approx(1338 / 2654)

    def test_empty_results_returns_false(self):
        f = make_features_dict()
        assert process_roi_ocr(DUMMY_FRAME, "health", f, FRAME_IDX, MockReader([])) is False

    def test_malformed_slash_format_returns_false(self):
        f = make_features_dict()
        assert process_roi_ocr(DUMMY_FRAME, "health", f, FRAME_IDX, MockReader(["abc/def"])) is False

    def test_single_non_slash_result_returns_false(self):
        """Single result with no slash and no second number should not update dict."""
        f = make_features_dict()
        result = process_roi_ocr(DUMMY_FRAME, "health", f, FRAME_IDX, MockReader(["1338"]))
        assert result is False
        assert FRAME_IDX not in f["health_current"]["raw"]
