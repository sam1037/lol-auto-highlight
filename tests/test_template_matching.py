import cv2
import numpy as np
import pytest

from lol_highlight.filters.cv_features.template_matching import (
    TemplateMatchingROI,
    get_gold_count_region,
    get_health_region,
    get_topright_4rois,
    template_matching,
)


def make_synthetic_scene(tmp_path, pattern_x=200, pattern_y=150, pattern_size=40):
    """Create a source ndarray with a distinct checkerboard pattern at a known position.
    Saves the pattern as the template image and returns the source array, template path, and bbox.
    """
    source = np.ones((500, 600, 3), dtype=np.uint8) * 128
    pattern = np.zeros((pattern_size, pattern_size, 3), dtype=np.uint8)
    for i in range(pattern_size):
        for j in range(pattern_size):
            if (i // 4 + j // 4) % 2 == 0:
                pattern[i, j] = [255, 255, 255]
    source[pattern_y : pattern_y + pattern_size, pattern_x : pattern_x + pattern_size] = pattern

    template_path = str(tmp_path / "template.png")
    cv2.imwrite(template_path, pattern)

    return source, template_path, (pattern_x, pattern_y, pattern_size, pattern_size)


def resize_image(img, scale_factor):
    h, w = img.shape[:2]
    return cv2.resize(img, (int(w * scale_factor), int(h * scale_factor)))


# ── Synthetic (fast) tests ────────────────────────────────────────────────────

class TestTemplatMatchingCore:
    def test_finds_pattern_in_synthetic_image(self, tmp_path):
        source, template_path, (px, py, pw, ph) = make_synthetic_scene(tmp_path)
        bbox, score = template_matching(source, template_path, threshold=0.5)
        assert bbox is not None, "Expected a match to be found"
        x, y, w, h = bbox
        assert abs(x - px) <= 5
        assert abs(y - py) <= 5
        assert score > 0.5

    def test_returns_none_below_threshold(self, tmp_path):
        source, template_path, _ = make_synthetic_scene(tmp_path)
        bbox, score = template_matching(source, template_path, threshold=0.999)
        assert bbox is None

    def test_bad_template_path_returns_none(self, tmp_path):
        source = np.ones((200, 200, 3), dtype=np.uint8) * 128
        bbox, score = template_matching(source, str(tmp_path / "nonexistent.png"))
        assert bbox is None
        assert score == 0.0

    def test_invalid_source_type_raises(self, tmp_path):
        _, template_path, _ = make_synthetic_scene(tmp_path)
        with pytest.raises(TypeError):
            template_matching(42, template_path)

    def test_accepts_string_path_as_source(self, tmp_path):
        source, template_path, _ = make_synthetic_scene(tmp_path)
        source_path = str(tmp_path / "source.png")
        cv2.imwrite(source_path, source)
        bbox, score = template_matching(source_path, template_path, threshold=0.5)
        assert bbox is not None


# ── Real-image tests (slow) — native resolution ───────────────────────────────

@pytest.mark.slow
class TestTemplateMatchingRealImage:
    def test_gold_template_found(self, test_image_path, gold_template_path):
        bbox, score = template_matching(test_image_path, gold_template_path, threshold=0.3)
        assert bbox is not None, f"Gold template not found (score={score:.3f})"
        assert score > 0.3

    def test_minion_template_found(self, test_image_path, minion_template_path):
        bbox, score = template_matching(test_image_path, minion_template_path, threshold=0.3)
        assert bbox is not None, f"Minion template not found (score={score:.3f})"
        assert score > 0.3

    def test_get_gold_count_region_valid_roi(self, test_image_path, gold_template_path):
        img = cv2.imread(test_image_path)
        assert img is not None, f"Could not load {test_image_path}"
        result = get_gold_count_region(img, gold_template_path)
        assert result is not None
        gold_icon_roi, gold_count_roi = result
        for roi in (gold_icon_roi, gold_count_roi):
            x, y, w, h = roi
            assert w > 0 and h > 0
            assert x >= 0 and y >= 0

    def test_get_gold_count_roi_relative_size(self, test_image_path, gold_template_path):
        """Gold count ROI should be ~2.3x wider and ~1.1x taller than the icon ROI."""
        img = cv2.imread(test_image_path)
        assert img is not None
        gold_icon_roi, gold_count_roi = get_gold_count_region(img, gold_template_path)
        _, _, iw, ih = gold_icon_roi
        _, _, cw, ch = gold_count_roi
        assert abs(cw / iw - 2.3) < 0.5
        assert abs(ch / ih - 1.1) < 0.3

    def test_get_health_region_within_bounds(self, test_image_path, gold_template_path):
        """Health region should have positive dimensions and be within image bounds.

        NOTE: get_health_region uses hardcoded pixel ratios calibrated for ~1439x2559.
        This test documents the expected behaviour at the native resolution.
        """
        img = cv2.imread(test_image_path)
        assert img is not None
        img_h, img_w = img.shape[:2]
        gold_icon_roi, _ = get_gold_count_region(img, gold_template_path)
        health_roi = get_health_region(img, gold_icon_roi)
        x, y, w, h = health_roi
        assert w > 0 and h > 0
        assert x >= 0 and y >= 0
        assert x + w <= img_w
        assert y + h <= img_h

    def test_get_topright_4rois_returns_5_tuples(self, test_image_path, minion_template_path):
        img = cv2.imread(test_image_path)
        assert img is not None
        result = get_topright_4rois(img, minion_template_path)
        assert result is not None
        assert len(result) == 5
        for roi in result:
            _, _, w, h = roi
            assert w > 0 and h > 0

    def test_detect_all_rois_expected_keys(self, test_image_path, gold_template_path, minion_template_path):
        img = cv2.imread(test_image_path)
        assert img is not None
        detector = TemplateMatchingROI(gold_template_path, minion_template_path)
        rois = detector.detect_all_rois(img)
        expected = {"gold_count", "health", "team_death", "kda", "minion_farm_count"}
        assert expected.issubset(rois.keys())


# ── Resolution variance tests (slow) ─────────────────────────────────────────
#
# Scale factors and approximate resolutions (original is ~1440p, 2559x1439):
#   0.75 → ~1080p (1919x1079)
#   0.50 → ~720p  (1279x719)
#   0.33 → ~480p  (844x474)
#
# Tests are split by ROI type:
#   - Anchor detection + relative-offset ROIs (gold count, topright) → expected to pass
#   - Hardcoded-ratio ROIs (health) → expected to fail (xfail) at non-native resolutions

@pytest.mark.slow
class TestResolutionVariance:
    @pytest.mark.parametrize("scale_factor", [0.75, 0.5, 0.33])
    def test_gold_anchor_found_at_scale(self, test_image_path, gold_template_path, scale_factor):
        img = cv2.imread(test_image_path)
        assert img is not None
        resized = resize_image(img, scale_factor)
        h, w = resized.shape[:2]
        bbox, score = template_matching(resized, gold_template_path, threshold=0.3)
        assert bbox is not None, (
            f"Gold anchor not found at {scale_factor}x ({w}x{h}, score={score:.3f})"
        )

    @pytest.mark.parametrize("scale_factor", [0.75, 0.5, 0.33])
    def test_minion_anchor_found_at_scale(self, test_image_path, minion_template_path, scale_factor):
        img = cv2.imread(test_image_path)
        assert img is not None
        resized = resize_image(img, scale_factor)
        h, w = resized.shape[:2]
        bbox, score = template_matching(resized, minion_template_path, threshold=0.3)
        assert bbox is not None, (
            f"Minion anchor not found at {scale_factor}x ({w}x{h}, score={score:.3f})"
        )

    @pytest.mark.parametrize("scale_factor", [0.75, 0.5, 0.33])
    def test_gold_count_derived_roi_valid_at_scale(self, test_image_path, gold_template_path, scale_factor):
        """get_gold_count_region uses relative multipliers so should hold at any scale."""
        img = cv2.imread(test_image_path)
        assert img is not None
        resized = resize_image(img, scale_factor)
        img_h, img_w = resized.shape[:2]
        result = get_gold_count_region(resized, gold_template_path)
        assert result is not None
        gold_icon_roi, gold_count_roi = result
        for roi in (gold_icon_roi, gold_count_roi):
            x, y, w, h = roi
            assert w > 0 and h > 0, f"ROI has non-positive dimensions at scale {scale_factor}x"
            assert x >= 0 and y >= 0
            assert x + w <= img_w and y + h <= img_h, (
                f"ROI {roi} out of bounds ({img_w}x{img_h}) at scale {scale_factor}x"
            )

    @pytest.mark.parametrize("scale_factor", [0.75, 0.5, 0.33])
    def test_topright_derived_rois_valid_at_scale(self, test_image_path, minion_template_path, scale_factor):
        """get_topright_4rois uses relative multipliers so should hold at any scale."""
        img = cv2.imread(test_image_path)
        assert img is not None
        resized = resize_image(img, scale_factor)
        img_h, img_w = resized.shape[:2]
        result = get_topright_4rois(resized, minion_template_path)
        assert result is not None, f"get_topright_4rois returned None at scale {scale_factor}x"
        assert len(result) == 5
        for roi in result:
            _, _, w, h = roi
            assert w > 0 and h > 0, f"ROI has non-positive dimensions at scale {scale_factor}x"

    @pytest.mark.parametrize("scale_factor", [0.75, 0.5, 0.33])
    @pytest.mark.xfail(
        reason="get_health_region uses hardcoded pixel ratios calibrated for ~1439x2559. "
               "Expected to produce out-of-bounds ROIs at other resolutions."
    )
    def test_health_roi_in_bounds_at_scale(self, test_image_path, gold_template_path, scale_factor):
        img = cv2.imread(test_image_path)
        assert img is not None
        resized = resize_image(img, scale_factor)
        img_h, img_w = resized.shape[:2]
        gold_icon_roi, _ = get_gold_count_region(resized, gold_template_path)
        health_roi = get_health_region(resized, gold_icon_roi)
        x, y, w, h = health_roi
        assert w > 0 and h > 0
        assert x >= 0 and y >= 0
        assert x + w <= img_w and y + h <= img_h
