import json
import logging
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol

import cv2
import easyocr
import numpy as np

from lol_highlight.filters.cv_features.template_matching import TemplateMatchingROI
from lol_highlight.models import RawCVFeatures, VideoInfo


@dataclass(frozen=True, slots=True)
class CVSettings:
    """Settings for the cv_features filter. Values come from config.py presets."""

    sample_interval_sec: float = 1  # read the UI once per this many seconds of video
    workers: int = 4  # parallel extraction processes


class CVFeaturesFilter:
    def __init__(self, settings: CVSettings = CVSettings()) -> None:
        self.settings = settings

    def run(self, video: VideoInfo, debug_dir: Path | None = None) -> RawCVFeatures:
        """debug_dir: if given, the template-matching ROI image is saved there."""
        data = extract_features(
            str(video.path),
            sample_interval_sec=self.settings.sample_interval_sec,
            n_workers=self.settings.workers,
            visualize_template_matching=debug_dir is not None,
            output_dir=str(debug_dir) if debug_dir is not None else "outputs",
        )
        return RawCVFeatures.from_json(data)


_FEATURE_KEYS = [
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

# ? should i make this file a class

logger = logging.getLogger(__name__)


def detect_rois_robust(
    cap: cv2.VideoCapture,
    roi_detector: "ROIDetector",
    n_samples: int = 5,
    save_path: str | None = None,
) -> dict[str, tuple[int, int, int, int]]:
    """
    Sample n_samples frames spread across the first half of the video and merge ROI
    detections, taking the first successful detection per ROI key.
    Seeks cap back to frame 0 when done.
    """
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Sample between 5%–50% of the video to skip loading screens
    positions = [int(total_frames * frac) for frac in np.linspace(0.05, 0.5, n_samples)]

    merged: dict[str, tuple[int, int, int, int]] = {}
    last_frame: np.ndarray | None = None
    for frame_idx in positions:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            continue
        last_frame = frame
        rois = roi_detector.detect_all_rois(frame)
        for key, roi in rois.items():
            if key not in merged:
                merged[key] = roi
        if len(merged) == 5:
            break

    # Save visualisation of the merged ROIs on the last read frame if requested
    if merged and save_path and last_frame is not None:
        from lol_highlight.filters.cv_features.template_matching import draw_rois

        draw_rois(last_frame, merged, save_path)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return merged


# interface for ROI detector
class ROIDetector(Protocol):
    def detect_all_rois(
        self, frame: np.ndarray
    ) -> dict[str, tuple[int, int, int, int]]:
        """Detect all ROIs in the first frame."""
        ...

    # ? is this interface really needed, or should i just use the TemplateMatchingROI class? maybe this is needed for the later emotion analyzer yeah


def process_health_roi_for_heatlh_percentage(
    roi_frame, features_dict, current_idx
) -> bool:
    """
    Extract raw health bar green column count using pixel-based color detection.
    Counts columns where >= 30% of column height is green and stores the raw count
    in health_bar_width_raw. health_percentage is computed in post-processing
    (timeseries_processing.py) after finding the max across all frames.

    Returns:
        bool: True if extraction succeeded, False otherwise
    """
    if roi_frame.size == 0:
        return False

    hsv = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2HSV)

    lower_green = np.array([25, 50, 80])
    upper_green = np.array([100, 255, 255])
    green_mask = cv2.inRange(hsv, lower_green, upper_green)

    col_height = roi_frame.shape[0]
    min_pixels = col_height * 0.3  # column must be >= 30% green to count

    green_cols = int(((green_mask > 0).sum(axis=0) >= min_pixels).sum())

    features_dict["health_bar_width_raw"]["raw"][current_idx] = green_cols
    return True


# Helper function for OCR processing
def process_roi_ocr(roi_frame, feature_name, features_dict, frame_idx, reader) -> bool:
    """
    Extract text from an ROI with feature-specific validation using EasyOCR, and update the
    provided ``features_dict`` in place for the given frame index.

    Args:
        roi_frame: Cropped image region (numpy array) containing the ROI to be processed.
        feature_name: One of 'gold_count', 'team_death', 'kda', 'minion_farm_count', 'health'.
        features_dict: Dictionary holding per-feature data; updated in place with extracted values.
        frame_idx: Integer index of the current frame used to store values in ``features_dict``.
        reader: EasyOCR reader instance used to perform text recognition.

    Returns:
        bool: True if valid text was extracted and ``features_dict`` was updated, False otherwise.
    """
    import re

    # preprocess the roi: grayscale, upscale, then binary threshold
    gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
    upscaled = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    _, thresh = cv2.threshold(upscaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    processed_roi_frame = thresh

    # show the original img and binary threshold side by side for debug
    if logger.isEnabledFor(logging.DEBUG):
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].imshow(cv2.cvtColor(roi_frame, cv2.COLOR_BGR2RGB))
        axes[0].set_title(f"Original {feature_name}")
        axes[1].imshow(thresh, cmap="gray")
        axes[1].set_title(f"Thresholded {feature_name}")
        plt.show()

    # EasyOCR returns list of (bbox, text, confidence) tuples
    # We use detail=0 to get just the text strings
    results = reader.readtext(processed_roi_frame, detail=0)

    # Combine all detected text into a single string
    text = " ".join(results).strip()

    # Feature-specific validation
    if feature_name == "gold_count":
        # Remove common separators
        text = text.replace(".", "").replace(",", "").replace(" ", "")
        if text.isdigit():
            features_dict[feature_name]["raw"][frame_idx] = int(text)
            return True
        else:
            return False

    # team_death feature handling is intentionally disabled; OCR logic can be added here if needed in the future.

    elif feature_name == "kda":
        # Expected format: "1/0/1"
        match = re.search(r"(\d+)\s*/\s*(\d+)\s*/\s*(\d+)", text)
        if match:
            features_dict["kills"]["raw"][frame_idx] = int(match.group(1))
            features_dict["deaths"]["raw"][frame_idx] = int(match.group(2))
            features_dict["assists"]["raw"][frame_idx] = int(match.group(3))
            # Calculate KDA score: (K+A)/max(D,1)
            kda_score = (int(match.group(1)) + int(match.group(3))) / max(
                int(match.group(2)), 1
            )
            features_dict["kda_score"]["raw"][frame_idx] = kda_score
            return True
        return False

    elif feature_name == "minion_farm_count":
        text = text.replace(".", "").replace(",", "").replace(" ", "")
        if text.isdigit():
            features_dict["minion_farm_count"]["raw"][frame_idx] = int(text)
            return True
        else:
            return False

    elif feature_name == "health":
        # Parse current_hp/max_hp from either '892/1470' or two separate tokens ['1338', '2654']
        if len(results) == 0:
            return False
        current_hp = max_hp = None
        if "/" in results[0]:
            parts = results[0].split("/")
            if (
                len(parts) == 2
                and parts[0].strip().isdigit()
                and parts[1].strip().isdigit()
            ):
                current_hp, max_hp = int(parts[0].strip()), int(parts[1].strip())
        elif (
            len(results) >= 2
            and results[0].strip().isdigit()
            and results[1].strip().isdigit()
        ):
            current_hp, max_hp = int(results[0].strip()), int(results[1].strip())

        if current_hp is None or max_hp is None:
            return False
        if max_hp <= 0 or current_hp < 0 or current_hp > max_hp:
            return False

        features_dict["health_current"]["raw"][frame_idx] = current_hp
        features_dict["health_max"]["raw"][frame_idx] = max_hp
        return True

    return False


def _worker_chunk(
    video_path: str,
    frame_indices: list[int],
    rois: dict[str, tuple[int, int, int, int]],
) -> dict[str, dict]:
    """
    Subprocess worker: opens its own VideoCapture and EasyOCR reader, processes the
    given frame indices, and returns a partial features dict (only the 'raw' sub-dicts).

    Seeks once to the start of the chunk, then uses cap.grab() to advance without
    decoding and cap.retrieve() only on sampled frames. This avoids both the keyframe
    snap of per-frame seeking and the full-decode cost of cap.read() on every frame.
    """
    reader = easyocr.Reader(["en"], gpu=True, verbose=False)
    cap = cv2.VideoCapture(video_path)

    partial: dict[str, dict] = {k: {"raw": {}} for k in _FEATURE_KEYS}

    target_set = set(frame_indices)
    start_frame = frame_indices[0]
    end_frame = frame_indices[-1]

    # One seek to the start of this worker's range (keyframe snap is acceptable here
    # since start_frame is the first *sampled* frame, and its snap error is bounded
    # by the keyframe interval which is typically < sample_interval_sec)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    current_idx = int(
        cap.get(cv2.CAP_PROP_POS_FRAMES)
    )  # actual landed frame after snap

    if not cap.grab():  # prime buffer so the first retrieve() has a valid frame
        cap.release()
        return partial

    while current_idx <= end_frame:
        if current_idx in target_set:
            ret, frame = cap.retrieve()
            if ret:
                for roi_name, coords in rois.items():
                    if roi_name == "team_death":
                        continue
                    x, y, w, h = coords
                    roi_img = frame[y : y + h, x : x + w]
                    if roi_img.size == 0:
                        continue
                    if roi_name == "health":
                        process_health_roi_for_heatlh_percentage(
                            roi_img, partial, current_idx
                        )
                        process_roi_ocr(roi_img, "health", partial, current_idx, reader)
                        continue
                    process_roi_ocr(roi_img, roi_name, partial, current_idx, reader)

        if not cap.grab():
            break
        current_idx += 1

    cap.release()
    return partial


def extract_features(
    video_path: str,
    roi_detector: Optional[ROIDetector] = None,
    ocr_reader: Optional[easyocr.Reader] = None,
    sample_interval_sec: float = 2.0,
    debug: bool = False,
    n_workers: int = 4,
    visualize_template_matching: bool = True,
    output_dir: str = "outputs",
) -> dict[str, Any]:
    """
    Extract time-series features using OCR and handles composite ROI parsing.

    Uses multiprocessing (Option A): frame indices are split into n_workers chunks,
    each worker owns its own VideoCapture and EasyOCR reader. The ocr_reader argument
    is ignored when n_workers > 1 (each subprocess creates its own).
    """
    if roi_detector is None:
        roi_detector = TemplateMatchingROI()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video at {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps
    frame_interval = int(fps * sample_interval_sec)

    video_name = os.path.splitext(os.path.basename(video_path))[0]
    save_path = None
    if visualize_template_matching:
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, f"{video_name}_template_matching.png")
    rois = detect_rois_robust(cap, roi_detector, save_path=save_path)
    cap.release()

    if not rois:
        raise ValueError("Failed to detect initial ROIs")

    # All frame indices that will be sampled
    all_indices = list(range(frame_interval, total_frames, frame_interval))
    total_samples = len(all_indices)

    # Contiguous split: each worker owns a sequential range so grab() advances forward.
    # Round-robin would interleave indices and force grab() to traverse large gaps.
    # Use ceil division so remainder frames are absorbed into the last chunk rather than
    # spilling into an extra (n_workers+1)-th chunk.
    actual_workers = min(n_workers, len(all_indices))
    chunk_size = math.ceil(len(all_indices) / actual_workers)
    chunks = [
        all_indices[i : i + chunk_size] for i in range(0, len(all_indices), chunk_size)
    ]
    chunks = [c for c in chunks if c]  # drop empty chunks for short videos

    logger.info(
        f"Parallel extraction: {total_samples} frames across {len(chunks)} workers"
    )

    # Schema of the return dictionary / json
    features: dict[str, Any] = {
        "metadata": {
            "fps": fps,
            "video_path": video_path,
            "sample_interval_sec": sample_interval_sec,
            "video_duration": duration_sec,
        },
        "gold_count": {"raw": {}},
        "kills": {"raw": {}},
        "deaths": {"raw": {}},
        "assists": {"raw": {}},
        "kda_score": {"raw": {}},
        "minion_farm_count": {"raw": {}},
        "health_bar_width_raw": {"raw": {}},
        "health_percentage": {"raw": {}},
        "health_current": {"raw": {}},
        "health_max": {"raw": {}},
        # "team_death": {"raw": {}}
    }

    with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
        futures = {
            pool.submit(_worker_chunk, video_path, chunk, rois): i
            for i, chunk in enumerate(chunks)
        }
        completed = 0
        for fut in as_completed(futures):
            partial = fut.result()
            for key in _FEATURE_KEYS:
                features[key]["raw"].update(partial[key]["raw"])
            completed += 1
            logger.info(f"  Worker done ({completed}/{len(chunks)})")

    # Log extraction summary
    logger.info("\n=== Extraction Summary ===")
    for feature in [
        "gold_count",
        "kills",
        "deaths",
        "assists",
        "minion_farm_count",
        "kda_score",
        "health_bar_width_raw",
        "health_current",
        "health_max",
    ]:
        if feature in features and "raw" in features[feature]:
            success_count = len(features[feature]["raw"])
            success_rate = (
                (success_count / total_samples * 100) if total_samples > 0 else 0
            )
            logger.info(
                f"  {feature}: {success_count}/{total_samples} samples ({success_rate:.1f}%)"
            )
            if success_rate < 50:
                logger.warning(f"  ⚠️  Low success rate for {feature}!")

    # Sort raw dicts by frame index (workers may complete out of order)
    for key in _FEATURE_KEYS:
        features[key]["raw"] = dict(sorted(features[key]["raw"].items()))

    return features


def save_to_json(data: dict, path: str) -> bool:
    """
    Save the time-series features to a json file, return bool indicating successful or not
    """
    try:
        with open(path, "w") as f:
            json.dump(data, f, indent=4)
        return True
    except Exception as e:
        logger.error(f"Failed to save JSON: {e}")
        return False


def main():
    # run the ocr function to test the ocr, no other parametes other than the img
    test_img_path = "data/teams_death.png"
    test_img = cv2.imread(test_img_path)
    if test_img is None:
        logger.error(f"Failed to read test image at {test_img_path}")
        return
    reader = easyocr.Reader(["en"])
    features = {
        "health_percentage": {"raw": {}},
        "health_current": {"raw": {}},
        "health_max": {"raw": {}},
    }

    success = process_roi_ocr(
        roi_frame=test_img,
        feature_name="health",
        features_dict=features,
        frame_idx=0,
        reader=reader,
    )

    if success:
        print("Successfully processed OCR:")
        print(f"Current HP: {features['health_current']['raw'].get(0)}")
        print(f"Max HP: {features['health_max']['raw'].get(0)}")
        print(f"Percentage: {features['health_percentage']['raw'].get(0)}")
    else:
        print("Failed to process OCR for the test image.")


if __name__ == "__main__":
    main()
