# This file test with template matching to extract useful timeseries data from lol videos

import argparse
from pathlib import Path

import cv2
import easyocr
import numpy as np

DEBUG = False

TEMPLATES_DIR = Path(__file__).resolve().parents[2] / "assets" / "templates"


# class to wrap the template matching ROIs
class TemplateMatchingROI:
    def __init__(
        self,
        gold_template_path: str = str(TEMPLATES_DIR / "lolGoldUI.png"),
        minion_template_path: str = str(TEMPLATES_DIR / "minionCountUI.png"),
    ):
        self.gold_template_path = gold_template_path
        self.minion_template_path = minion_template_path

    # todo handle err/ exception
    def detect_all_rois(
        self,
        frame: np.ndarray,
        save_path: str | None = None,
    ) -> dict[str, tuple[int, int, int, int]]:
        """
        Detect the needed 5 ROIs, return a dict that map roi name to its roi coord.
        roi names: gold_count, health, team_death, kda, minion_farm_count

        If save_path is provided, saves a visualisation with labeled bounding boxes.
        """
        rois = {}

        # Gold + Health
        result = get_gold_count_region(frame, self.gold_template_path)
        if result:
            gold_icon_region, gold_count_roi = result
            rois["gold_count"] = gold_count_roi

            health_roi = get_health_region(frame, gold_icon_region)
            rois["health"] = health_roi

        # KDA, farm, team deaths
        topright_5rois = get_topright_4rois(frame, self.minion_template_path)
        if topright_5rois:
            _, team_death_ROI, kda_ROI, minion_farm_count_ROI, _ = topright_5rois
            rois["team_death"] = team_death_ROI
            rois["kda"] = kda_ROI
            rois["minion_farm_count"] = minion_farm_count_ROI

        if rois and save_path:
            draw_rois(frame, rois, save_path)

        return rois


# ? should these be methods inside the class?
def template_matching(
    source_image,
    template_image_path,
    threshold=0.3,
    scales=np.linspace(0.25, 2.0, 20),
    search_region: tuple[float, float, float, float] | None = None,
) -> tuple[tuple[int, int, int, int] | None, float]:
    """
    Perform scale-invariant template matching to find the best match of a template in a source image.

    Args:
        source_image: Path to the source image or the image in memory (nd array).
        template_image_path: Path to the template image.
        threshold: Confidence threshold for a match to be considered valid (0.0 to 1.0).
        scales: A range of scales to check for the template.
        search_region: Optional (x0, y0, x1, y1) as fractions of image size (0.0–1.0) to
            restrict the search area. Returned coordinates are in full-image space.
            Example: (0.65, 0.0, 1.0, 0.15) searches the top-right 35%×15% of the image.

    Returns:
        A tuple (x, y, w, h) for the best bounding box, where (x, y) is at top left corner, or None if no match is found above the threshold.
        The confidence score of the best match.
    """
    # Load images
    if isinstance(source_image, str):
        source_image = cv2.imread(source_image)
    elif isinstance(source_image, np.ndarray):
        source_image = source_image
    else:
        raise TypeError("source_image must be a file path (str) or a NumPy array.")
    if source_image is None:
        raise ValueError("Could not read source image from data.")

    # Crop to search region and remember offset for coordinate restoration
    img_h, img_w = source_image.shape[:2]
    if search_region is not None:
        rx0, ry0, rx1, ry1 = search_region
        px0 = int(rx0 * img_w)
        py0 = int(ry0 * img_h)
        px1 = int(rx1 * img_w)
        py1 = int(ry1 * img_h)
        source_image = source_image[py0:py1, px0:px1]
        offset_x, offset_y = px0, py0
    else:
        offset_x, offset_y = 0, 0

    template = cv2.imread(template_image_path)
    if template is None:
        print("Error loading template.")
        return None, 0.0

    # Convert to grayscale for better matching
    source_gray = cv2.cvtColor(source_image, cv2.COLOR_BGR2GRAY)
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    (tH, tW) = template_gray.shape[:2]

    best_match = None
    best_score = -1

    # Loop over the scales of the image
    for scale in scales:
        # Resize the template according to the scale, and keep track of the ratio of the resizing
        resized_w, resized_h = int(tW * scale), int(tH * scale)
        if resized_w == 0 or resized_h == 0:
            continue
        resized = cv2.resize(template_gray, (resized_w, resized_h))

        # If the resized template is larger than the source image, then break from the loop
        if (
            resized.shape[0] > source_gray.shape[0]
            or resized.shape[1] > source_gray.shape[1]
        ):
            continue

        # Perform template matching
        result = cv2.matchTemplate(source_gray, resized, cv2.TM_CCOEFF_NORMED)
        (_, max_val, _, max_loc) = cv2.minMaxLoc(result)

        # If we have found a new maximum correlation value, then update the best match
        if max_val > best_score:
            best_score = max_val
            best_match = (
                max_loc[0] + offset_x,
                max_loc[1] + offset_y,
                resized_w,
                resized_h,
            )

    # If a match was found with a score above the threshold, return it
    if best_score > threshold:
        return best_match, best_score

    print("No area that match the template with high confidence found")
    return None, best_score


# TODO type hints
# ? move this to a util file?
def draw_boxes(source_image, matches, output_path=None):
    """
    Draw rectangles around matched areas, show as a popup window, also save the img if provided path
    matches: list of ROI (4-tuple)
    """
    if isinstance(source_image, str):
        source_image = cv2.imread(source_image)
    elif isinstance(source_image, np.ndarray):
        source_image = source_image
    else:
        raise TypeError("source_image must be a file path (str) or a NumPy array.")

    if source_image is None:
        raise ValueError("Could not read source image from data.")

    for x, y, w, h in matches:
        cv2.rectangle(source_image, (x, y), (x + w, y + h), (0, 255, 0), 2)

    if output_path:
        cv2.imwrite(output_path, source_image)
    else:
        cv2.imshow("Matches", source_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def draw_rois(
    frame: np.ndarray,
    rois: dict[str, tuple[int, int, int, int]],
    output_path: str | None = None,
) -> None:
    """
    Draw labeled bounding boxes for each ROI on the frame.
    Saves to output_path if provided, otherwise shows a popup window.
    """
    vis = frame.copy()
    for name, (x, y, w, h) in rois.items():
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            vis, name, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
        )

    if output_path:
        cv2.imwrite(output_path, vis)
    else:
        cv2.imshow("ROIs", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# TODO add type hint
def get_gold_count_region(
    source_image: str | np.ndarray, gold_icon_template_path: str
) -> None | tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """
    Draw the rect on the gold count, given the src image and gold icon match box

    Returns:
        Tuple of (ROI of gold icon, ROI of gold count)
    """

    # --- 1. HANDLE INPUT: Check if input is a path or a NumPy array ---
    if isinstance(source_image, str):
        source_image = cv2.imread(source_image)
    elif isinstance(source_image, np.ndarray):
        source_image = source_image
    else:
        raise TypeError("source_image must be a file path (str) or a NumPy array.")

    if source_image is None:
        raise ValueError("Could not read source image from data.")

    # get gold icon match box from template matching — restrict to bottom-right quadrant
    gold_icon_match_box, score = template_matching(
        source_image,
        gold_icon_template_path,
        threshold=0.8,
        search_region=(0.5, 0.5, 1.0, 1.0),
    )
    if not gold_icon_match_box:
        # handle error / exeception properly
        raise ValueError("Gold icon match box not found. Template matching failed.")

    # find the ROI (gold count)
    img_h, img_w = source_image.shape[:2]
    x, y, w, h = gold_icon_match_box
    new_x = np.clip(x + w, 0, img_w - 1)
    new_y = np.clip(y, 0, img_h - 1)
    new_h = np.clip(int(1.1 * h), 0, img_h - new_y)
    new_w = np.clip(int(2.5 * w), 0, img_w - new_x)
    gold_count_match_box = (int(new_x), int(new_y), int(new_w), int(new_h))

    print(f"gold count box: {gold_count_match_box}")

    return (gold_icon_match_box, gold_count_match_box)


def get_health_region(
    source_image: str | np.ndarray,
    gold_icon_region: tuple[int, int, int, int],
    debug=DEBUG,
) -> None | tuple[int, int, int, int]:
    """
    This function use the gold icon region coord to get the region of the health bar

    Returns:
        region of the health bar represented by 4-tuple
    """

    if isinstance(source_image, str):
        source_image = cv2.imread(source_image)
    elif isinstance(source_image, np.ndarray):
        source_image = source_image
    else:
        raise TypeError("source_image must be a file path (str) or a NumPy array.")

    if source_image is None:
        raise ValueError("Could not read source image from data.")

    img_height, img_width = source_image.shape[:2]
    print(f"img width: {img_width}, img height: {img_height}")

    x, y, w, h = gold_icon_region

    x_safe_margin = int(0.001 * img_width)
    y_safe_margin = int(0.001 * img_height)

    new_y = int((1390 / 1405) * y - y_safe_margin)
    new_w = int((372 / 27) * w + 2 * x_safe_margin)
    new_h = int((18 / 26) * h + 2 * y_safe_margin)

    new_x = int((1400 / 1439) * x - new_w - x_safe_margin)

    # draw box for debug
    if debug:
        debug_img = source_image.copy()
        cv2.rectangle(
            debug_img,
            (int(new_x), int(new_y)),
            (int(new_x + new_w), int(new_y + new_h)),
            (0, 255, 0),
            2,
        )
        cv2.imshow("health bar region", debug_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return (int(new_x), int(new_y), int(new_w), int(new_h))


def get_topright_4rois(
    source_image: str | np.ndarray, template_path: str
) -> None | list[tuple[int, int, int, int]]:  # TODO helper type class for the 4-tuple
    """
    Use scale invariant template matching and relative positioning

    Returns:
        list of 5 4-tuples that represent ROIs of minion count UI, teams deaths, kda, minion farm count, and in game time
    """

    # --- 1. HANDLE INPUT: Check if input is a path or a NumPy array ---
    if isinstance(source_image, str):
        source_image = cv2.imread(source_image)
    elif isinstance(source_image, np.ndarray):
        source_image = source_image
    else:
        raise TypeError("source_image must be a file path (str) or a NumPy array.")

    if source_image is None:
        raise ValueError("Could not read source image from data.")
        return

    # use template matching to get position of the static minion UI — restrict to top-right region
    match, score = template_matching(
        source_image, template_path, search_region=(0.65, 0.0, 1.0, 0.3)
    )
    if not match:
        print("no match found for minion UI")
        return None
    print(f"minion UI match: {match}")
    # draw_boxes(source_image, [match], output_path="output/topright.jpg")
    uix, uiy, uiw, uih = match
    img_h, img_w = source_image.shape[:2]

    # team deaths
    vertical_offset = int(-uih * 0.3)
    common_y = max(0, uiy + vertical_offset)
    common_h = int(uih * 1.2727)

    tdx = int(uix * 0.8821)
    tdw = int(uiw * 4.1304)

    # kda
    kdax = int(uix * 0.9468)
    kdaw = int(uiw * 4.348)

    # minion farm
    farmx = int(uix * 1.0106)
    farmw = int(uiw * 2.4348)

    # time
    timex = int(uix * 1.0532)
    timew = int(uiw * 2.6957)

    def clip_roi(roi):
        x, y, w, h = roi
        x1 = np.clip(x, 0, img_w)
        y1 = np.clip(y, 0, img_h)
        x2 = np.clip(x + w, 0, img_w)
        y2 = np.clip(y + h, 0, img_h)
        return (int(x1), int(y1), int(max(0, x2 - x1)), int(max(0, y2 - y1)))

    output = [
        clip_roi(match),
        clip_roi((tdx, common_y, tdw, common_h)),
        clip_roi((kdax, common_y, kdaw, common_h)),
        clip_roi((farmx, common_y, farmw, common_h)),
        clip_roi((timex, common_y, timew, common_h)),
    ]

    return output


# Example usage
if __name__ == "__main__":
    # parse arg
    parser = argparse.ArgumentParser(
        description="Template matching for League of Legends UI elements"
    )
    parser.add_argument(
        "-s",
        "--source",
        type=str,
        default="data/image_baus.png",
        help="Path to the source image",
    )
    parser.add_argument(
        "-t",
        "--template",
        type=str,
        default=str(TEMPLATES_DIR / "lolGoldUI.png"),
        help="Path to the template image",
    )
    parser.add_argument(
        "-m",
        "--minion-template",
        type=str,
        default=str(TEMPLATES_DIR / "minionCountUI.png"),
        help="Path to the minion count UI template",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default="outputs/template_matching_result.jpg",
        help="Path to save the output image",
    )

    args = parser.parse_args()

    source_path = args.source
    goldUI_template_path = args.template
    minionUI_template_path = args.minion_template
    output_path = args.output

    print(f"source img: {source_path}")
    print(f"template img: {goldUI_template_path}")

    # get ROIs with template matching
    gold_icon_region, gold_count_region = get_gold_count_region(
        source_path, goldUI_template_path
    )

    print(f"gold icon region: {gold_icon_region}")

    if not gold_count_region:
        print("no gold count region found")
        exit()

    topright_4rois = get_topright_4rois(source_path, minionUI_template_path)
    if not topright_4rois:
        print("no topright 4 region found")
        exit()

    # template matching and OCR for gold count
    reader = easyocr.Reader(["en", "fr"], gpu=False, verbose=False)

    source_image = cv2.imread(source_path)
    if source_image is None:
        exit()
    x, y, w, h = gold_count_region
    gold_count_image = source_image[y : y + h, x : x + w]
    text_easyocr_gold = reader.readtext(gold_count_image, detail=0)
    print(f"Gold count easyocr: {text_easyocr_gold}")

    # template matching and OCR for topright 4 rois
    topright_easyocr_results = []
    if topright_4rois is not None:
        for roi in topright_4rois:
            x, y, w, h = roi
            target_img = source_image[y : y + h, x : x + w]
            text_easyocr = reader.readtext(target_img, detail=0)
            topright_easyocr_results.append(text_easyocr)

    # template matching for health bar region
    health_region = get_health_region(source_image, gold_icon_region, debug=DEBUG)
    print(f"health bar region: {health_region}")
    health_region_img = source_image[
        health_region[1] : health_region[1] + health_region[3],
        health_region[0] : health_region[0] + health_region[2],
    ]
    text_easyocr_health = reader.readtext(health_region_img, detail=0)

    # Print all easyOCR results collectively
    print("\n--- EasyOCR Results ---")
    print(f"Gold count: {text_easyocr_gold}")
    print(f"Top-right ROIs: {topright_easyocr_results}")
    print(f"Health bar: {text_easyocr_health}")

    # draw all boxes and save
    draw_boxes(
        source_path,
        [gold_icon_region, gold_count_region, health_region, *topright_4rois],
        output_path,
    )
