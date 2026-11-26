"""
This module contains algorithms to analyze gameplay video data and select important moments for highlights.

Input: the extracted data from gameplay video analysis using various techniques (e.g., event detection, emotion analysis).
Output: representation of important moments in the gameplay video, e.g., list of time segments.
"""

import json
import logging

logger = logging.getLogger(__name__)


def detect_kda_change(cv_features_data: dict, base_buffer: float = 2.5) -> list:
    """
    Detect moments when KDA (kills, deaths, or assists) changes from CV data.

    Args:
        cv_features_data: CV features JSON data
        buffer_seconds: Number of seconds before/after KDA change to include (default: 2.5)

    Returns:
        List of segments where KDA changed: [{"start_seconds": float, "end_seconds": float, "source": "cv_kda", "change_type": str}, ...]
    """
    buffer_dict = {
        "kills": {"pre_buffer": 5 * base_buffer, "post_buffer": base_buffer},
        "deaths": {"pre_buffer": 2 * base_buffer, "post_buffer": 3 * base_buffer},
        "assists": {"pre_buffer": 5 * base_buffer, "post_buffer": 2 * base_buffer},
    }
    kda_segments = []

    if not cv_features_data:
        return kda_segments

    # Get FPS from metadata
    fps = cv_features_data.get("metadata", {}).get("fps", 30.0)

    # Check each KDA component
    for stat_name in ["kills", "deaths", "assists"]:
        if stat_name not in cv_features_data:
            continue

        stat_clean = cv_features_data[stat_name].get("clean", {})

        if not stat_clean:
            continue

        # Keep keys as strings to match the dict
        frame_keys = sorted(stat_clean.keys(), key=lambda x: int(x))
        # print(f"{stat_name} frame_keys: {frame_keys}")

        if len(frame_keys) < 2:
            continue

        # Detect changes
        for i in range(1, len(frame_keys)):
            prev_frame_key = frame_keys[i - 1]
            curr_frame_key = frame_keys[i]

            prev_value = stat_clean[prev_frame_key]
            curr_value = stat_clean[curr_frame_key]

            if curr_value > prev_value:
                # KDA component changed! Calculate timestamp
                change_timestamp = int(curr_frame_key) / fps

                # Add segment with buffer
                kda_segments.append(
                    {
                        "start_seconds": max(
                            0, change_timestamp - buffer_dict[stat_name]["pre_buffer"]
                        ),
                        "end_seconds": change_timestamp
                        + buffer_dict[stat_name]["post_buffer"],
                        "source": "cv_kda",
                        "change_type": stat_name,
                        "change_delta": curr_value - prev_value,
                    }
                )

    return kda_segments


def detect_interesting_gold_segments(
    cv_features_data: dict, rel_up_threshold=0.8, pre_buffer=3.0, post_buffer=3.0
) -> list:
    """
    Detect moments when gold count changes from CV data. Include those where the rate of change is within 80% of the highest rate of change

    Args:
        cv_features_data: CV features JSON data

    Returns:
        List of segments where gold cnt changed: [{"start_seconds": float, "end_seconds": float, "source": "cv_gold", "change_type": str}, ...]
    """
    if not cv_features_data or "gold_count" not in cv_features_data:
        return []

    rates_dict = cv_features_data["gold_count"].get("rates", {})
    if not rates_dict:
        return []

    fps = cv_features_data.get("metadata", {}).get("fps", 30.0)

    # Only positive rates (gold increasing — kills, objectives, etc.)
    positive_rates = {f: r for f, r in rates_dict.items() if r > 0}
    if not positive_rates:
        return []

    max_rate = max(positive_rates.values())
    threshold = rel_up_threshold * max_rate

    segments = []
    for frame, rate in positive_rates.items():
        if rate >= threshold:
            timestamp = int(frame) / fps
            segments.append(
                {
                    "start_seconds": max(0.0, timestamp - pre_buffer),
                    "end_seconds": timestamp + post_buffer,
                    "source": "cv_gold",
                    "change_type": "gold",
                    "rate": rate,
                }
            )

    segments.sort(key=lambda x: x["start_seconds"])
    # print(f"Gold spike segments: {segments}")

    # for i, seg in enumerate(segments):
    #     print(f"{i}: {seg}")

    logger.info(
        f"Detected {len(segments)} interesting gold change segments with threshold {threshold} (max rate: {max_rate})"
    )
    return segments


def detect_interesting_minion_segments(
    cv_features_data: dict, rel_up_threshold=0.8, pre_buffer=3.0, post_buffer=3.0
) -> list:
    """
    Detect moments of high minion farm rate — large CS bursts signal wave clears
    or strong laning moments worth highlighting.
    """
    if not cv_features_data or "minion_farm_count" not in cv_features_data:
        return []

    rates_dict = cv_features_data["minion_farm_count"].get("rates", {})
    if not rates_dict:
        return []

    fps = cv_features_data.get("metadata", {}).get("fps", 30.0)

    positive_rates = {f: r for f, r in rates_dict.items() if r > 0}
    if not positive_rates:
        return []

    max_rate = max(positive_rates.values())
    threshold = rel_up_threshold * max_rate

    segments = []
    for frame, rate in positive_rates.items():
        if rate >= threshold:
            timestamp = int(frame) / fps
            segments.append(
                {
                    "start_seconds": max(0.0, timestamp - pre_buffer),
                    "end_seconds": timestamp + post_buffer,
                    "source": "cv_minion",
                    "change_type": "minion_spike",
                    "rate": rate,
                }
            )

    segments.sort(key=lambda x: x["start_seconds"])
    logger.info(f"Detected {len(segments)} interesting minion farm segments")
    return segments


def detect_interesting_health_segments(
    cv_features_data: dict,
    rel_threshold=0.8,
    respawn_threshold=0.8,
    pre_buffer=5.0,
    post_buffer=3.0,
) -> list:
    """
    Detect moments of significant HP change:
    - Large negative rate → taking heavy damage / near-death (highlight-worthy)
    - Large positive rate → healing burst (could be interesting, but peak positive
      is likely respawn at full HP — skip rates above respawn_threshold of max positive)
    """
    if not cv_features_data or "health_percentage" not in cv_features_data:
        return []

    rates_dict = cv_features_data["health_percentage"].get("rates", {})
    if not rates_dict:
        return []

    fps = cv_features_data.get("metadata", {}).get("fps", 30.0)

    neg_rates = {f: r for f, r in rates_dict.items() if r < 0}
    pos_rates = {f: r for f, r in rates_dict.items() if r > 0}

    segments = []

    # Negative spikes — heavy damage taken
    if neg_rates:
        min_rate = min(neg_rates.values())  # most negative
        threshold = rel_threshold * min_rate  # e.g. 80% of most-negative
        for frame, rate in neg_rates.items():
            if rate <= threshold:
                timestamp = int(frame) / fps
                segments.append(
                    {
                        "start_seconds": max(0.0, timestamp - pre_buffer),
                        "end_seconds": timestamp + post_buffer,
                        "source": "cv_health",
                        "change_type": "health_drop",
                        "rate": rate,
                    }
                )

    # Positive spikes — exclude respawn (top respawn_threshold % of positive rates)
    if pos_rates:
        max_pos_rate = max(pos_rates.values())
        respawn_cutoff = respawn_threshold * max_pos_rate
        heal_rates = {f: r for f, r in pos_rates.items() if r < respawn_cutoff}
        if heal_rates:
            threshold = rel_threshold * max(heal_rates.values())
            for frame, rate in heal_rates.items():
                if rate >= threshold:
                    timestamp = int(frame) / fps
                    segments.append(
                        {
                            "start_seconds": max(0.0, timestamp - pre_buffer),
                            "end_seconds": timestamp + post_buffer,
                            "source": "cv_health",
                            "change_type": "health_gain",
                            "rate": rate,
                        }
                    )

    segments.sort(key=lambda x: x["start_seconds"])
    logger.info(f"Detected {len(segments)} interesting health segments")
    return segments


def merge_overlapping_segments(segments):
    """
    Merge overlapping segments.

    Args:
        segments: List of segments with start_seconds and end_seconds

    Returns:
        Merged list of segments
    """
    if not segments:
        return []

    # Sort by start time
    sorted_segments = sorted(segments, key=lambda x: x["start_seconds"])

    merged = [sorted_segments[0].copy()]

    for current in sorted_segments[1:]:
        last = merged[-1]

        # Check if overlapping
        if current["start_seconds"] <= last["end_seconds"]:
            # Merge: extend the end time
            last["end_seconds"] = max(last["end_seconds"], current["end_seconds"])
            # Keep track of sources
            if "source" in current and "source" in last:
                if isinstance(last["source"], list):
                    if current["source"] not in last["source"]:
                        last["source"].append(current["source"])
                else:
                    if last["source"] != current["source"]:
                        last["source"] = [last["source"], current["source"]]
        else:
            merged.append(current.copy())

    total_duration = 0
    for seg in merged:
        seg["duration"] = seg["end_seconds"] - seg["start_seconds"]
        total_duration += seg["duration"]

    return merged


def merge_and_prune(highlight_segments, min_seg_duration=0.5, min_gap=3.0):
    """
    Merge two segments of small in-btw gap, and prune segments of too short duration.
    return the processed highlight segemnts
    """
    # Pass 1: merge segments with small gaps
    merged = []
    for segment in highlight_segments:
        if merged:
            last_segment = merged[-1]
            gap = segment["start_seconds"] - last_segment["end_seconds"]
            if gap <= min_gap:
                last_segment["end_seconds"] = segment["end_seconds"]
                src_a = last_segment.get("source", [])
                src_b = segment.get("source", [])
                if isinstance(src_a, str):
                    src_a = [src_a]
                if isinstance(src_b, str):
                    src_b = [src_b]
                last_segment["source"] = list(set(src_a + src_b))
                merged[-1] = last_segment
                continue
        merged.append(segment)

    # Pass 2: prune short segments
    result = [
        seg
        for seg in merged
        if seg["end_seconds"] - seg["start_seconds"] >= min_seg_duration
    ]

    for seg in result:
        seg["duration"] = seg["end_seconds"] - seg["start_seconds"]

    return result


# TODO use the audio info
def simple_interesting_segments_selector(
    cv_features_data, merged_event_timeline=None, vad_data=None
):
    """
    Select interesting moments from the extracted gameplay data.

    Input: the extracted data (cv, timeline, vad) from gameplay video analysis

    Output: segments_of_interest (list): List of dictionaries with 'start_timestamp' and 'end_timestamp'.
        Format: [{"start_seconds": float, "end_seconds": float}, ...]

    Combines:
    1. VLM event timeline (Fighting/Short Trade events)
    2. CV kda change detection
    3. Select all talking segments
    """
    highlights = []
    event_timeline_segments = []
    cv_segments = []

    # 1. Add VLM Fighting events (not using right now)
    if merged_event_timeline:
        for event in merged_event_timeline:
            etype = (
                event.get("event_type") or event.get("eventType") or event.get("type")
            )
            if etype == "Fighting/Short Trade":
                start = event.get("start_seconds") or event.get("start") or 0.0
                end = event.get("end_seconds") or event.get("end") or 0.0
                try:
                    start_f = float(start)
                    end_f = float(end)
                except Exception:
                    continue
                if end_f <= start_f:
                    continue
                event_timeline_segments.append(
                    {
                        "start_seconds": start_f,
                        "end_seconds": end_f,
                        "source": "vlm_fighting",
                    }
                )

    # 2. Add CV kill events
    if cv_features_data:
        kda_segments = detect_kda_change(cv_features_data, base_buffer=3)
        cv_segments.extend(kda_segments)

    # 3 add VAD
    # ? we can filter to only add speech >= certain duration later
    if vad_data:
        for el in vad_data:
            highlights.append(
                {
                    "start_seconds": el["start"],
                    "end_seconds": el["end"],
                    "source": "vad",
                }
            )

    # add gold, minion, health
    gold_seg = detect_interesting_gold_segments(cv_features_data)
    cv_segments.extend(gold_seg)
    minion_seg = detect_interesting_minion_segments(cv_features_data)
    cv_segments.extend(minion_seg)
    health_seg = detect_interesting_health_segments(cv_features_data)
    cv_segments.extend(health_seg)

    # hardcode to always include the first 10s and last 10s
    if cv_features_data:
        video_duration = cv_features_data.get("metadata", {}).get("duration", 0.0)
        if video_duration > 0:
            highlights.append(
                {
                    "start_seconds": 0.0,
                    "end_seconds": min(10.0, video_duration),
                    "source": "first 10s",
                }
            )
            highlights.append(
                {
                    "start_seconds": max(0.0, video_duration - 10.0),
                    "end_seconds": video_duration,
                    "source": "last 10s",
                }
            )

    # 4. Get highlight, merge overlapping segments
    highlights.extend(cv_segments)
    if highlights:
        highlights = merge_overlapping_segments(highlights)

    # merge and prune
    highlights = merge_and_prune(highlights, min_seg_duration=0.25)

    return highlights


if __name__ == "__main__":
    # test gold cnt
    with open(
        "output/BAUS UDYR LEVEL TWO WAVE TECH 😂_720p_cv_features.json", "r"
    ) as file:
        sample_cv_data = json.load(file)
    detect_interesting_gold_segments(sample_cv_data)
    exit()

    # Example usage
    sample_timeline_data = [
        {
            "start_seconds": 10.0,
            "end_seconds": 25.0,
            "event_type": "Fighting/Short Trade",
            "significance": "High",
        },
        {
            "start_seconds": 30.0,
            "end_seconds": 50.0,
            "event_type": "Farming/Laning",
            "significance": "Low",
        },
        {
            "start_seconds": 55.0,
            "end_seconds": 70.0,
            "event_type": "Fighting/Short Trade",
            "significance": "High",
        },
    ]
    sample_cv_data = {}
    with open("output/cv_features.json", "r") as file:
        sample_cv_data = json.load(file)
    highlights = simple_interesting_segments_selector(
        cv_features_data=sample_cv_data, merged_event_timeline=sample_timeline_data
    )
    print("Selected Highlights:")
    print(highlights)
