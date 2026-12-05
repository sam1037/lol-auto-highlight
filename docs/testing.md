# Testing

```bash
uv run pytest                 # everything (~10 s)
uv run pytest -m "not slow"   # skip the real-screenshot tests
uv run pytest tests/test_golden.py   # just the regression check
```

No video is needed: tests use the bundled data in `data/` and `tests/fixtures/`.

## What's covered

| File | Type | What it checks |
| --- | --- | --- |
| `test_cv_feature_extractor.py` | unit | OCR text → numbers (gold, KDA, minions, current/max HP), with a mock OCR reader |
| `test_template_matching.py` (fast) | unit | template matching on synthetic images: finds the pattern, threshold, bad inputs |
| `test_template_matching.py` (`slow`) | component | real screenshot (`tests/fixtures/test_image.png`, 2559×1439) downscaled to 0.75/0.5/0.33×: anchors found, derived ROIs valid and in bounds |
| `test_models.py` | unit | every bundled data file loads into the `models.py` types and saves back unchanged |
| `test_golden.py` | integration (golden master) | `CleanFilter`, `ScoreFilter` and `run_pipeline` reproduce saved outputs exactly |
| `test_review_fixes.py` | unit | URL run naming, `-d` with no video duration, download handling (fake yt-dlp: playlists rejected, mp4 only, readable errors), CLI flags used by `scripts/` |

### Golden-master tests (`test_golden.py`)

The safety net for refactors. Covers everything after CV extraction:

```
data/cv_features + data/vad → clean → score → highlights
```

- `test_clean_matches_bundled`: strips the bundled CV features to raw values, reruns `CleanFilter`, expects the stored `clean` / `rates` exactly.
- `test_highlights_match_golden`: `ScoreFilter` on 5 videos × 3 modes (`-r 0.45`, `-r 0.1`, `-t 1.0`), expects `tests/fixtures/golden/{video}_{mode}.json` exactly.
- `test_pipeline_matches_golden`: the same 15 cases end to end through `run_pipeline`, checking the `highlights.json` it writes.

Comparison is exact. The only normalisation is sorting each segment's `source` list (it's built from a set).

## Not covered

- CV extraction end to end (`extract_features`, EasyOCR, worker processes): needs video.
- Health bar colour segmentation (`process_health_roi_for_heatlh_percentage`). `data/healthbar/` has 0/62/75/100% images that would make a good unit test.
- Template matching *position* correctness: tests check ROIs are valid, not that they land on the right UI element.
- Video cutting, VAD extraction and real URL downloads (download logic is tested against a fake yt-dlp).
- `-d` end to end: the golden files cover `-r` and `-t` only.

## Regenerating golden files

Only when a behaviour change is **intended** (and say so in the commit message). Run from the repo root:

```bash
tmp=$(mktemp -d)
for v in cho gragas only_baus poppy sion; do
  for m in "r045 -r 0.45" "r010 -r 0.1" "t1 -t 1.0"; do
    set -- ${=m}   # zsh; in bash use: set -- $m
    uv run lol-highlight --cv-features data/cv_features/$v.json --vad-data data/vad/$v.json \
      $2 $3 --quiet -o $tmp/${v}_$1
    cp $tmp/${v}_$1/*/*_highlights.json tests/fixtures/golden/${v}_$1.json
  done
done
```

`lol-highlight` is the `src/lol_highlight/cli.py` entry point (formerly `src/main.py`).
