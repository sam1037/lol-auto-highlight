# lol-auto-highlight

Automatic highlight generation for League of Legends gameplay videos.

Given the raw gameplay footage, the pipeline reads the game's on-screen UI (KDA, gold, minion count, health) with OCR and template matching, detects voice activity in the audio, combines these signals into a smoothed "importance" heatmap, and cuts the most important moments into a highlight video of your selected length.

<p align="center">
  <img src="docs/images/only_baus_heatmap_3in1.png" width="85%" alt="Signal heatmap and importance score">
  <br>
  <em>Per-signal heatmap before and after smoothing, and the combined importance score used to select highlights.</em>
</p>

## Features

- Feature extraction via OCR, template matching and VAD
- Data clean up and processing: remove outlier with median filtering and calculate rate of change
- Highlight algorithm to determine what segments of the footage are interesting
- User specified highlight length
- Highlight video generation via FFmpeg

<p align="center">
  <img src="docs/images/templateMatching.png" width="75%" alt="Template matching locating UI regions">
  <br>
  <em>Template matching locates the in-game UI regions</em>
</p>

## Getting Started

Requirements: [uv](https://docs.astral.sh/uv/) and [FFmpeg](https://ffmpeg.org/) on your `PATH`.

```bash
git clone https://github.com/sam1037/lol-auto-highlight.git
cd lol-auto-highlight
uv sync
```

### Run on your own video

```bash
uv run lol-highlight -i path/to/gameplay.mp4 -r 0.5
```

`-i` is the input footage: a local `.mp4` file or a single-video URL (downloaded as mp4 with yt-dlp to `data/raw_footage/`; playlist URLs are rejected). The video must be H.264 to be cut.

Set the highlight length with one of:

| Flag | Meaning |
| --- | --- |
| `-r 0.5` | Ratio of the highlight to original footage length (default: 0.45) |
| `-d 1:30` | Target duration, in seconds (`90`) or mm:ss (`1:30`) |
| `-t 1.0` | Fixed importance threshold: keep every moment scoring above it |

Other useful flags: `--config NAME` picks a preset (`default`, `kda_focus`, `vad_heavy`, `farming_montage`), `--no-cut` skips the video cut, `--no-viz` skips the plots. Run `uv run lol-highlight -h` for the full list.

Results are saved to `outputs/z{DDMM_HHmm}_v{version}_{video}/` (for a URL, `{video}` is its video id): the highlight video, the selected segments (JSON), the extracted features, and analysis plots. For example:

```text
outputs/z2611_1756_v0.1.1_gameplay/
├── gamep_highlighted.mp4           Highlight video
├── gamep_highlights.json           Selected segments (start/end timestamps)
├── gamep_cv_features.json          Extracted CV time series
├── gamep_vad_data.json             Voice-activity segments
├── gamep_algo_config.json          Algorithm parameters used
├── gamep_heatmap_analysis.png      Heatmap before/after smoothing + importance score
├── gamep_signal_distributions.png  Per-signal score histograms
├── gamep_cv_analysis.png           Raw/clean/rate plots per CV feature
├── gameplay_template_matching.png  UI regions found by template matching
└── gamep_1.log                     Run log
```

File names start with the first 5 letters of the video name.

Each run saves its extracted CV features and VAD data. Pass them back in to skip extraction; without `-i`, the video-cutting step is skipped too. Sample data is bundled in `data/`:

```bash
uv run lol-highlight --cv-features data/cv_features/poppy.json --vad-data data/vad/poppy.json -r 0.5
```

### Tests

The test dependencies (pytest) are installed by `uv sync`. No video is needed.

```bash
uv run pytest                 # all tests
uv run pytest -m "not slow"   # skip tests that use a real screenshot
```

The suite covers CV feature extraction, the pipe data types and a golden-master regression check:

- `tests/test_cv_feature_extractor.py`: OCR text parsing for gold, KDA, minion count and health, using a mock OCR reader.
- `tests/test_template_matching.py`: locating the UI regions with template matching, on synthetic images and (`slow`) on a real gameplay screenshot at several scales.
- `tests/test_models.py`: every bundled data file loads into the typed models and saves back unchanged.
- `tests/test_golden.py`: regression check that cleaning, highlight selection and the full pipeline on the bundled data reproduce saved outputs exactly.
- `tests/test_review_fixes.py`: run naming for URLs, `-d` validation, download handling (with a fake yt-dlp) and the CLI flags the scripts use.

See [docs/testing.md](docs/testing.md) for details.

## Project Structure

The project uses a pipeline architecture. Each filter is a class that takes its settings in `__init__` and has one typed `run()`; the data passed between filters (the pipes) are frozen dataclasses in `models.py`. Filters never call each other: `pipeline.py` runs them in order, times them and writes the outputs.

<p align="center">
  <img src="docs/images/excalidraw_system_design.png" width="100%" alt="System design: CLI, pipeline, models and visualization">
  <br>
  <em>System design: the CLI hands config and runtime args to the pipeline, which writes the outputs.</em>
</p>

<p align="center">
  <img src="docs/images/pipeline-design.png" width="100%" alt="Pipeline design: filters and the data passed between them">
  <br>
  <em>Pipeline design: the filters, the data each one passes on, and the config.</em>
</p>

```text
.
├── src/lol_highlight/
│   ├── cli.py         Entry point for the lol-highlight command: flags, logging
│   ├── pipeline.py    Runs the filters in order and writes the outputs
│   ├── models.py      Typed data passed between filters
│   ├── config.py      Presets: one settings section per filter
│   ├── filters/       One module per filter: ingest, cv_features, clean, vad, score, cut
│   ├── assets/        Template images for UI detection
│   ├── eval/          Comparison against ground truth
│   └── viz/           Analysis plots
├── tests/             Pytest suite
├── scripts/           Download, evaluation and visualization tools
├── notebooks/         Heatmap walkthrough, health-bar detection
├── data/              Ground truth, extracted features and VAD for 5 videos
└── docs/
    └── images/        README figures
```

## Results

**Processing time** (v0.1.1, 5 evaluation videos, MacBook Air M5): a 20–40 min match takes roughly 3–13 min end to end. Voice detection takes under 10 s; CV extraction and video cutting take the rest.

| Video length | Total time | CV extraction | Video cutting |
| --- | --- | --- | --- |
| 22 min | 2.6 min | 65 s | 82 s |
| 24 min | 4.7 min | 143 s | 132 s |
| 31 min | 6.7 min | 197 s | 196 s |
| 36 min | 8.9 min | 340 s | 184 s |
| 41 min | 12.6 min | 400 s | 344 s |

**KDA event detection**: events detected within ±2 s of the hand-labelled ground truth (5 videos) score F1 0.98 for kills, 0.98 for deaths and 0.94 for assists (0.60 / 0.84 / 0.83 at ±1 s).

<p align="center">
  <img src="docs/images/hit_rate_curve.png" width="75%" alt="Recall vs matching tolerance">
  <br>
  <em>Hit rate of detected KDA events vs. matching tolerance (seconds).</em>
</p>

## Acknowledgments

Originally built as a Final Year Project at CUHK (2025–26).

lol-auto-highlight isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in producing or managing Riot Games properties. Riot Games, and all associated properties are trademarks or registered trademarks of Riot Games, Inc.

AI coding assistants were used in this project.

[MIT License](LICENSE)
