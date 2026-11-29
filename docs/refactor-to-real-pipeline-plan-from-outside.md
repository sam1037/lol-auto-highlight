# Refactor plan: pipeline (pipes-and-filters) architecture

Branch: `refactor/pipeline-architecture`

## Goal
Restructure the repo into a pipeline architecture: a runner, typed pipe contracts, and one module per stage.
**Pure refactor: algorithm behaviour must not change.** Do not rewrite detection or scoring logic.

## Before starting
1. Read the current code and confirm the actual data flow and stage boundaries. The mapping below is a best guess from file names. In particular, check what `detected_events` is, and whether scoring reads CV features and VAD directly. If it does, merge `detect_events` into `score`.
2. Capture a baseline: run the current pipeline on `poppy` (no video cutting) and save the outputs (`highlights.json` etc.) somewhere outside the repo. This is the regression check.
3. Ask me which of `highlightAlgo.py` / `newHighlightAlgo.py` is the active one before deleting either.

## Target structure
```
lol-auto-highlight/
├── src/lol_highlight/
│   ├── cli.py                   # args: input (file or URL), --from <stage>, --to <stage>
│   ├── config.py                # per-stage config dataclasses: IngestConfig, CVConfig, VADConfig, ScoreConfig, CutConfig...
│   ├── models.py                # pipe data types (one per pipe) + read()/write() to JSON
│   ├── pipeline.py              # hardcoded stage order; runs --from..--to; loads earlier outputs from data/cache
│   ├── stages/
│   │   ├── base.py              # Stage interface: name, inputs, run(); output path = data/cache/{name}/{video}.json
│   │   ├── ingest.py            # local file or URL → local video path + VideoInfo
│   │   ├── cv_features/         # __init__.py, stage.py, template_matching.py, healthbar.py
│   │   ├── vad.py
│   │   ├── detect_events.py
│   │   ├── score/               # __init__.py, stage.py, timeseries.py, adaptive_threshold.py
│   │   └── cut.py
│   ├── assets/templates/        # UI template images (moved from root templates/)
│   ├── eval/                    # compare_ground_truth.py, artifacts.py
│   └── viz/                     # plots.py
├── data/
│   ├── ground_truth/            # committed: hand-labelled, NOT cache
│   ├── videos.json              # committed
│   └── cache/{stage.name}/      # committed stage outputs (lets others rerun scoring/eval without videos)
├── tests/
│   ├── stages/                  # one test file per stage
│   └── fixtures/
├── scripts/                     # dev one-offs only (e.g. capture_test_images.py)
├── notebooks/                   # exploration only; import from src
├── docs/images/
├── outputs/                     # gitignored
├── pyproject.toml
└── README.md
```

## Design rules
- **Stages never import other stages.** They import only `models`, and helpers inside their own subpackage.
- **Stages never import `config.py`.** `pipeline.py` builds each stage's config and passes it in (`__init__`), so tests can inject configs.
- **Only `pipeline.py` knows the stage order.** Use a hardcoded list, not a generic DAG resolver.
- **Use a separate data type per pipe** (e.g. `CVFeatures`, `VADSegments`, `Events`, `Highlights`) rather than one shared type.
- **Stateful setup is fine in a stage class.** E.g. `cv_features` loads templates once in `__init__`. Simple stages can stay thin.
- **Batch between stages, stream within a stage.** CV reads frames via a generator, and scoring receives the full timeline.
- **The cache path comes from `stage.name`** (defined in `base.py`). No hardcoded paths in stages.
- **The templates path is resolved via `Path(__file__)`.** No paths relative to the current working directory.
- **`eval/` and `viz/` are outside the pipeline.** They read cached outputs, and the pipeline never calls them.
- **Use snake_case file names.**

## CLI / caching (manual, no hashing)
```bash
lol-highlight poppy.mp4                            # full run
lol-highlight poppy.mp4 --from detect_events       # reuse cached cv_features + vad (replaces old "given CV/VAD files" args)
lol-highlight poppy.mp4 --to score                 # skip cutting (replaces old skip-video flag)
lol-highlight poppy.mp4 --from score --to score    # tune scoring only
```
- Stages before `--from` are loaded from `data/cache/{name}/{video}.json`.
- If a needed cached file is missing, fail with a clear message (e.g. "run with --from cv_features first").
- No config hashing or `.meta.json`. Rerunning after a config or code change is my responsibility, done via `--from`.

## File mapping (verify against actual code)
| Current | New |
|---|---|
| `src/main.py`, `scripts/run_pipeline.py`, `scripts/highlight_from_url.py` | `cli.py` + `pipeline.py` |
| `scripts/download_vid.py` | `stages/ingest.py` |
| `src/cv_feature_extractor.py`, `scripts/cv_extractor.py` | `stages/cv_features/stage.py` |
| `src/template_matching.py` | `stages/cv_features/template_matching.py` |
| healthbar logic (`notebooks/healthbar_detection.ipynb`?) | `stages/cv_features/healthbar.py` |
| `src/vad.py` | `stages/vad.py` |
| active highlight algo (`newHighlightAlgo.py` or `highlightAlgo.py`) | `stages/score/stage.py`; delete the other (ask first) |
| `src/timeseries_processing.py` | `stages/score/timeseries.py` |
| `src/adaptive_thresholding.py` | `stages/score/adaptive_threshold.py` |
| `src/cutter.py` | `stages/cut.py` |
| `src/algo_configs.py` | `config.py` |
| `scripts/compare_ground_truth.py`, `scripts/generate_eval_artifacts.py` | `eval/` |
| `src/visualization.py`, `scripts/visualize_*.py` | `viz/plots.py` |
| `scripts/test_new_highlight_algo.py` | `tests/stages/test_score.py`, or delete it |
| `data/cv_features/`, `data/vad/`, `data/detected_events/` | `data/cache/cv_features/`, `data/cache/vad/`, `data/cache/detect_events/` |
| `templates/` | `src/lol_highlight/assets/templates/` |

## Housekeeping
- Add a `.gitignore` covering `__pycache__/`, `*.pyc`, `outputs/` and video files. Remove committed `__pycache__` dirs from git.
- Update `pyproject.toml` with a console script entry point, `lol-highlight = "lol_highlight.cli:main"`.
- Update the README with the new structure, usage, and stage diagram.

## Execution order (~3 sessions × 2h)
1. **Move:** create the layout, move and rename files, fix imports, switch to snake_case, add `.gitignore`. The code should still run, even if wiring is ugly.
2. **Stages:** add `base.py`, `models.py` and per-stage configs. Wrap each step as a Stage, and write `pipeline.py` and `cli.py` with `--from`/`--to`.
3. **Verify:** run on `poppy` and diff against the baseline outputs, which must match. Fix the tests, then update the README and docs.

Commit after each logical step, with messages like `refactor: move vad into stages/`.

## Out of scope (deferred)
- Hash-based cache invalidation / `.meta.json`
- Parquet / `.npz` serialization (stay with JSON until timing logs show I/O matters)
- Generic DAG resolver, pip packaging, `importlib.resources`
- Any algorithm or threshold changes