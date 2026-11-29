# Refactor plan: pipes-and-filters architecture

Branch: `refactor/pipeline-architecture`
Supersedes `refactor-to-real-pipeline-plan-from-outside.md`. Filter boundaries here are verified against the code.

## Goal

Restructure the repo into pipes-and-filters: a runner, typed pipe contracts, and one module per filter.
Why: learning (some dataclass, modularity) and code quality. When in doubt, prefer the cleaner OO design, as long as behaviour doesn't change.
**Pure refactor: algorithm behaviour must not change.** Highlights on the bundled data must match the baseline exactly.

## Decisions

| Topic | Decision |
| --- | --- |
| Baseline | Exact JSON equality (`==` on parsed files), no float tolerance. Includes a separate `clean` baseline. |
| Filter shape | No base class. Each filter is a plain class: settings and setup in `__init__`, one typed `run(...)`. Use a `Protocol` only where implementations are swapped (e.g. `ROIDetector`). |
| Fan-in | `score.run(cv: CVFeatures, vad: VADSegments)` takes two arguments; no wrapper type. |
| Batch vs streaming | Batch between filters (pipe data is small: ~1 sample/s, and `score` needs the whole timeline), stream within a filter (CV frames). Branches run sequentially; VAD is <10 s, so parallelism isn't worth it yet. |
| `models.py` | `@dataclass(frozen=True, slots=True)` with hand-written `to_json()` / `from_json()` that reproduce today's JSON exactly. Filters convert to the old dicts at their boundary; internals stay untouched for now. |
| Orchestration | `pipeline.py` does everything. Filters never interact with each other and only return data. Only `cut` writes a file (the video). |
| Config | One config (today's `AlgoConfig` and presets) for now. `pipeline.py` passes each filter what it needs; filters never import `config.py`. |
| Highlight length | Optional: a `Target` type (`Ratio` / `Duration` / `Threshold`) instead of three mutually exclusive `None` args. |
| Git | `git mv`, rename-only commits (no content edits in the same commit), merge without squashing. |
| URL input | `ingest` downloads a single URL to a local file. Batch mode from `highlight_from_url.py` is dropped. |
| Notebooks | Update imports to the new package and read defaults from `config` (e.g. `get_config("default")`). |
| Logging | Set up in `cli.py` (file + console, as today). Filters use `logging.getLogger(__name__)`; `pipeline.py` times each filter. |

## Actual data flow (verified)

```
ingest ─┬─ cv_features → clean ─┐
        └─ vad ─────────────────┴─ score → cut
```

- `score` has two input pipes (fan-in): cleaned CV **rates** and VAD segments. This is allowed in pipes-and-filters. The rule is that `score` only *receives* those outputs and never calls `clean` or `vad`; `pipeline.py` passes both to `score.run(cv, vad)`.
- There is no event-detection filter. `detect_kda_change` (in `highlightAlgo.py`) and `data/detected_events/` are **eval-only**, so they move to `eval/`.
- Active algorithm: `newHighlightAlgo.py` (imported by `main.py`). `highlightAlgo.py` only supplies `merge_and_prune` (duplicated in `adaptive_thresholding.py`) and `detect_kda_change` (eval). Once those are relocated, delete it.
- Health: `cv_features` stores `health_bar_width_raw`. `health_percentage` is derived in `clean` (pass 2 of `clean_timeseries`).
- Verified: running `process_timeseries` on the raw-only bundled data (with `health_percentage` dropped) reproduces the stored `clean` / `rates` exactly, for all 5 videos.

## Target structure

```
lol-auto-highlight/
├── src/lol_highlight/
│   ├── cli.py                   # input (file or URL), --config, -r/-d/-t, --cv-features, --vad-data; logging setup
│   ├── config.py                # one config + presets (was algo_configs.py)
│   ├── models.py                # one dataclass per pipe + to_json()/from_json()
│   ├── pipeline.py              # hardcoded filter order, wiring, timing, writing all outputs
│   ├── filters/
│   │   ├── ingest.py            # local file or single URL → VideoInfo (was download_vid.py)
│   │   ├── cv_features/         # filter.py, template_matching.py, healthbar.py
│   │   ├── clean.py             # was timeseries_processing.py
│   │   ├── vad.py
│   │   ├── score/               # filter.py (heatmap), adaptive_threshold.py
│   │   └── cut.py               # smartcut + the H.264 check (moved out of main.py)
│   ├── assets/templates/        # moved from root templates/
│   ├── eval/                    # compare_ground_truth.py, artifacts.py, kda_events.py
│   └── viz/plots.py
├── data/                        # unchanged layout for now (ground_truth/, cv_features/, vad/, videos.json)
├── tests/                       # filters/ (one file per filter) + fixtures/
├── scripts/                     # dev one-offs only
├── notebooks/  docs/
└── outputs/                     # gitignored
```

## Pipe types (`models.py`)

| Pipe | Type | Contents |
| --- | --- | --- |
| ingest → cv_features, vad, cut | `VideoInfo` | path, name, fps, duration |
| cv_features → clean | `RawCVFeatures` | metadata + per-feature `raw` |
| clean → score | `CVFeatures` | metadata + per-feature `raw`, `clean`, `rates` (same as today's JSON) |
| vad → score | `VADSegments` | list of `{start, end}` |
| score → cut | `Highlights` | segments + theta + config used (+ intermediates for plots) |

Keep the on-disk JSON shape the same as today, so the bundled `data/` files load unchanged.

## Design rules

- Use **filter** as the term throughout (`filters/`, e.g. `CleanFilter`). Never name a variable `filter` (it hides the built-in).
- Filters never import other filters. They import only `models` and helpers in their own subpackage.
- Filters never import `config.py`. `pipeline.py` passes each filter its settings via `__init__`.
- Filters return data only. `pipeline.py` writes pipe JSON, plots, highlights and logs (e.g. the template-matching image currently saved inside `extract_features` moves to the pipeline). `cut` is the only filter that writes a file.
- Only `pipeline.py` knows the filter order and wiring: a hardcoded sequence, not a DAG resolver.
- Batch between filters, stream within a filter.
- Pipe types are frozen dataclasses. `frozen` is shallow (it blocks reassigning fields, not editing a dict or list inside one), so segments become their own frozen `Segment` dataclass, and filters must not mutate the dicts inside `CVFeatures` (enforced by tests, or `MappingProxyType` / tuples where cheap).
- Templates are resolved via `Path(__file__)`, not the working directory.
- `eval/` and `viz/` sit outside the pipeline. Heatmap plots get their data from the `score` result; `pipeline.py` calls viz after `score`.
- One copy of each default: `config.py` is the only source of weights and kernels (fixes the `vad` 0.5 vs 0.8 mismatch; keep **0.8**, which is what `main.py` runs today).

## Loading saved outputs (no cache system yet)

- Keep today's behaviour: `--cv-features PATH` and `--vad-data PATH` load a pipe's data from a file and skip the filters that produce it. Without `-i`, `cut` is skipped.
- Implemented with `CVFeatures.from_json()` / `VADSegments.from_json()`. There's no cache directory and no automatic reuse.
- This is required, not optional: the videos aren't distributed, so the bundled data is the only way to run (and verify) the pipeline.
- Each run still writes its pipe outputs into its `outputs/` run directory, as now.
- Dropped flags: `-sv` (folded into "no `-i`" or `--no-cut`), dead `--save-*` flags, the VLM event-timeline step.

## Execution order

### 0. Fix the tests (~15 min, before the baseline)

The 41 tests cover OCR parsing (`process_roi_ocr` with a mock reader) and template matching (synthetic images, plus a real screenshot at several scales). They are the only check on the `cv_features` code, which the baseline can't reach without videos.

Currently 21 fail, 20 pass, 3 xfail, for two reasons:

- **19 fail because of the missing fixture** `data/test_image.png` (it was not carried over from the old repo). Copy the right screenshot (the old repo has `data/test_image1.png`, so check that it shows the gold/minion UI) to `tests/fixtures/test_image.png` and point `conftest.py` at it.
- **2 are stale tests** (`TestHealthParsing::test_slash_format`, `test_two_number_format`): they assert that OCR writes `health_percentage`, which has since moved to pixel counting + `clean`. Drop those asserts.

Target: all green (excluding the existing xfails) before anything moves.

### 1. Baseline

- Confirm the current pipeline runs: `uv run src/main.py --cv-features data/cv_features/<v>.json --vad-data data/vad/<v>.json -r 0.45` for all 5 videos, plus `-r 0.1` and `-t 1.0`.
- Save every `*_highlights.json` outside the repo. This is the score regression oracle.
- **Clean baseline:** that run skips `process_timeseries` (the bundled files are already cleaned). Strip each bundled file to `metadata` + `raw` (drop `health_percentage`), run `process_timeseries`, and save the output. This is the clean regression oracle.
- Comparison is exact equality on parsed JSON.

### 2. Move (fix imports and paths only, no logic edits)

- Create the package layout and `git mv` files into it. Rename-only commits; no content edits in the same commit.
- Only change what's needed to run: import paths, the templates path, the `lol-highlight = "lol_highlight.cli:main"` entry point, and removing `pythonpath = ["src"]` / `sys.path.insert` hacks.
- **Re-run both baselines and the tests right after the move.** Any difference here comes from the move, not from later edits.
- Commit per logical move, e.g. `refactor: move vad into filters/`.

### 3. Add new files and edit

- Add `models.py` (frozen pipe dataclasses + `to_json`/`from_json`), `pipeline.py` and `cli.py`.
- Wrap each step as a filter class with a typed `run(...)`. Filters convert to and from the old dicts at their boundary.
- Move file writing out of filters into `pipeline.py`.
- Relocate `detect_kda_change` to `eval/kda_events.py`, keep one `merge_and_prune`, delete `highlightAlgo.py`.
- Return a result dataclass from `score` instead of the list/5-tuple switch. Segments become frozen `Segment` dataclasses, so `merge_and_prune` and VAD extension return new segments instead of mutating.
- Optional: `Target` type for `-r` / `-d` / `-t`.
- Update notebook imports to the new package and `config`.

### 4. Verify

- Both baselines on all 5 videos (× 3 settings for score): exact match.
- Tests green.
- Add `tests/filters/test_score.py` and `test_clean.py` using the bundled data (regression on the baseline outputs).
- Update the README (structure, usage, filter diagram) and `system_archi.png`.

## Later (optional)

- Rewrite filter internals to use the `models.py` dataclasses directly instead of dicts (checked against the same baselines).
- Per-filter configs (`CVConfig`, `VADConfig`, `CleanConfig`, `ScoreConfig`) if the single config gets unwieldy.
- Caching: `--from` / `--to`, writes to `outputs/cache/{filter}/{video}.json`, reads fall back to committed data. Commit only `cv_features` and `vad`.
- Move `data/cv_features`, `data/vad` into `data/cache/` once caching exists.
- Batch URL mode, if needed again.

## Out of scope

- Hash-based cache invalidation or `.meta.json`
- Parquet or `.npz` (stay with JSON)
- Generic DAG resolver, `importlib.resources`
- Any algorithm, weight or threshold change
- A desktop front end (see TODO)
