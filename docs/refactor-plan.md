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
| Config | One config (today's `AlgoConfig` and presets) for now, grouped into extraction settings (CV sample interval, CV workers, VAD pad / min silence) and score settings. CLI flags override config values. `pipeline.py` passes each filter what it needs; filters never import `config.py`. |
| Highlight length | Two plain config fields, no union type: `target_ratio: float = 0.45` and `threshold: float \| None = None`. `-r` sets the ratio, `-d` is converted to a ratio by `pipeline.py` (seconds / video duration), `-t` sets the threshold, which wins when set (no binary search). `-t` can't become a ratio: the duration it yields is only known after scoring. |
| Score output | `score.run` returns `ScoreResult(highlights, debug)`. Only `Highlights` (segments) goes to `cut` and `*_highlights.json`; `ScoreDebug` (theta + intermediates) goes to viz. `debug` is always returned (it's computed anyway), replacing the list / 5-tuple switch on `return_intermediates`. |
| Git | `git mv`, rename-only commits (no content edits in the same commit), merge without squashing. |
| URL input | `ingest` downloads a single URL to a local file. Batch mode from `highlight_from_url.py` is dropped. |
| Notebooks | Update imports to the new package and read defaults from `config` (e.g. `get_config("default")`). |
| Logging | Set up in `cli.py` (file + console, as today). Filters use `logging.getLogger(__name__)`; `pipeline.py` times each filter. |

## Actual data flow (verified)

Design sketch with the pipe entities and config: [images/pipeline-design.png](images/pipeline-design.png). It is missing the `ingest → cut` `VideoInfo` arrow; the text below is authoritative.

```
ingest ─┬─ cv_features → clean ─┐
        ├─ vad ─────────────────┴─ score ─┬─ Highlights → cut
        │                                 └─ ScoreDebug → viz (via pipeline.py)
        └─ VideoInfo ───────────────────────────────────→ cut
```

- `score` gets no `VideoInfo`: it reads `video_duration` from `CVFeatures.metadata`. This must work, because with `--cv-features` ingest never runs.

- `score` has two input pipes (fan-in): cleaned CV **rates** and VAD segments. This is allowed in pipes-and-filters. The rule is that `score` only *receives* those outputs and never calls `clean` or `vad`; `pipeline.py` passes both to `score.run(cv, vad)`.
- There is no event-detection filter. `detect_kda_change` (in `highlightAlgo.py`) and `data/detected_events/` are **eval-only**, so they move to `eval/`.
- Active algorithm: `newHighlightAlgo.py` (imported by `main.py`). `highlightAlgo.py` only supplies `merge_and_prune` (duplicated in `adaptive_thresholding.py`) and `detect_kda_change` (eval). Once those are relocated, delete it.
- Health: `cv_features` stores `health_bar_width_raw`. `health_percentage` is derived in `clean` (pass 2 of `clean_timeseries`). OCR also extracts `health_current` / `health_max`; `clean` cleans them, but `score` never reads them (it uses only `health_percentage.rates`). Removing them changes `cv_features` output, so it's out of scope here.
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
| ingest → cv_features, vad, cut | `VideoInfo` | path, name (derived from path), fps, duration |
| cv_features → clean | `RawCVFeatures` | metadata + per-feature `raw` |
| clean → score | `CVFeatures` | metadata + per-feature `raw`, `clean`, `rates` (same as today's JSON) |
| vad → score | `VADSegments` | tuple of `Segment` |
| score → cut | `Highlights` | tuple of `HighlightSegment` only (same as today's `*_highlights.json`) |
| score → viz (via pipeline) | `ScoreDebug` | `theta: float`, `weighted_df` / `smoothed_df: pd.DataFrame` (rows = signals, columns = time bins), `importance_score: pd.Series` |

Supporting types:

- `ScoreResult(highlights: Highlights, debug: ScoreDebug)`: what `score.run` returns; `pipeline.py` splits it.
- `Segment(start, end)` in seconds; JSON keys `start` / `end`.
- `HighlightSegment`: `start_seconds`, `end_seconds`, `duration` (derived, but still written to JSON), `source: list[str]` (optional: the key is absent on some segments), `dominant_signal: str | None`.
- CV metadata: `fps`, `video_path`, `video_duration`, `sample_interval_sec`. The interval comes from config (today hardcoded in `cli.py`) but is also recorded here, so a saved file describes how it was produced.
- CV series (`raw` / `clean` / `rates`) are dicts keyed by **frame number** (a string in JSON, e.g. `"60"` = 1 s at 60 fps), not seconds. They are sparse: frames where OCR failed are missing, so features don't share a time axis, and `rates` keys are midpoints between samples.

Keep the on-disk JSON shape the same as today, so the bundled `data/` files load unchanged. The viz plot also needs `Highlights` (it draws the selected segments over the heatmap).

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

### 0. Fix the tests (~15 min, before the baseline) — done

The 41 tests cover OCR parsing (`process_roi_ocr` with a mock reader) and template matching (synthetic images, plus a real screenshot at several scales). They are the only check on the `cv_features` code, which the baseline can't reach without videos.

Currently 21 fail, 20 pass, 3 xfail, for two reasons:

- **19 fail because of the missing fixture** `data/test_image.png` (it was not carried over from the old repo). Copy the right screenshot (the old repo has `data/test_image1.png`, so check that it shows the gold/minion UI) to `tests/fixtures/test_image.png` and point `conftest.py` at it.
- **2 are stale tests** (`TestHealthParsing::test_slash_format`, `test_two_number_format`): they assert that OCR writes `health_percentage`, which has since moved to pixel counting + `clean`. Drop those asserts.

Target: all green (excluding the existing xfails) before anything moves.

### 1. Baseline — done

Both baselines live in `tests/test_golden.py` (clean on all 5 videos; score on 5 videos × `r045` / `r010` / `t1`, expected files in `tests/fixtures/golden/`).

- Confirm the current pipeline runs: `uv run src/main.py --cv-features data/cv_features/<v>.json --vad-data data/vad/<v>.json -r 0.45` for all 5 videos, plus `-r 0.1` and `-t 1.0`.
- Save every `*_highlights.json` outside the repo. This is the score regression oracle.
- **Clean baseline:** that run skips `process_timeseries` (the bundled files are already cleaned). Strip each bundled file to `metadata` + `raw` (drop `health_percentage`), run `process_timeseries`, and save the output. This is the clean regression oracle.
- Comparison is exact equality on parsed JSON.

### 2. Move (fix imports and paths only, no logic edits) — done

Verified after the move: 61 passed, 3 xpassed; `uv run lol-highlight` output matches the golden files.

- Create the package layout and `git mv` files into it. Rename-only commits; no content edits in the same commit.
- Only change what's needed to run: import paths, the templates path, the `lol-highlight = "lol_highlight.cli:main"` entry point, and removing `pythonpath = ["src"]` / `sys.path.insert` hacks.
- **Re-run both baselines and the tests right after the move.** Any difference here comes from the move, not from later edits.
- Commit per logical move, e.g. `refactor: move vad into filters/`.

### 3. Add new files and edit

- Add `models.py` (frozen pipe dataclasses + `to_json`/`from_json`), `pipeline.py` and `cli.py`.
- Wrap each step as a filter class with a typed `run(...)`. Filters convert to and from the old dicts at their boundary.
- Move file writing out of filters into `pipeline.py`.
- Relocate `detect_kda_change` to `eval/kda_events.py`, keep one `merge_and_prune`, delete `highlightAlgo.py`.
- Return `ScoreResult(highlights, debug)` from `score` instead of the list/5-tuple switch; always include `debug` and drop `return_intermediates`. Segments become frozen `Segment` / `HighlightSegment` dataclasses, so `merge_and_prune` and VAD extension return new segments instead of mutating.
- Move settings into config: `sample_interval_sec` (hardcoded in `cli.py`), CV workers, VAD pad / min silence (CLI flags today), and `target_ratio` / `threshold` (the 0.45 default is in `cli.py` today). Keep the same target defaults in every preset, so presets still don't change the thresholding mode.
- Update notebook imports to the new package and `config`.

### 4. Verify

- Both baselines on all 5 videos (× 3 settings for score): exact match.
- Tests green.
- Regression tests on the bundled data: mostly covered by `tests/test_golden.py`. Switch its calls to the new filter classes / `pipeline.py`; optionally split it into `tests/filters/test_score.py` and `test_clean.py`.
- Update the README (structure, usage, filter diagram) and `system_archi.png`.

## Later (optional)

- Rewrite filter internals to use the `models.py` dataclasses directly instead of dicts (checked against the same baselines).
- CV series as `pd.Series` (int frame index), one per feature per stage (`FeatureSeries(raw, clean, rates)`), not one wide DataFrame (features don't share a time axis). Turn on pandas Copy-on-Write, since `frozen` doesn't stop editing a Series. `to_json` still writes today's `{"60": value}` dicts by hand (not `Series.to_json()`). VAD segments and highlights stay tuples of dataclasses.
- Drop OCR `health_current` / `health_max` (unused by `score`; saves OCR time). This changes `cv_features` output.
- A database only if cross-run queries are ever needed (e.g. eval across many runs): SQLite (JSON columns) or DuckDB over the existing JSON files, not a NoSQL server.
- To decide: rename the distribution `lol-auto-highlight` → `lol-highlight` to match the command; add `__main__.py` so `python -m lol_highlight` works.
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
