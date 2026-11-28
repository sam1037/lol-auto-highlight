
sth similar to this
```bash
lol-auto-highlight/
├── src/lol_highlight/
│   ├── pipeline.py          # runs stages in order, skips ones with cached output
│   ├── models.py            # dataclasses: CVFeatures, VADSegments, Event, Highlight
│   ├── config.py            # was algo_configs.py
│   ├── stages/              # the filters, one per step
│   │   ├── download.py      # producer: URL → video file
│   │   ├── cv_features.py   # video → CVFeatures
│   │   ├── vad.py           # audio → VADSegments
│   │   ├── detect_events.py # features → events
│   │   ├── score.py         # heatmap + importance score → Highlight list
│   │   └── cut.py           # consumer: highlights → clipped video
│   ├── cv/                  # helpers used by cv_features
│   │   ├── template_matching.py
│   │   └── healthbar.py
│   ├── signal/              # helpers used by score
│   │   ├── timeseries.py
│   │   └── adaptive_threshold.py
│   ├── eval/                # not in the pipeline, separate concern
│   │   ├── compare_ground_truth.py
│   │   └── artifacts.py
│   ├── viz/visualization.py
│   └── cli.py               # was main.py / run_pipeline.py / highlight_from_url.py
├── scripts/                 # only one-off dev tools (capture_test_images, etc.)
├── tests/                   # mirror stages/: test_cv_features.py, test_score.py...
├── templates/  data/  notebooks/  docs/
└── pyproject.toml
```

? batch, stream ?