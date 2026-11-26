# lol-auto-highlight

Automatic highlight generation for League of Legends gameplay videos.

The pipeline reads the game's on-screen UI (KDA, gold, minion count, health) with OCR and template matching, detects voice activity in the audio, combines these signals into a smoothed "importance" heatmap, and cuts the most important moments into a highlight video.

Built as a Final Year Project at CUHK (2025–26).

![System architecture](docs/images/system_archi.png)

## Quickstart

Requirements: [uv](https://docs.astral.sh/uv/) and [FFmpeg](https://ffmpeg.org/) on your `PATH`.

```bash
git clone https://github.com/sam1037/lol-auto-highlight.git
cd lol-auto-highlight
uv sync
```

### Run on the bundled data (no footage needed)

```bash
# Highlight selection from pre-extracted features: saves segments + plots to outputs/
uv run src/main.py --cv-features data/cv_features/poppy.json --vad-data data/vad/poppy.json -r 0.10

# Evaluate KDA event detection against the hand-labelled ground truth
uv run scripts/compare_ground_truth.py
```

Video ids: `cho`, `gragas`, `poppy`, `sion`, `only_baus` (see [data/videos.json](data/videos.json)).

### Run on your own video

```bash
uv run src/main.py -i path/to/gameplay.mp4 -r 0.10       # H.264 video
uv run scripts/highlight_from_url.py "<youtube-url>" -r 0.10
```

Downloading from YouTube needs a cookies file at `scripts/cookies.txt` (the script explains how to export one).

## Data

- `data/ground_truth/`: hand-labelled kill/death/assist timestamps for 5 videos
- `data/detected_events/`: KDA events detected by the pipeline (input to the evaluation)
- `data/cv_features/`, `data/vad/`: full extracted time series and voice-activity segments

The source videos are not redistributed and may no longer be publicly available, so results are reproduced from this extracted data.

## License

[MIT](LICENSE)

---

lol-auto-highlight isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in producing or managing Riot Games properties. Riot Games, and all associated properties are trademarks or registered trademarks of Riot Games, Inc.
