# VLM Where's Waldo (progressive crop search)

A small local web app that asks a vision-language model (via [Overshoot](https://docs.overshoot.ai)) to find Waldo in crowded scenes, then **progressively crops** on misses and re-asks.

Pins are always shown on the **full original image**. Crop-local model coordinates are remapped server-side.

## What this demonstrates

On each scene the model gets up to four attempts:

| Round | Image sent to the model | Fraction of original area |
|------:|-------------------------|---------------------------:|
| 1 | Full scene | 1 |
| 2 | Vertical quarter-column containing the ground-truth Waldo | 1/4 |
| 3 | Vertical 1/16-width strip inside that column | 1/16 |
| 4 | Same strip, cropped to a horizontal quarter-band | 1/64 |

Crops are chosen from the **ground-truth box** (not from the model's previous pin). The UI never shows the crop — only successive pins on the full scene.

Each run writes every guess to `results/run-<unix_ms>.json` with:

- scene + round
- full-image `(x, y)` (and crop-local coords when applicable)
- `correct` (hit vs miss, including a small GT-scaled grace radius)
- millisecond timestamps (`t_ms`, `t_iso`) plus scene-elapsed time

## Requirements

- Python 3.10+
- An Overshoot API key
- Your own scene images + Waldo reference (see [Assets](#assets))

Suggested model (confirmed at runtime via `GET /models`): `Qwen/Qwen3.6-27B-FP8`. Model ids can change — the server always checks readiness.

## Setup

```bash
cd path/to/this-repo
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# edit .env and set OVERSHOOT_API_KEY=...
```

### Assets

Copyrighted Where's Waldo puzzle pages and character art are **not** redistributed here. Provide your own:

1. `waldo.png` — clean reference portrait of Waldo (RGBA OK).
2. `scene-01.png`, `scene-02.png`, … — crowded scenes (any count; consecutive numbering recommended).
3. `labels.json` — normalized xyxy ground-truth boxes, one per scene.

```bash
cp labels.example.json labels.json
# then either edit boxes by hand or open the annotator (below)
```

Optional: start from the example label **format** in `labels.example.json`. Those sample coordinates only match scenes you used during development if you copy the same images yourself.

See `assets/README.md` for a checklist.

### Annotator

```bash
python server.py
# open http://127.0.0.1:8765/annotate.html
```

Click-drag one box per scene and save. This writes `labels.json`.

## Run

```bash
python server.py
```

Open http://127.0.0.1:8765/ and hit **Start**.

- Per-scene timer resets when each scene loads.
- After each scene finishes (hit or 4 misses), the UI holds 5 seconds, then advances.
- Guess log: `results/run-*.json`.

Environment variables:

| Name | Required | Default | Meaning |
|------|----------|---------|---------|
| `OVERSHOOT_API_KEY` | yes | — | Overshoot bearer token |
| `OVERSHOOT_API_BASE` | no | `https://api.overshoot.ai/v1beta` | API base |
| `OVERSHOOT_MODEL` | no | `Qwen/Qwen3.6-27B-FP8` | Preferred model id (must be ready) |
| `PORT` | no | `8765` | Local HTTP port |

## Example result entry

```json
{
  "scene": 1,
  "round": 2,
  "x": 0.5312,
  "y": 0.4981,
  "local_x": 0.1248,
  "local_y": 0.4981,
  "correct": true,
  "pin_ok": true,
  "t_ms": 1787600143123,
  "t_iso": "2026-08-24T19:35:43.123Z",
  "scene_elapsed_ms": 18402.5,
  "client_t_ms": 1787600143120,
  "model": "Qwen/Qwen3.6-27B-FP8",
  "note": "…"
}
```

## Project layout

```text
.
├── server.py              # Overshoot proxy + crop logic + results log
├── index.html             # main UI
├── annotate.html          # GT bbox labeling
├── labels.example.json    # label file format
├── requirements.txt
├── .env.example
├── assets/README.md       # what to place locally
├── waldo.png              # you provide
├── scene-XX.png           # you provide
├── labels.json            # you provide / annotate
├── crops/                 # generated on startup
└── results/               # written during runs
```

## Limitations

- Crowded puzzle scenes remain hard for VLMs; progressive crops help but do not guarantee success.
- Grace for “correct” is `max(1.25 × longer GT side, 0.01)` in normalized image space.
- Large scenes are downscaled (max edge 2048) before being sent to the API.
- Network access to Overshoot is required; typical timeout is 180s per call.

## License

No project LICENSE is included yet — add one before publishing if you intend a specific license. Third-party assets you add (puzzle scans, character art) remain under their original rights; do not commit copyrighted Waldo media unless you have permission.
