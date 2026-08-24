# Local assets (not shipped)

Place these files in the **repository root** (next to `server.py`), not inside this folder:

| File | Description |
|------|-------------|
| `waldo.png` | Clean reference image of Waldo |
| `scene-01.png` … `scene-NN.png` | Crowded search scenes |
| `labels.json` | Normalized xyxy boxes (`scene-01`, …) |

Copyrighted *Where's Waldo?* puzzle pages and character artwork are intentionally omitted from this public package. Use images you own or have rights to redistribute.

After adding scenes and labels, run `python server.py` — it will generate `crops/` automatically.
