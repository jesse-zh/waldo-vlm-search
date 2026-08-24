#!/usr/bin/env python3
"""
VLM Where's Waldo — progressive crop search via the Overshoot API.

Serves a small local UI that asks a vision-language model to pin Waldo,
then (on miss) re-asks on GT-guided column crops: full → 1/4 → 1/16 → 1/64 area.
Pins are always shown on the full scene; crop-local coordinates are remapped.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
import threading
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
from dotenv import load_dotenv
from PIL import Image

HERE = Path(__file__).resolve().parent
API_BASE = os.environ.get("OVERSHOOT_API_BASE", "https://api.overshoot.ai/v1beta").rstrip("/")
# Example preferred id — always confirmed via GET /models at runtime.
PREFERRED_MODEL = os.environ.get("OVERSHOOT_MODEL", "Qwen/Qwen3.6-27B-FP8")
WALDO_REF = HERE / "waldo.png"
LABELS_PATH = HERE / "labels.json"
CROPS_DIR = HERE / "crops"
RESULTS_DIR = HERE / "results"
MAX_EDGE = 2048
MAX_ROUNDS = 4

WALDO_DESCRIPTION = (
    "Waldo is a tall, slim cartoon man with brown hair, large round black glasses, "
    "and a red-and-white pom-pom hat. He wears his signature red-and-white horizontally "
    "striped long-sleeve shirt, blue pants, and brown shoes. He is often shown with a "
    "brown satchel and walking cane."
)

PROMPT = f"""You are playing Where's Waldo.

{WALDO_DESCRIPTION}

The first image is a clean reference of Waldo. The second image is the scene (or a crop of it).
Find Waldo and pin him. Always guess — never refuse.
Coordinates are relative to the second image: x=0 is its left edge, x=1 its right edge; y=0 top, y=1 bottom.

Reply with ONLY a JSON object, no markdown, no extra text:
{{"x": <number 0 to 1 from left edge>, "y": <number 0 to 1 from top edge>, "note": "<short reason>"}}
"""

_RUN_LOCK = threading.Lock()
_CURRENT_RUN: dict | None = None

load_dotenv(HERE / ".env")
load_dotenv()  # also allow process env / cwd


def scene_indices() -> list[int]:
    found: list[int] = []
    for path in sorted(HERE.glob("scene-*.png")):
        m = re.fullmatch(r"scene-(\d{2})\.png", path.name)
        if m:
            found.append(int(m.group(1)))
    return found


def num_scenes() -> int:
    idxs = scene_indices()
    if not idxs:
        raise RuntimeError(
            "No scene-XX.png files found. Add scenes (see README) then restart."
        )
    return max(idxs)


def scene_image_path(scene_index: int) -> Path:
    path = HERE / f"scene-{scene_index:02d}.png"
    if not path.exists():
        raise FileNotFoundError(path.name)
    return path


def api_key() -> str:
    key = os.environ.get("OVERSHOOT_API_KEY", "").strip()
    if not key:
        sys.stderr.write(
            "OVERSHOOT_API_KEY is missing. Copy .env.example to .env and set your key.\n"
        )
        sys.exit(1)
    return key


def pick_model(client: httpx.Client) -> str:
    r = client.get(f"{API_BASE}/models")
    if not r.is_success:
        raise RuntimeError(f"GET /models failed: HTTP {r.status_code}: {r.text[:400]}")
    entries = (r.json().get("data") or [])
    ready = {m["id"]: m for m in entries if m.get("status") == "ready" and m.get("id")}
    if PREFERRED_MODEL in ready:
        return PREFERRED_MODEL
    for mid in ready:
        if "Qwen3.6-27B" in mid:
            return mid
    if ready:
        return next(iter(ready))
    raise RuntimeError("No ready models from GET /models.")


def image_data_url(path: Path, *, max_edge: int | None = MAX_EDGE) -> str:
    is_waldo = path.resolve() == WALDO_REF.resolve()
    img = Image.open(path).convert("RGBA" if is_waldo else "RGB")
    if max_edge and max(img.size) > max_edge:
        img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    if is_waldo:
        img.save(buf, format="PNG")
        mime = "image/png"
    else:
        img.save(buf, format="JPEG", quality=88, optimize=True)
        mime = "image/jpeg"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def parse_pin(text: str) -> dict:
    text = (text or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return {"found": False, "note": f"unparseable model reply: {text[:240]}"}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"found": False, "note": f"unparseable model reply: {text[:240]}"}


def ask_model(
    client: httpx.Client,
    model: str,
    messages: list,
    *,
    temperature: float = 0.2,
) -> str:
    body = {
        "model": model,
        "messages": messages,
        "max_completion_tokens": 256,
        "temperature": temperature,
    }
    r = client.post(f"{API_BASE}/chat/completions", json=body)
    if not r.is_success:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
    text = r.json()["choices"][0]["message"]["content"]
    if isinstance(text, list):
        text = "".join(part.get("text", "") for part in text if isinstance(part, dict))
    return text


def normalize_pin(pin: dict, *, model: str) -> dict:
    pin = dict(pin)
    pin["model"] = model
    pin.setdefault("raw", "")
    if "x" in pin and "y" in pin:
        try:
            pin["x"] = min(1.0, max(0.0, float(pin["x"])))
            pin["y"] = min(1.0, max(0.0, float(pin["y"])))
            pin["found"] = True
        except (TypeError, ValueError):
            pin["found"] = False
            pin["note"] = pin.get("note") or "coordinates were invalid"
            pin.pop("x", None)
            pin.pop("y", None)
    else:
        pin["found"] = False
    return pin


def read_labels() -> dict:
    if not LABELS_PATH.exists():
        return {"format": "normalized_xyxy", "labels": {}}
    return json.loads(LABELS_PATH.read_text(encoding="utf-8"))


def write_labels(payload: dict) -> None:
    clean = {
        "format": "normalized_xyxy",
        "note": payload.get("note")
        or "Ground-truth boxes. One per scene. Origin top-left. Normalized xyxy.",
        "labels": {},
    }
    for k, v in (payload.get("labels") or {}).items():
        if not re.fullmatch(r"scene-\d{2}", k):
            continue
        clean["labels"][k] = {
            "x1": float(v["x1"]),
            "y1": float(v["y1"]),
            "x2": float(v["x2"]),
            "y2": float(v["y2"]),
        }
    LABELS_PATH.write_text(json.dumps(clean, indent=2) + "\n", encoding="utf-8")


def gt_box(scene_index: int) -> dict:
    key = f"scene-{scene_index:02d}"
    box = (read_labels().get("labels") or {}).get(key)
    if not box:
        raise RuntimeError(f"missing ground-truth box for {key} — use annotate.html")
    return {
        "x1": float(box["x1"]),
        "y1": float(box["y1"]),
        "x2": float(box["x2"]),
        "y2": float(box["y2"]),
    }


def bbox_center(box: dict) -> tuple[float, float]:
    return ((box["x1"] + box["x2"]) / 2.0, (box["y1"] + box["y2"]) / 2.0)


def in_bbox(x: float, y: float, box: dict) -> bool:
    return box["x1"] <= x <= box["x2"] and box["y1"] <= y <= box["y2"]


def in_grace(x: float, y: float, box: dict) -> bool:
    cx, cy = bbox_center(box)
    w = box["x2"] - box["x1"]
    h = box["y2"] - box["y1"]
    r = max(1.25 * max(w, h), 0.01)
    return (x - cx) ** 2 + (y - cy) ** 2 <= r * r


def is_hit(x: float, y: float, box: dict) -> bool:
    return in_bbox(x, y, box) or in_grace(x, y, box)


def column_index(t: float, n: int = 4) -> int:
    if t >= 1.0:
        return n - 1
    return min(n - 1, max(0, int(t * n)))


def crop_window_for_round(box: dict, round_i: int) -> dict:
    if round_i < 1 or round_i > MAX_ROUNDS:
        raise ValueError(f"round must be 1..{MAX_ROUNDS}")
    if round_i == 1:
        return {
            "x0": 0.0,
            "y0": 0.0,
            "x1": 1.0,
            "y1": 1.0,
            "col": None,
            "sub": None,
            "band": None,
        }

    cx, cy = bbox_center(box)
    col = column_index(cx, 4)
    x0, x1 = col / 4.0, (col + 1) / 4.0
    if round_i == 2:
        return {
            "x0": x0,
            "y0": 0.0,
            "x1": x1,
            "y1": 1.0,
            "col": col,
            "sub": None,
            "band": None,
        }

    local_x = (cx - x0) / (x1 - x0) if x1 > x0 else 0.0
    sub = column_index(local_x, 4)
    sw = (x1 - x0) / 4.0
    sx0, sx1 = x0 + sub * sw, x0 + (sub + 1) * sw
    if round_i == 3:
        return {
            "x0": sx0,
            "y0": 0.0,
            "x1": sx1,
            "y1": 1.0,
            "col": col,
            "sub": sub,
            "band": None,
        }

    band = column_index(cy, 4)
    by0, by1 = band * 0.25, (band + 1) * 0.25
    return {
        "x0": sx0,
        "y0": by0,
        "x1": sx1,
        "y1": by1,
        "col": col,
        "sub": sub,
        "band": band,
    }


def pixel_crop_box(img_w: int, img_h: int, window: dict) -> dict:
    left = max(0, min(img_w - 1, int(window["x0"] * img_w)))
    right = max(left + 1, min(img_w, int(round(window["x1"] * img_w))))
    top = max(0, min(img_h - 1, int(window["y0"] * img_h)))
    bottom = max(top + 1, min(img_h, int(round(window["y1"] * img_h))))
    return {"left": left, "top": top, "right": right, "bottom": bottom, "w": img_w, "h": img_h}


def remap_local_to_full(local_x: float, local_y: float, px: dict) -> tuple[float, float]:
    cw = px["right"] - px["left"]
    ch = px["bottom"] - px["top"]
    full_x = (px["left"] + local_x * cw) / px["w"]
    full_y = (px["top"] + local_y * ch) / px["h"]
    return min(1.0, max(0.0, full_x)), min(1.0, max(0.0, full_y))


def scene_crop_dir(scene_index: int) -> Path:
    return CROPS_DIR / f"scene-{scene_index:02d}"


def build_crops_for_scene(scene_index: int) -> dict:
    path = scene_image_path(scene_index)
    box = gt_box(scene_index)
    img = Image.open(path).convert("RGB")
    W, H = img.size
    out_dir = scene_crop_dir(scene_index)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta: dict = {
        "scene": scene_index,
        "source": path.name,
        "image_px": {"w": W, "h": H},
        "gt": box,
        "rounds": {},
    }
    win_keys = ("x0", "y0", "x1", "y1", "col", "sub", "band")
    for round_i in range(1, MAX_ROUNDS + 1):
        window = crop_window_for_round(box, round_i)
        px = pixel_crop_box(W, H, window)
        entry: dict = {
            "round": round_i,
            "window": {k: window[k] for k in win_keys},
            "pixels": px,
        }
        if round_i == 1:
            entry["image"] = None
        else:
            crop = img.crop((px["left"], px["top"], px["right"], px["bottom"]))
            rel = f"round{round_i}.png"
            crop.save(out_dir / rel, format="PNG")
            entry["image"] = f"crops/scene-{scene_index:02d}/{rel}"
        meta["rounds"][str(round_i)] = entry

    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def build_all_crops() -> list[dict]:
    CROPS_DIR.mkdir(exist_ok=True)
    return [build_crops_for_scene(i) for i in scene_indices()]


def load_crop_meta(scene_index: int) -> dict:
    meta_path = scene_crop_dir(scene_index) / "meta.json"
    if not meta_path.exists():
        return build_crops_for_scene(scene_index)
    return json.loads(meta_path.read_text(encoding="utf-8"))


def find_image_for_round(scene_index: int, round_i: int) -> tuple[Path, dict]:
    meta = load_crop_meta(scene_index)
    round_meta = meta["rounds"][str(round_i)]
    if round_i == 1:
        return scene_image_path(scene_index), round_meta
    rel = round_meta.get("image")
    if not rel:
        raise RuntimeError(f"missing crop for scene {scene_index} round {round_i}")
    path = HERE / rel
    if not path.exists():
        meta = build_crops_for_scene(scene_index)
        round_meta = meta["rounds"][str(round_i)]
        path = HERE / round_meta["image"]
    return path, round_meta


def find_waldo(scene_index: int, *, round_i: int = 1) -> dict:
    if round_i < 1 or round_i > MAX_ROUNDS:
        raise ValueError(f"round must be 1..{MAX_ROUNDS}")
    box = gt_box(scene_index)
    find_path, round_meta = find_image_for_round(scene_index, round_i)
    px = round_meta["pixels"]

    headers = {"Authorization": f"Bearer {api_key()}", "Content-Type": "application/json"}
    with httpx.Client(timeout=180.0, headers=headers) as client:
        model = pick_model(client)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": image_data_url(WALDO_REF, max_edge=1024)},
                    },
                    {"type": "image_url", "image_url": {"url": image_data_url(find_path)}},
                ],
            }
        ]
        raw = ask_model(client, model, messages)

    pin = normalize_pin(parse_pin(raw), model=model)
    pin["raw"] = raw
    pin_ok = bool(pin.get("found")) and "x" in pin and "y" in pin
    local_x = float(pin["x"]) if pin_ok else None
    local_y = float(pin["y"]) if pin_ok else None
    if pin_ok and local_x is not None and local_y is not None:
        x, y = remap_local_to_full(local_x, local_y, px)
    else:
        x = y = None

    hit = bool(pin_ok and x is not None and y is not None and is_hit(x, y, box))
    out: dict = {
        "scene": scene_index,
        "round": round_i,
        "max_rounds": MAX_ROUNDS,
        "hit": hit,
        "feedback": None if hit else "wrong",
        "pin_ok": pin_ok,
        "model": model,
        "raw": raw,
        "note": pin.get("note"),
        "crop": {"window": round_meta.get("window"), "image": round_meta.get("image")},
    }
    if pin_ok:
        out.update({"x": x, "y": y, "local_x": local_x, "local_y": local_y, "found": True})
    else:
        out["found"] = False
    return out


def _utc_now() -> tuple[int, str]:
    now = datetime.now(timezone.utc)
    ms = int(now.timestamp() * 1000)
    iso = now.isoformat(timespec="milliseconds").replace("+00:00", "Z")
    return ms, iso


def start_run() -> dict:
    global _CURRENT_RUN
    RESULTS_DIR.mkdir(exist_ok=True)
    ms, iso = _utc_now()
    run_id = f"run-{ms}"
    path = RESULTS_DIR / f"{run_id}.json"
    doc = {
        "run_id": run_id,
        "started_at_ms": ms,
        "started_at": iso,
        "scenes": scene_indices(),
        "max_rounds": MAX_ROUNDS,
        "guesses": [],
    }
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    with _RUN_LOCK:
        _CURRENT_RUN = {"run_id": run_id, "path": str(path), "doc": doc}
    return {"run_id": run_id, "path": path.name, "started_at": iso, "started_at_ms": ms}


def record_guess(
    result: dict,
    *,
    scene_elapsed_ms: float | None = None,
    client_t_ms: int | None = None,
) -> dict:
    global _CURRENT_RUN
    ms, iso = _utc_now()
    entry = {
        "scene": result.get("scene"),
        "round": result.get("round"),
        "x": result.get("x"),
        "y": result.get("y"),
        "local_x": result.get("local_x"),
        "local_y": result.get("local_y"),
        "correct": bool(result.get("hit")),
        "pin_ok": bool(result.get("pin_ok")),
        "t_ms": ms,
        "t_iso": iso,
        "scene_elapsed_ms": scene_elapsed_ms,
        "client_t_ms": client_t_ms,
        "model": result.get("model"),
        "note": result.get("note"),
    }
    with _RUN_LOCK:
        if _CURRENT_RUN is None:
            RESULTS_DIR.mkdir(exist_ok=True)
            run_id = f"run-{ms}"
            path = RESULTS_DIR / f"{run_id}.json"
            doc = {
                "run_id": run_id,
                "started_at_ms": ms,
                "started_at": iso,
                "scenes": scene_indices(),
                "max_rounds": MAX_ROUNDS,
                "guesses": [],
            }
            _CURRENT_RUN = {"run_id": run_id, "path": str(path), "doc": doc}
        assert _CURRENT_RUN is not None
        _CURRENT_RUN["doc"]["guesses"].append(entry)
        path = Path(_CURRENT_RUN["path"])
        path.write_text(json.dumps(_CURRENT_RUN["doc"], indent=2) + "\n", encoding="utf-8")
        return {
            "run_id": _CURRENT_RUN["run_id"],
            "path": path.name,
            "guess_index": len(_CURRENT_RUN["doc"]["guesses"]) - 1,
            "recorded_at_ms": ms,
            "recorded_at": iso,
        }


def _json_response(handler: SimpleHTTPRequestHandler, code: int, payload: dict) -> None:
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(HERE), **kwargs)

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/api/config":
            try:
                idxs = scene_indices()
                _json_response(
                    self,
                    200,
                    {
                        "scenes": idxs,
                        "num_scenes": len(idxs),
                        "max_rounds": MAX_ROUNDS,
                        "has_waldo_ref": WALDO_REF.exists(),
                        "has_labels": LABELS_PATH.exists(),
                        "api_base": API_BASE,
                        "preferred_model": PREFERRED_MODEL,
                    },
                )
            except Exception as exc:
                _json_response(self, 500, {"error": str(exc)})
            return
        if path == "/api/labels":
            try:
                _json_response(self, 200, read_labels())
            except Exception as exc:
                _json_response(self, 500, {"error": str(exc)})
            return
        if self.path in ("/", "/index.html"):
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"

        if path == "/api/labels":
            try:
                write_labels(json.loads(raw.decode("utf-8") or "{}"))
                _json_response(
                    self,
                    200,
                    {
                        "ok": True,
                        "path": LABELS_PATH.name,
                        "count": len(read_labels()["labels"]),
                    },
                )
            except Exception as exc:
                _json_response(self, 500, {"error": str(exc)})
            return

        if path == "/api/run/start":
            try:
                _json_response(self, 200, start_run())
            except Exception as exc:
                _json_response(self, 500, {"error": str(exc)})
            return

        if path != "/api/find":
            self.send_error(404)
            return

        try:
            req = json.loads(raw.decode("utf-8") or "{}")
            scene = int(req.get("scene", 0))
            round_i = int(req.get("round", 1))
            scene_elapsed_ms = req.get("scene_elapsed_ms")
            if scene_elapsed_ms is not None:
                scene_elapsed_ms = float(scene_elapsed_ms)
            client_t_ms = req.get("client_t_ms")
            if client_t_ms is not None:
                client_t_ms = int(client_t_ms)

            result = find_waldo(scene, round_i=round_i)
            result["recording"] = record_guess(
                result,
                scene_elapsed_ms=scene_elapsed_ms,
                client_t_ms=client_t_ms,
            )
            _json_response(self, 200, result)
        except Exception as exc:
            msg = str(exc)
            sys.stderr.write(f"/api/find error: {msg}\n")
            _json_response(self, 500, {"error": msg})


def main() -> None:
    api_key()
    sys.stderr.write("Overshoot API key detected.\n")
    if not WALDO_REF.exists():
        sys.stderr.write(f"Missing {WALDO_REF.name} — see README / assets/.\n")
        sys.exit(1)
    idxs = scene_indices()
    if not idxs:
        sys.stderr.write("Missing scene-XX.png files — see README / assets/.\n")
        sys.exit(1)
    if not LABELS_PATH.exists():
        sys.stderr.write(
            "Missing labels.json — copy labels.example.json or use annotate.html.\n"
        )
        sys.exit(1)

    RESULTS_DIR.mkdir(exist_ok=True)
    build_all_crops()

    port = int(os.environ.get("PORT", "8765"))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"App        → http://127.0.0.1:{port}/", flush=True)
    print(f"Annotator  → http://127.0.0.1:{port}/annotate.html", flush=True)
    print(f"Results    → {RESULTS_DIR}/", flush=True)
    print(f"Scenes     → {idxs}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbye", flush=True)


if __name__ == "__main__":
    main()
