"""장단 구간 레이블러 서버.

  conda run -n pansori --no-capture-output python -m uvicorn tools.jangdan_labeler.server:app --port 8770   (L2M 루트)

곡 전체를 연속 구간으로 나눠 장단 이름을 붙이고 label_dir/{stem}.json에 저장한다.
설계: docs/superpowers/specs/2026-10-09-jangdan-labeler-design.md
"""
from __future__ import annotations

import os
import threading
from datetime import datetime
from functools import lru_cache

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from tools.jangdan_labeler import store
from tools.pathvars import expand

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "config.yaml"), "r", encoding="utf-8") as _fp:
    CFG = expand(yaml.safe_load(_fp))
NAMES = [j["name"] for j in CFG["jangdan"]]
FILENAME_JANGDAN = {store.nfc(k): store.nfc(v) for k, v in (CFG.get("filename_jangdan") or {}).items()}
assert set(FILENAME_JANGDAN.values()) <= set(NAMES), \
    f"filename_jangdan에 장단 목록에 없는 이름: {set(FILENAME_JANGDAN.values()) - set(NAMES)}"

app = FastAPI(title="Pansori jangdan labeler")
_save_lock = threading.Lock()
_peaks_lock = threading.Lock()


class Span(BaseModel):
    start: float
    end: float
    jangdan: str


class TrackLabel(BaseModel):
    status: str = "in_progress"         # in_progress | done
    spans: list[Span]
    note: str = ""


@lru_cache(maxsize=1)
def audio_files() -> dict[str, str]:
    """{NFC stem: path}. 오디오 폴더가 바뀌면 서버를 다시 띄운다."""
    out = {}
    for name in sorted(os.listdir(CFG["audio_dir"])):
        stem, ext = os.path.splitext(name)
        if ext.lower() in CFG["audio_exts"]:
            out[store.nfc(stem)] = os.path.join(CFG["audio_dir"], name)
    return out


@lru_cache(maxsize=1)
def original_files() -> dict[str, str]:
    """{track_key: path}. 분리 전 원본(북 포함). 길이가 분리본과 같아 구간을 그대로 쓴다."""
    d = CFG.get("original_dir")
    if not d or not os.path.isdir(d):
        return {}
    out = {}
    for name in sorted(os.listdir(d)):
        stem, ext = os.path.splitext(name)
        if ext.lower() in CFG["audio_exts"]:
            out[store.track_key(store.nfc(stem))] = os.path.join(d, name)
    return out


@lru_cache(maxsize=None)
def duration(stem: str) -> float:
    return store.audio_duration(audio_files()[stem])


@lru_cache(maxsize=1)
def ref_table() -> dict[str, list[tuple[float, float, str]]]:
    path = CFG.get("ref_json")
    return store.load_ref(path) if path and os.path.exists(path) else {}


def _path(stem: str, src: str = "vocal") -> str:
    """src: vocal(분리본) | original(원본)."""
    stem = store.nfc(stem)
    if stem not in audio_files():
        raise HTTPException(404, f"모르는 곡: {stem}")
    if src == "vocal":
        return audio_files()[stem]
    if src == "original":
        path = original_files().get(store.track_key(stem))
        if path is None:
            raise HTTPException(404, f"원본이 없는 곡: {stem}")
        return path
    raise HTTPException(400, "src는 vocal|original 이어야 합니다")


def _label_path(stem: str) -> str:
    return os.path.join(CFG["label_dir"], store.nfc(stem) + ".json")


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))


@app.get("/api/config")
def config():
    return {"jangdan": CFG["jangdan"], "unknown": store.UNKNOWN, "min_span_sec": store.MIN_SPAN_SEC,
            "has_original": bool(original_files())}


@app.get("/api/tracks")
def tracks():
    out = []
    for stem in audio_files():
        label = store.read_json(_label_path(stem))
        out.append({"stem": stem, "duration": duration(stem),
                    "status": label["status"] if label else "none",
                    "n_spans": len(label["spans"]) if label else None})
    return out


@app.get("/api/tracks/{stem}")
def track(stem: str):
    _path(stem)
    stem = store.nfc(stem)
    dur = duration(stem)
    ref = ref_table().get(store.track_key(stem), [])
    label = store.read_json(_label_path(stem))
    is_draft = label is None
    if is_draft:
        fill = store.filename_jangdan(stem, FILENAME_JANGDAN) or store.UNKNOWN
        label = {"stem": stem, "duration": dur, "status": "in_progress",
                 "spans": store.draft_spans(dur, ref, fill), "note": ""}
    return {"stem": stem, "duration": dur, "label": label, "is_draft": is_draft,
            "ref": [{"start": s, "end": e, "label": lab} for s, e, lab in ref]}


@app.get("/api/peaks/{stem}")
def peaks(stem: str, src: str = "vocal"):
    path = _path(stem, src)
    stem = store.nfc(stem)
    cache_name = stem if src == "vocal" else f"{stem}.{src}"
    with _peaks_lock:      # 같은 곡을 두 번 계산하지 않도록
        data = store.cached_peaks(path, cache_name, CFG["peaks_dir"], CFG["peaks_per_sec"])
    return {"duration": duration(stem), "per_sec": CFG["peaks_per_sec"], "peaks": data}


@app.get("/audio/{stem}")
def audio(stem: str, src: str = "vocal"):
    # starlette FileResponse는 Range 요청(206)을 지원 -> 브라우저 seek 가능
    return FileResponse(_path(stem, src), media_type="audio/wav")


@app.put("/api/tracks/{stem}")
def save(stem: str, body: TrackLabel):
    _path(stem)
    stem = store.nfc(stem)
    if body.status not in ("in_progress", "done"):
        raise HTTPException(400, "status는 in_progress|done 이어야 합니다")
    dur = duration(stem)
    try:
        spans = store.validate_spans([s.model_dump() for s in body.spans], dur, NAMES)
    except ValueError as e:
        raise HTTPException(400, str(e))
    label = {"stem": stem, "duration": dur, "status": body.status, "spans": spans,
             "note": body.note, "updated_at": datetime.now().isoformat(timespec="seconds")}
    with _save_lock:
        store.write_json_atomic(_label_path(stem), label)
    return {"ok": True, "n_spans": len(spans), "updated_at": label["updated_at"]}
