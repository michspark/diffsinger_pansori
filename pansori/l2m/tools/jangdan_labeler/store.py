"""장단 레이블러 저장소 — 분할 검증, 초안(아니리 + 파일명 장단), 라벨 입출력, 파형 peaks.

곡 하나의 라벨은 [0, duration]을 빈틈·겹침 없이 나눈 연속 구간(span) 목록이다.
"""
from __future__ import annotations

import json
import math
import os
import unicodedata

import numpy as np
import soundfile as sf

ANIRI = "아니리"
UNKNOWN = "미정"
MIN_SPAN_SEC = 0.2          # UI가 이보다 짧은 구간을 만들지 않는다. 초안도 같은 기준으로 다듬는다.


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def round_ms(x: float) -> float:
    return round(float(x), 3)


def track_key(stem: str) -> str:
    """파일명 앞 8자리 hex. 오디오와 labels_2.json을 잇는 키(beat_labeler의 track_key와 같다).

    wav 이름 뒤에 장단이 붙기 전의 이름(labels_2.json, beat_pred)과는 전체 파일명으로 맞지 않는다.
    """
    return stem.split("-")[0].strip().lower()


def validate_spans(spans: list[dict], duration: float, names: list[str]) -> list[dict]:
    """분할 불변식을 확인하고 ms로 반올림한 사본을 돌려준다. 어기면 ValueError."""
    if not spans:
        raise ValueError("구간이 1개 이상 있어야 합니다")
    out = [{"start": round_ms(s["start"]), "end": round_ms(s["end"]), "jangdan": nfc(s["jangdan"])}
           for s in spans]
    if out[0]["start"] != 0.0:
        raise ValueError(f"첫 구간은 0에서 시작해야 합니다 ({out[0]['start']})")
    if out[-1]["end"] != round_ms(duration):
        raise ValueError(f"마지막 구간은 duration {round_ms(duration)}에서 끝나야 합니다 ({out[-1]['end']})")
    for i, s in enumerate(out):
        if s["end"] <= s["start"]:
            raise ValueError(f"{i}번 구간의 길이가 0 이하입니다 ({s['start']}-{s['end']})")
        if s["jangdan"] not in names:
            raise ValueError(f"모르는 장단입니다: {s['jangdan']}")
        if i + 1 < len(out) and s["end"] != out[i + 1]["start"]:
            raise ValueError(f"{i}번과 {i + 1}번 구간이 이어지지 않습니다 ({s['end']} ≠ {out[i + 1]['start']})")
    return out


def filename_jangdan(stem: str, aliases: dict[str, str]) -> str | None:
    """파일명 끝 `_장단` 표기를 라벨 이름으로. 마지막 토큰이 매핑에 정확히 있을 때만."""
    last = nfc(stem).rsplit("_", 1)[-1].strip()
    return aliases.get(last)


def draft_spans(duration: float, ref: list[tuple[float, float, str]], fill: str = UNKNOWN) -> list[dict]:
    """참고 구간의 아니리만 잘라 넣은 초안. 나머지는 fill(기본 미정)."""
    dur = round_ms(duration)
    aniri = sorted((max(0.0, round_ms(s)), min(dur, round_ms(e))) for s, e, lab in ref if lab == ANIRI)
    merged: list[list[float]] = []
    for s, e in aniri:
        if e - s <= 0:
            continue
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])

    spans: list[dict] = []
    t = 0.0
    for s, e in merged:
        if s > t:
            spans.append({"start": t, "end": s, "jangdan": fill})
        spans.append({"start": s, "end": e, "jangdan": ANIRI})
        t = e
    if t < dur:
        spans.append({"start": t, "end": dur, "jangdan": fill})

    # 너무 짧은 조각은 이웃에 흡수한다(앞 구간이 있으면 앞, 없으면 뒤)
    i = 0
    while len(spans) > 1 and i < len(spans):
        s = spans[i]
        if s["end"] - s["start"] >= MIN_SPAN_SEC:
            i += 1
            continue
        if i > 0:
            spans[i - 1]["end"] = s["end"]
        else:
            spans[1]["start"] = s["start"]
        del spans[i]
    # 흡수 뒤 같은 장단이 이웃하면 합친다
    out: list[dict] = []
    for s in spans:
        if out and out[-1]["jangdan"] == s["jangdan"]:
            out[-1]["end"] = s["end"]
        else:
            out.append(dict(s))
    return out


def load_ref(path: str) -> dict[str, list[tuple[float, float, str]]]:
    """Label Studio export(labels_2.json)를 {track_key: [(start, end, label)]}로 읽는다."""
    with open(path, "r", encoding="utf-8") as fp:
        tasks = json.load(fp)
    out: dict[str, list[tuple[float, float, str]]] = {}
    for task in tasks:
        rows: list[tuple[float, float, str]] = []
        anns = task.get("annotations") or []
        for r in (anns[0].get("result", []) if anns else []):
            v = r.get("value", {})
            if "start" in v and "end" in v and v.get("labels"):
                rows.append((float(v["start"]), float(v["end"]), nfc(v["labels"][0])))
        out[track_key(nfc(task["file_upload"]))] = sorted(rows)
    return out


def read_json(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def write_json_atomic(path: str, obj) -> None:
    """tmp에 쓰고 rename. 기존 파일은 .bak 한 벌로 보존."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(obj, fp, ensure_ascii=False, indent=1)
    if os.path.exists(path):
        os.replace(path, path + ".bak")
    os.replace(tmp, path)


def audio_duration(path: str) -> float:
    """ms 단위로 내림. 올리면 끝 경계가 재생할 수 없는 자리에 놓인다."""
    info = sf.info(path)
    return math.floor(info.frames * 1000 / info.samplerate) / 1000


def compute_peaks(path: str, per_sec: int = 50) -> list[float]:
    """창마다 모든 채널의 최대 절댓값. 블록 단위로 읽어 30분짜리 wav도 메모리에 다 올리지 않는다."""
    sr = sf.info(path).samplerate
    hop = max(1, sr // per_sec)
    out: list[np.ndarray] = []
    for block in sf.blocks(path, blocksize=hop * 2000, dtype="float32", always_2d=True):
        amp = np.abs(block).max(axis=1)
        pad = (-len(amp)) % hop
        if pad:
            amp = np.concatenate([amp, np.zeros(pad, dtype=amp.dtype)])
        out.append(amp.reshape(-1, hop).max(axis=1))
    peaks = np.concatenate(out) if out else np.zeros(0)
    return [round(float(v), 3) for v in peaks]


def cached_peaks(path: str, stem: str, cache_dir: str, per_sec: int = 50) -> list[float]:
    cache = os.path.join(cache_dir, stem + ".json")
    hit = read_json(cache)
    if hit is not None and hit.get("per_sec") == per_sec and hit.get("mtime") == os.path.getmtime(path):
        return hit["peaks"]
    peaks = compute_peaks(path, per_sec)
    write_json_atomic(cache, {"per_sec": per_sec, "mtime": os.path.getmtime(path), "peaks": peaks})
    return peaks
