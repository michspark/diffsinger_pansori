"""파일 입출력과 키 규칙. 다른 레포(DiffSinger/pansori)의 코드는 import하지 않고 데이터 파일만 읽는다."""
from __future__ import annotations

import glob
import json
import os
import unicodedata
from typing import Iterable, Iterator


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def track_key(stem: str) -> str:
    """파일명 앞 8자리 hex. beat_labels의 stem과 DiffSinger의 uuid를 잇는 키(tools/jangdan_labeler/store.py와 같은 규칙)."""
    return stem.split("-")[0].strip().lower()


def iter_jsonl(path) -> Iterator[dict]:
    with open(path, "r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_jsonl(path) -> list[dict]:
    return list(iter_jsonl(path))


def write_jsonl(path, rows: Iterable[dict]) -> int:
    """tmp에 쓰고 rename. 중간에 실패하면 기존 파일은 그대로다."""
    path = str(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    n = 0
    try:
        with open(tmp, "w", encoding="utf-8") as fp:
            for row in rows:
                fp.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    os.replace(tmp, path)
    return n


def read_json(path):
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def write_json(path, obj) -> None:
    path = str(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fp:
            json.dump(obj, fp, ensure_ascii=False, indent=1)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    os.replace(tmp, path)


def load_beat_label_files(label_dir: str) -> list[dict]:
    """beat_labels/*.json (`.bak`는 glob에서 제외). stem은 NFC."""
    out = []
    for path in sorted(glob.glob(os.path.join(label_dir, "*.json"))):
        d = read_json(path)
        d["stem"] = nfc(d["stem"])
        d["_path"] = path
        out.append(d)
    return out


def done_segments(label_files: list[dict]) -> list[tuple[str, dict, dict]]:
    """(track_key, 파일 dict, 세그먼트 dict) — status == done 인 세그먼트만."""
    out = []
    for d in label_files:
        key = track_key(d["stem"])
        for seg in d.get("segments", []):
            if seg.get("status") == "done":
                out.append((key, d, seg))
    return out
