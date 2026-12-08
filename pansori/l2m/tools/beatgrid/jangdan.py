"""장단 메타(계획 §4 장단). 청크 단위로 결정한다: jangdan_labels 구간 > 파일명 접미사 > 창본 블록 투표 > null."""
from __future__ import annotations

import collections
import glob
import os

import yaml

from . import io
from .config import Config

NOT_A_JANGDAN = {"아니리", "창조", "무장단", "무장단창조", None, ""}
_REPLACE = [("진양조", "진양"), ("잦은", "자진"), ("몰이", "모리"), ("머리", "모리")]


def normalize_jangdan(s: str | None) -> str | None:
    if s is None:
        return None
    s = io.nfc(s).replace(" ", "")
    for a, b in _REPLACE:
        s = s.replace(a, b)
    return s or None


class JangdanSources:
    def __init__(self, cfg: Config):
        p = cfg.paths
        with open(p.labeler_config, "r", encoding="utf-8") as fp:
            labeler = yaml.safe_load(fp) or {}
        self.aliases = {io.nfc(k): io.nfc(v) for k, v in (labeler.get("filename_jangdan") or {}).items()}
        # (2) 파일명 접미사: track_key → 장단
        self.by_filename: dict[str, str] = {}
        for f in os.listdir(p.audio_dir):
            stem, ext = os.path.splitext(f)
            if ext.lower() != ".wav":
                continue
            stem = io.nfc(stem)
            name = self.aliases.get(stem.rsplit("_", 1)[-1].strip())
            if name:
                self.by_filename[io.track_key(stem)] = name
        # (1) 구간 레이블: track_key → (label dict, path)
        self.labels: dict[str, tuple[dict, str]] = {}
        if p.jangdan_labels_dir and os.path.isdir(p.jangdan_labels_dir):
            for path in sorted(glob.glob(os.path.join(p.jangdan_labels_dir, "*.json"))):
                d = io.read_json(path)
                if not isinstance(d, dict) or "spans" not in d:
                    continue
                key = io.track_key(io.nfc(d.get("stem", os.path.basename(path))))
                prev = self.labels.get(key)
                if prev is None or (prev[0].get("status") != "done" and d.get("status") == "done"):
                    self.labels[key] = (d, path)
        # (3) 창본 블록
        self.blocks: dict[tuple[str, int], str | None] = {}
        for b in io.iter_jsonl(p.corpus):
            self.blocks[(io.nfc(b["book"]), int(b["block"]))] = normalize_jangdan(b.get("jangdan"))

    def label_file(self, uuid: str) -> str | None:
        hit = self.labels.get(uuid)
        return hit[1] if hit else None

    def for_chunk(self, row: dict) -> dict:
        uuid = row["uuid"]
        start, end = row["song_start"], row["song_end"]
        hit = self.labels.get(uuid)
        if hit:
            label = hit[0]
            mid = (start + end) / 2
            for sp in label.get("spans", []):
                if sp["start"] <= mid < sp["end"]:
                    overlap = max(0.0, min(end, sp["end"]) - max(start, sp["start"]))
                    conf = round(overlap / (end - start), 4) if end > start else None
                    return {"name": io.nfc(sp["jangdan"]), "source": "labels", "confidence": conf, "votes": None}
        name = self.by_filename.get(uuid)
        if name:
            return {"name": name, "source": "filename", "confidence": 1.0, "votes": None}
        votes: collections.Counter = collections.Counter()
        for u in row.get("utterances", []):
            ref = u.get("book_ref")
            if u.get("book_source") != "book" or not ref:
                continue
            j = self.blocks.get((io.nfc(ref["book"]), int(ref["block"])))
            if j in NOT_A_JANGDAN:
                continue
            votes[j] += 1
        if votes:
            name, n = votes.most_common(1)[0]
            return {"name": name, "source": "corpus", "confidence": round(n / sum(votes.values()), 4),
                    "votes": dict(votes.most_common())}
        return {"name": None, "source": None, "confidence": None, "votes": None}
