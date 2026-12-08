"""입력 읽기: 박 라벨(PansoriBeatLabeler), segments/notes(DiffSinger), SOFA TextGrid. 다른 레포는 데이터만 읽는다."""
from __future__ import annotations

import collections
import glob
import os
import re
from dataclasses import dataclass, field

from tools.beatgrid import io

_INTERVAL = re.compile(r'xmin = ([-\d.eE+]+)\s+xmax = ([-\d.eE+]+)\s+text = "(.*?)"', re.S)


def read_textgrid_tier(path: str, tier: str = "words") -> list[tuple[float, float, str]]:
    """IntervalTier 하나를 [(start, end, text)]로. 의존성 없이 SOFA가 쓰는 ooTextFile 형식만 읽는다."""
    with open(path, "r", encoding="utf-8") as fp:
        txt = fp.read()
    parts = re.split(r'name = "', txt)
    for part in parts[1:]:
        name, body = part.split('"', 1)
        if name == tier:
            return [(float(a), float(b), io.nfc(c)) for a, b, c in _INTERVAL.findall(body)]
    raise KeyError(f"{path}: tier {tier!r} 없음")


@dataclass
class LabelSegment:
    key: str                 # uuid8
    stem: str
    seg: dict
    source_dir: str
    status: str


def load_label_segments(sources: list[dict]) -> list[LabelSegment]:
    """label_sources 각 dir에서 statuses에 든 세그먼트. track-schema 파일(구 형식)은 건너뛴다."""
    out = []
    for src in sources:
        keep = set(src.get("statuses") or ["done"])
        for path in sorted(glob.glob(os.path.join(src["dir"], "*.json"))):
            if path.endswith(".track-schema.json"):
                continue
            d = io.read_json(path)
            stem = io.nfc(d.get("stem", os.path.basename(path)[:-5]))
            for seg in d.get("segments", []):
                if seg.get("status") in keep and len(seg.get("beats", [])) >= 2:
                    out.append(LabelSegment(io.track_key(stem), stem, seg, src["dir"], seg.get("status")))
    return out


@dataclass
class Utt:
    item_name: str
    uuid: str
    song_stem: str
    song_start: float
    song_end: float
    mode: str
    speaker: str
    index: int               # item_name 뒤 4자리: 연속 발화 판정
    notes: list | None = None          # [[midi, s, e]] 발화 시각
    words: list | None = None          # [(s, e, text)] 발화 시각
    extra: dict = field(default_factory=dict)


def load_utterances(paths: dict) -> dict[str, list[Utt]]:
    notes = {r["item_name"]: r["notes"] for r in io.iter_jsonl(paths["notes"])}
    spk = io.read_json(paths["spk_map"]).get("item2spk", {})
    by: dict[str, list[Utt]] = collections.defaultdict(list)
    for s in io.iter_jsonl(paths["segments"]):
        name = s["item_name"]
        by[s["uuid"]].append(Utt(
            item_name=name, uuid=s["uuid"], song_stem=io.nfc(s["song_stem"]),
            song_start=float(s["song_start"]), song_end=float(s["song_end"]), mode=io.nfc(s["mode"]),
            speaker=spk.get(name, "unknown"), index=int(name.rsplit("_", 1)[1]), notes=notes.get(name)))
    for utts in by.values():
        utts.sort(key=lambda u: (u.song_start, u.item_name))
    return dict(by)


def attach_words(utt: Utt, sofa_dir: str) -> bool:
    path = os.path.join(sofa_dir, utt.item_name + ".TextGrid")
    if not os.path.exists(path):
        return False
    utt.words = read_textgrid_tier(path, "words")
    return True


# ---------------------------------------------------------------- ROSVOT MIDI (의존성 없는 SMF 읽기)

def _varlen(data: bytes, i: int) -> tuple[int, int]:
    v = 0
    while True:
        b = data[i]
        i += 1
        v = (v << 7) | (b & 0x7F)
        if not b & 0x80:
            return v, i


def read_midi_notes(path: str) -> list[tuple[int, float, float]]:
    """SMF → [(pitch, start_s, end_s)] 시작순. 템포 변경 반영(pretty_midi와 같은 규칙: 전 트랙 템포 맵 공유).
    같은 음높이 note-on이 겹치면 가장 오래된 것부터 닫는다(FIFO)."""
    with open(path, "rb") as fp:
        data = fp.read()
    if data[:4] != b"MThd":
        raise ValueError(f"{path}: MIDI 아님")
    hlen = int.from_bytes(data[4:8], "big")
    ntrk = int.from_bytes(data[10:12], "big")
    division = int.from_bytes(data[12:14], "big")
    if division & 0x8000:
        raise ValueError("SMPTE division 미지원")
    i = 8 + hlen
    tempo_events = [(0, 500000)]
    raw = []                                     # (tick, kind, pitch)
    for _ in range(ntrk):
        assert data[i:i + 4] == b"MTrk"
        tlen = int.from_bytes(data[i + 4:i + 8], "big")
        j, end = i + 8, i + 8 + tlen
        tick, status = 0, 0
        while j < end:
            dt, j = _varlen(data, j)
            tick += dt
            b = data[j]
            if b == 0xFF:
                mtype = data[j + 1]
                ln, j = _varlen(data, j + 2)
                if mtype == 0x51:
                    tempo_events.append((tick, int.from_bytes(data[j:j + 3], "big")))
                j += ln
                continue
            if b in (0xF0, 0xF7):
                ln, j = _varlen(data, j + 1)
                j += ln
                continue
            if b & 0x80:
                status = b
                j += 1
            hi = status & 0xF0
            if hi in (0xC0, 0xD0):
                j += 1
                continue
            d1, d2 = data[j], data[j + 1]
            j += 2
            if hi == 0x90 and d2 > 0:
                raw.append((tick, 1, d1))
            elif hi == 0x80 or (hi == 0x90 and d2 == 0):
                raw.append((tick, 0, d1))
        i = end
    tempo_events.sort()
    # tick → 초
    segs = []                                    # (tick0, sec0, sec_per_tick)
    sec, last_tick, spt = 0.0, 0, 500000 / 1e6 / division
    for t, us in tempo_events:
        sec += (t - last_tick) * spt
        last_tick, spt = t, us / 1e6 / division
        segs.append((t, sec, spt))

    def to_sec(tk):
        k = 0
        while k + 1 < len(segs) and segs[k + 1][0] <= tk:
            k += 1
        return segs[k][1] + (tk - segs[k][0]) * segs[k][2]

    raw.sort(key=lambda x: (x[0], x[1]))         # 같은 tick이면 off 먼저
    open_: dict[int, list[int]] = collections.defaultdict(list)
    notes = []
    for tk, kind, p in raw:
        if kind == 1:
            open_[p].append(tk)
        elif open_[p]:
            st = open_[p].pop(0)
            if tk > st:
                notes.append((p, to_sec(st), to_sec(tk)))
    notes.sort(key=lambda n: (n[1], n[0]))
    return notes


def slice_notes(song_notes, start: float, end: float) -> list[list]:
    """DiffSinger preprocess/pansori_lib.py:slice_notes와 같은 규칙: 겹치는 음표를 잘라 발화 시각으로."""
    out = [[p, round(max(s, start) - start, 4), round(min(e, end) - start, 4)]
           for p, s, e in song_notes if not (e <= start or s >= end)]
    out.sort(key=lambda x: x[1])
    return out


def fill_notes_from_midi(by_uuid: dict, midi_dir: str) -> dict:
    """notes.jsonl에 없는 발화(MFA 실패 등)의 음표를 곡 MIDI에서 잘라 채운다. → 통계."""
    stats = collections.Counter()
    for utts in by_uuid.values():
        missing = [u for u in utts if u.notes is None]
        if not missing:
            continue
        path = os.path.join(midi_dir, f"{missing[0].song_stem}_vocal.mid")
        if not os.path.exists(path):
            stats["midi_missing"] += len(missing)
            continue
        song = read_midi_notes(path)
        for u in missing:
            u.notes = slice_notes(song, u.song_start, u.song_end)
            u.extra["notes_source"] = "midi"
            stats["filled"] += 1
    return dict(stats)
