"""조인: segments.jsonl(마스터 타임라인) + melody_data + lyrics_snapped + spk_map ↔ 박 세그먼트.

발화는 곡(uuid)별로 song_start 순. 박 세그먼트에 (허용치 안으로) 완전히 들어가면 contained, 걸치면 opaque로
남겨 "덮을 수 있는 마디"의 경계로만 쓴다.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field

from . import io
from .beatclock import BeatClock
from .config import Config

QC_MODES = ("strict", "relaxed", "none")


@dataclass
class Utterance:
    item_name: str
    uuid: str
    song_stem: str
    song_start: float
    song_end: float
    mode: str
    melody: dict | None
    lyrics: dict | None
    speaker: str
    contained: bool = False
    segment_id: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.song_end - self.song_start


def qc_flags(melody: dict) -> dict:
    """strict = bind_notes의 qc.pass, relaxed = 짧은 음절·음표 없는 음절 1개까지 허용, none = 음절마다 음표 ≥ 1.

    qc 필드는 행마다 다르다(1,707행은 reason만 있고 syllables가 빈 목록) → 음절 목록에서 직접 센다.
    """
    syls = melody.get("syllables") or []
    if not syls:
        return {"strict": False, "relaxed": False, "none": False}
    every = all(s["notes"] for s in syls)
    min_dur = min(s["end"] - s["start"] for s in syls)
    n_no_note = sum(1 for s in syls if not s["notes"])
    return {"strict": bool(melody["qc"]["pass"]),
            "relaxed": bool(min_dur >= 0.03 and n_no_note <= 1 and every),
            "none": every}


def usable_reason(utt: Utterance, qc_mode: str, modes_kept=None) -> str | None:
    """None이면 쓸 수 있음. 아니면 첫 번째 탈락 사유."""
    from .config import MODES_KEPT
    if utt.melody is None:
        return "no_melody_row"
    if utt.mode not in (modes_kept or MODES_KEPT):
        return "mode_not_kept"
    if not qc_flags(utt.melody)[qc_mode]:
        return "qc_fail"
    return None


def load_utterances(cfg: Config) -> dict[str, list[Utterance]]:
    p = cfg.paths
    melody = {r["item_name"]: r for r in io.iter_jsonl(p.melody_data)}
    snapped = {r["item_name"]: r for r in io.iter_jsonl(p.lyrics_snapped)}
    spk = io.read_json(p.spk_map).get("item2spk", {})
    by: dict[str, list[Utterance]] = collections.defaultdict(list)
    for s in io.iter_jsonl(p.segments):
        by[s["uuid"]].append(Utterance(
            item_name=s["item_name"], uuid=s["uuid"], song_stem=io.nfc(s["song_stem"]),
            song_start=float(s["song_start"]), song_end=float(s["song_end"]), mode=io.nfc(s["mode"]),
            melody=melody.get(s["item_name"]), lyrics=snapped.get(s["item_name"]),
            speaker=spk.get(s["item_name"], "unknown")))
    for utts in by.values():
        utts.sort(key=lambda u: (u.song_start, u.item_name))
    return dict(by)


def load_clocks(cfg: Config) -> dict[tuple[str, str], dict]:
    """(uuid, seg_id) → {"clock", "seg", "file"} — done 세그먼트만."""
    out = {}
    for key, fdict, seg in io.done_segments(io.load_beat_label_files(cfg.paths.beat_labels_dir)):
        if len(seg.get("beats", [])) < 2:
            continue
        clock = BeatClock.from_segment(seg, cfg.ticks_per_beat, cfg.dedup_s, cfg.extrapolate_beats)
        out[(key, seg["id"])] = {"clock": clock, "seg": seg, "file": fdict}
    return dict(sorted(out.items(), key=lambda kv: (kv[0][0], kv[1]["seg"]["start"])))


def assign_to_segments(utts_by_uuid: dict[str, list[Utterance]], clocks: dict, tol: float
                       ) -> dict[tuple[str, str], list[Utterance]]:
    """세그먼트마다 겹치는 발화를 시각순으로. contained=True는 허용치 안에 완전히 들어간 것, False는 걸친 것(opaque)."""
    groups: dict[tuple[str, str], list[Utterance]] = {}
    for key, entry in clocks.items():
        uuid, seg_id = key
        seg = entry["seg"]
        rows = []
        for u in utts_by_uuid.get(uuid, []):
            if u.song_end <= seg["start"] or u.song_start >= seg["end"]:
                continue
            inside = u.song_start >= seg["start"] - tol and u.song_end <= seg["end"] + tol
            rows.append(Utterance(**{**u.__dict__, "contained": inside, "segment_id": seg_id}))
        groups[key] = rows
    return groups


def funnel(groups: dict, qc_modes=QC_MODES) -> dict:
    """포함 발화 수·시간과 QC 모드별 usable 수."""
    out = collections.Counter()
    hours = collections.Counter()
    for utts in groups.values():
        for u in utts:
            if not u.contained:
                out["opaque_overlap"] += 1
                continue
            out["contained"] += 1
            hours["contained"] += u.duration
            for m in qc_modes:
                r = usable_reason(u, m)
                if r is None:
                    out[f"usable_{m}"] += 1
                    hours[f"usable_{m}"] += u.duration
                elif m == "strict":
                    out[f"reason_{r}"] += 1
    return {"counts": dict(out), "hours": {k: round(v / 3600, 2) for k, v in hours.items()}}
