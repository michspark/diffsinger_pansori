"""청크 초안 → chunks.jsonl 행(계획 §3). 장단(8단계)·split(9단계)은 뒤 단계가 채운다."""
from __future__ import annotations

import collections
import datetime as dt
import hashlib
import math
import os
import re

import numpy as np

from . import chunk as chunkmod
from . import index as indexmod
from . import io, pitch, schema, splits
from .jangdan import JangdanSources
from .config import Config

HANGUL = re.compile(r"[가-힣]")


def _hangul_count(text: str | None) -> int | None:
    return len(HANGUL.findall(text)) if text else None


class PitchContext:
    def __init__(self, cfg: Config, utts_by_uuid: dict):
        self.table = io.read_json(cfg.paths.tonic)
        self.registers: dict[str, float] = {}
        for uuid, utts in utts_by_uuid.items():
            rows = [u.melody for u in utts if u.melody is not None]
            good = [r for r in rows if r["qc"]["pass"] and r["syllables"]]
            use = good or [r for r in rows if r["syllables"]]
            if use:
                try:
                    self.registers[uuid] = pitch.piece_register(use)
                except ValueError:
                    pass

    def tonic(self, uuid: str, mode: str) -> dict:
        pc, level = pitch.resolve_tonic_pc(self.table, uuid, mode)
        reg = self.registers.get(uuid)
        midi = pitch.anchor_octave(pc, reg if reg is not None else 60.0)
        return {"pc": pc, "midi": midi, "name": pitch.note_name(midi), "level": level}


def utterance_meta(u: indexmod.Utterance, ue) -> dict:
    flags = indexmod.qc_flags(u.melody)
    ly = u.lyrics or {}
    book = ly.get("source") == "book"
    text_book = ly.get("text") if book else None
    n_syl = sum(1 for s in u.melody["syllables"] if s["notes"])
    n_book = _hangul_count(text_book)
    return {"item_name": u.item_name, "song_start": round(u.song_start, 4), "song_end": round(u.song_end, 4),
            "qc_pass": flags["strict"], "qc_relaxed": flags["relaxed"],
            "text_whisper": ly.get("text_whisper") or ly.get("text_raw") or u.melody.get("text"),
            "text_book": text_book, "book_source": ly.get("source"), "match_score": ly.get("match_score"),
            "book_ref": ly.get("book_ref"), "n_syl": n_syl, "n_syl_book": n_book,
            "syl_count_mismatch": (n_book is not None and n_book != n_syl)}


def assemble_row(ch: chunkmod.ChunkDraft, key: tuple[str, str], entry: dict, cfg: Config, pctx: PitchContext,
                 provenance: dict) -> dict:
    uuid, seg_id = key
    clock = entry["clock"]
    seg = entry["seg"]
    tpb = cfg.ticks_per_beat
    run = ch.run
    u0 = run.items[0][0]
    tonic = pctx.tonic(uuid, run.mode)
    ue_by_name = {u.item_name: ue for u, ue in run.items}
    utts = [utterance_meta(u, ue_by_name[u.item_name]) for u in ch.utterances]
    utt_index = {u["item_name"]: i for i, u in enumerate(utts)}

    events = []
    for e in ch.events:
        abs_tick = ch.tick0_abs + e.on
        bar = clock.bar_of_tick(abs_tick)
        beat = (abs_tick - clock.bar_tick(bar)) // tpb if bar is not None else None
        row = {"k": e.kind, "on": e.on, "dur": e.dur, "bar": bar, "beat": beat, "pos": abs_tick % tpb}
        if e.kind == "n":
            rel, deg, octv = pitch.rel_deg_oct(e.midi, tonic["midi"])
            row.update(syl=e.syl, cont=e.cont, midi=e.midi, rel=rel, deg=deg, oct=octv,
                       utt=utt_index[e.utt], si=e.syl_idx, ni=e.note_idx)
        events.append(row)
    notes = [e for e in events if e["k"] == "n"]
    heads = [e for e in notes if not e["cont"]]

    end_abs = ch.tick0_abs + ch.n_ticks
    b_lo, b_hi = math.floor(ch.tick0_abs / tpb), math.ceil(end_abs / tpb)
    beat_times = [round(clock.beat_time(i), 4) for i in range(b_lo, b_hi + 1)]
    bpm_med, bpm_min, bpm_max = clock.tempo_bpm(ch.tick0_abs, end_abs)
    ues = [ue_by_name[u["item_name"]] for u in utts]
    err = [x for ue in ues for x in ue.qc["rounding_err_ms"]]
    qc = {"all_pass": all(u["qc_pass"] for u in utts), "all_relaxed": all(u["qc_relaxed"] for u in utts),
          "n_notes_in": sum(ue.qc["n_notes_in"] for ue in ues),
          "n_notes_merged": sum(ue.qc["n_notes_merged"] for ue in ues),
          "n_min_dur_clamped": sum(ue.qc["n_min_dur_clamped"] for ue in ues),
          "n_onset_shifted": sum(ue.qc["n_onset_shifted"] for ue in ues),
          "n_intra_syl_gaps_absorbed": sum(ue.qc["n_intra_syl_gaps_absorbed"] for ue in ues),
          "rounding_err_ms_mean": round(float(np.mean(err)), 2) if err else None,
          "rounding_err_ms_max": round(float(max(err)), 2) if err else None,
          "cut_offset_ticks_start": ch.cut_offset_start, "cut_offset_ticks_end": ch.cut_offset_end}
    return {
        "chunk_id": f"{uuid}_s{seg_id}_b{ch.bar_start:04d}",
        "uuid": uuid, "song_stem": u0.song_stem, "speaker": u0.speaker,
        "beat_segment_id": seg_id, "beat_source": seg.get("source"),
        "mode": run.mode, "mode_binary": cfg.mode_binary.get(run.mode, run.mode),
        "ticks_per_beat": tpb,
        "bar_start": ch.bar_start, "bar_end": ch.bar_end, "n_bars": ch.n_bars,
        "beats_per_bar": clock.beats_per_bar[ch.bar_start:ch.bar_end],
        "irregular_bars": any(b != 12 for b in clock.beats_per_bar[ch.bar_start:ch.bar_end]),
        "tick0_abs": ch.tick0_abs, "bar_tick0_abs": ch.bar_tick0_abs, "n_ticks": ch.n_ticks,
        "downbeat_ticks_abs": [clock.bar_tick(k) for k in range(ch.bar_start, ch.bar_end)] + [clock.bar_end_tick(ch.bar_end - 1)],
        "beat_times": beat_times, "beat_times_first_index": b_lo,
        "extrapolated_tail": b_hi > len(clock.t) - 1,
        "song_start": round(clock.tick_to_sec(ch.tick0_abs), 4), "song_end": round(clock.tick_to_sec(end_abs), 4),
        "tempo_bpm": round(bpm_med, 2), "tempo_bpm_min": round(bpm_min, 2), "tempo_bpm_max": round(bpm_max, 2),
        "tonic": tonic,
        "jangdan": {"name": None, "source": None, "confidence": None, "votes": None},
        "utterances": utts,
        "lyrics": [e["syl"] for e in heads],
        "events": events,
        "n_notes": len(notes), "n_syllables": len(heads), "n_rests": len(events) - len(notes),
        "qc": qc,
        "split": None,
        **({"aug": True} if ch.aug else {}),
        "provenance": {**provenance, "beat_label_file": entry["file"].get("_path"),
                       "beat_label_updated_at": entry["file"].get("updated_at"), "jangdan_label_file": None},
    }


def build(cfg: Config, qc_mode: str | None = None) -> dict:
    if qc_mode:
        cfg.qc_mode = qc_mode
    utts = indexmod.load_utterances(cfg)
    clocks = indexmod.load_clocks(cfg)
    groups = indexmod.assign_to_segments(utts, clocks, cfg.containment_tol_s)
    funnel = indexmod.funnel(groups)
    pctx = PitchContext(cfg, utts)
    jsrc = JangdanSources(cfg)
    with open(cfg.source_path, "rb") as fp:
        config_sha1 = hashlib.sha1(fp.read()).hexdigest()[:12]
    provenance = {"built_at": dt.datetime.now().isoformat(timespec="seconds"), "config_sha1": config_sha1,
                  "qc_mode": cfg.qc_mode}
    rows = []
    counters: collections.Counter = collections.Counter()
    for key, entry in clocks.items():
        chunks, c = chunkmod.chunks_for_segment(groups.get(key, []), entry["clock"], cfg, entry["seg"].get("excluded") or [])
        counters.update(c)
        for ch in chunks:
            row = assemble_row(ch, key, entry, cfg, pctx, provenance)
            row["jangdan"] = jsrc.for_chunk(row)
            row["provenance"]["jangdan_label_file"] = jsrc.label_file(key[0])
            schema.validate_chunk(row)
            rows.append(row)
    base_rows = [r for r in rows if not r.get("aug")]          # split·요약은 aug 창을 빼고(창을 켜도 split이 v1과 같도록)
    mapping = splits.assign_splits(base_rows, cfg.split_fractions, cfg.split_seed, cfg.singer_disjoint, cfg.min_bars)
    splits.apply(rows, mapping)
    out = cfg.paths.out_dir
    os.makedirs(out, exist_ok=True)
    io.write_jsonl(os.path.join(out, "chunks.jsonl"), rows)
    io.write_json(os.path.join(out, "splits.json"), {"seed": cfg.split_seed, "fractions": cfg.split_fractions,
                                                      "singer_disjoint": cfg.singer_disjoint, "min_bars": cfg.min_bars,
                                                      "pieces": mapping, "summary": splits.summary(base_rows, cfg.min_bars)})
    by_bars = collections.Counter(r["n_bars"] for r in rows)
    hours = collections.defaultdict(float)
    for r in rows:
        hours[r["n_bars"]] += r["song_end"] - r["song_start"]
    report = {"qc_mode": cfg.qc_mode, "config": cfg.source_path, "built_at": provenance["built_at"],
              "funnel": {**funnel["counts"], "hours": funnel["hours"]},
              "counters": dict(sorted(counters.items())),
              "splits": splits.summary(base_rows, cfg.min_bars),
              "window_stride": getattr(cfg, "window_stride", 0),
              "aug": {"chunks": len(rows) - len(base_rows), "splits": splits.summary([r for r in rows if r.get("aug")], cfg.min_bars)},
              "jangdan": {"by_source": dict(collections.Counter(str(r["jangdan"]["source"]) for r in rows)),
                          "by_name": dict(collections.Counter(str(r["jangdan"]["name"]) for r in rows).most_common())},
              "chunks": {"total": len(rows), "by_n_bars": {str(k): v for k, v in sorted(by_bars.items())},
                         "hours_by_n_bars": {str(k): round(v / 3600, 3) for k, v in sorted(hours.items())},
                         "n_merged_beats": sum(e["clock"].n_merged for e in clocks.values()),
                         "irregular_segments": sum(1 for e in clocks.values() if e["clock"].irregular)}}
    io.write_json(os.path.join(out, "build_report.json"), report)
    return report


def validate_file(path) -> int:
    n = 0
    for row in io.iter_jsonl(path):
        schema.validate_chunk(row)
        n += 1
    return n


def resplit(cfg: Config, seed: int | None = None, singer_disjoint: bool | None = None) -> dict:
    """splits만 다시 계산해 chunks.jsonl과 splits.json을 덮어쓴다."""
    if seed is not None:
        cfg.split_seed = seed
    if singer_disjoint is not None:
        cfg.singer_disjoint = singer_disjoint
    path = os.path.join(cfg.paths.out_dir, "chunks.jsonl")
    rows = io.read_jsonl(path)
    mapping = splits.assign_splits(rows, cfg.split_fractions, cfg.split_seed, cfg.singer_disjoint, cfg.min_bars)
    splits.apply(rows, mapping)
    io.write_jsonl(path, rows)
    summ = splits.summary(rows, cfg.min_bars)
    io.write_json(os.path.join(cfg.paths.out_dir, "splits.json"), {"seed": cfg.split_seed, "fractions": cfg.split_fractions,
                                                                   "singer_disjoint": cfg.singer_disjoint, "min_bars": cfg.min_bars,
                                                                   "pieces": mapping, "summary": summ})
    return summ
