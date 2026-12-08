"""전체 빌드: 박 세그먼트 → 발화 결속 → 대목 → 양자화 → 프레이즈 → 샘플 → 토큰 → split·누수 점검·리포트."""
from __future__ import annotations

import collections
import os
from types import SimpleNamespace

import numpy as np

from tools.beatgrid import io
from tools.beatgrid.beatclock import BeatClock, OutsideClock
from tools.beatgrid.splits import assign_splits

from . import boundary, sources, tokens
from .align import Ev, bind_utterance
from .grid import Grid, quantize


def _overlaps(a0, a1, spans):
    return any(a0 < e and a1 > s for s, e in spans)


def _jangdan(cfg):
    p = cfg.paths
    need = ("labeler_config", "audio_dir", "corpus")
    if not all(p.get(k) and os.path.exists(p[k]) for k in need):
        return None
    from tools.beatgrid.jangdan import JangdanSources
    ns = SimpleNamespace(paths=SimpleNamespace(labeler_config=p["labeler_config"], audio_dir=p["audio_dir"],
                                               corpus=p["corpus"], jangdan_labels_dir=p.get("jangdan_labels_dir")))
    return JangdanSources(ns)


def collect_runs(ls, utts, clock, cfg, funnel, reasons):
    """박 세그먼트 하나 → 끊김 없는 발화 run 목록. run = [(utt, events, qc)]."""
    seg = ls.seg
    excl = [tuple(x) for x in seg.get("excluded", []) or []]
    tol = cfg.containment_tol_s
    runs, run, prev = [], [], None

    def cut(reason):
        nonlocal run, prev
        if run:
            runs.append(run)
        run, prev = [], None
        if reason:
            reasons[reason] += 1

    for u in utts:
        if u.song_end <= seg["start"] or u.song_start >= seg["end"]:
            continue
        funnel["utt_overlap"] += 1
        if not (u.song_start >= seg["start"] - tol and u.song_end <= seg["end"] + tol):
            cut("straddles_segment")
            continue
        if _overlaps(u.song_start, u.song_end, excl):
            cut("in_excluded_span")
            continue
        funnel["utt_contained"] += 1
        funnel["s_contained"] += u.song_end - u.song_start
        try:
            b0, b1 = clock.to_beat(u.song_start), clock.to_beat(u.song_end)
        except OutsideClock:
            cut("outside_clock")
            continue
        if u.notes is None:
            cut("no_rosvot_notes")
            continue
        if not sources.attach_words(u, cfg.paths["sofa_dir"]):
            cut("no_sofa_alignment")
            continue
        evs, q = bind_utterance(u.words, u.notes, cfg.align, offset=u.song_start, utt=u.item_name)
        if not q["ok"]:
            cut("align_" + q["reasons"][0])
            continue
        if prev is not None:
            pu = prev[0]
            gap_beats = b0 - clock.to_beat(pu.song_end)
            if u.index != pu.index + 1:
                cut("non_consecutive")
            elif u.mode != pu.mode:
                cut("akjo_change")
            elif gap_beats > cfg.boundary.max_gap_beats:
                cut("long_gap")
            elif u.song_start > pu.song_end:
                evs = [Ev("SP", pu.song_end, u.song_start, utt="gap")] + evs
        funnel["utt_used"] += 1
        funnel["s_used"] += u.song_end - u.song_start
        prev = (u, evs, q)
        run.append(prev)
    cut(None)
    return runs


def build(cfg, limit: int | None = None, log=print) -> dict:
    tpb = cfg.ticks_per_beat
    segs = sources.load_label_segments(cfg.label_sources)
    utts = sources.load_utterances(cfg.paths)
    funnel, reasons, qcc = collections.Counter(), collections.Counter(), collections.Counter()
    if cfg.notes_fill_from_midi:
        keys = {ls.key for ls in segs}
        fill = sources.fill_notes_from_midi({k: v for k, v in utts.items() if k in keys}, cfg.paths["rosvot_midi_dir"])
        funnel.update({f"notes_midi_{k}": v for k, v in fill.items()})
    jd = _jangdan(cfg)
    beat_pos = []                      # (실수 박, 박 길이 s) — 음절 onset, tpb 비교용
    samples, passages = [], []
    for si, ls in enumerate(segs[:limit] if limit else segs):
        funnel["segments"] += 1
        funnel["s_segments"] += ls.seg["end"] - ls.seg["start"]
        if ls.key not in utts:
            reasons["track_not_in_corpus"] += 1
            continue
        clock = BeatClock.from_segment(ls.seg, tpb, cfg.dedup_s, cfg.extrapolate_beats)
        grid = Grid(clock)
        funnel["irregular_bars"] += grid.irregular_bars
        for run in collect_runs(ls, utts[ls.key], clock, cfg, funnel, reasons):
            evs = [e for _, es, _ in run for e in es]
            while evs and evs[0].kind != "note":
                evs.pop(0)
            if not evs:
                continue
            q, qq = quantize(evs, clock, cfg.max_onset_shift_ticks, cfg.merge_rest_runs)
            qcc.update(qq)
            while q and q[0].kind != "note":
                q.pop(0)
            if not q:
                continue
            for e in evs:
                if e.first:
                    b = clock.to_beat(e.on)
                    i = min(max(int(b), 0), len(clock.t) - 2)
                    beat_pos.append((b, float(clock.t[i + 1] - clock.t[i])))
            u0 = run[0][0]
            meta = {"cycle": grid.cycle, "akjo": cfg.akjo_names.get(u0.mode, u0.mode), "mode": u0.mode}
            if jd is not None:
                meta["jangdan"] = jd.for_chunk({"uuid": u0.uuid, "song_start": u0.song_start,
                                                "song_end": run[-1][0].song_end, "utterances": []})["name"]
            meta["tempo"] = int(round(np.median([grid.bar_bpm(grid.bar_of_tick(x.tick)) for x in q])
                                      / cfg.tempo_bin_bpm))
            header = tokens.header_tokens(meta, cfg.header_fields)
            phrases = boundary.split_phrases(q, grid, cfg.boundary)
            pid = f"{u0.uuid}_s{ls.seg['id']}_u{u0.index:04d}"
            passages.append({"passage_id": pid, "uuid": u0.uuid, "n_utts": len(run), "n_phrases": len(phrases),
                             "phrase_bars": [boundary.span_bars(p, grid) for p in phrases], **meta})
            for k, group in enumerate(boundary.pack_samples(phrases, grid, cfg.boundary)):
                row = make_sample(pid, k, group, grid, header, meta, u0, run, cfg)
                if row["n_syllables"] < cfg.boundary.sample_min_syllables:
                    reasons["sample_too_few_syllables"] += 1
                    continue
                if cfg.boundary.drop_flagged and row["qc"]["shift_exceeded"]:
                    reasons["sample_flagged"] += 1
                    continue
                samples.append(row)
        if (si + 1) % 50 == 0:
            log(f"  {si + 1}/{len(segs)} segments, {len(samples)} samples")
    return {"samples": samples, "passages": passages, "funnel": dict(funnel), "reasons": dict(reasons),
            "quant_qc": dict(qcc), "beat_pos": beat_pos}


def make_sample(pid, k, group, grid, header, meta, u0, run, cfg):
    toks, extra = tokens.encode(group, grid, header, cfg.tempo_bin_bpm)
    evs = [e for ph in group for e in ph]
    base = grid.bar_start_tick(grid.bar_of_tick(evs[0].tick))
    last = evs[-1]
    end_s = grid.clock.tick_to_sec(last.tick + last.dur)
    utt_names = sorted({e.utt for e in evs if e.utt != "gap"})
    return {
        "sample_id": f"{pid}_k{k:02d}", "passage_id": pid, "uuid": u0.uuid, "song_stem": u0.song_stem,
        "speaker": u0.speaker, **meta,
        "n_bars": toks.count("[Bar]"), "n_phrases": len(group), "n_tokens": len(toks),
        "n_syllables": sum(1 for e in evs if e.first), "n_notes": sum(1 for e in evs if e.kind == "note"),
        "syllables": [e.syl for e in evs if e.first],
        "song_start": round(evs[0].on_s, 4), "song_end": round(end_s, 4),
        "utterances": utt_names,
        "bar_bpm": extra["bar_bpm"],
        "qc": {"shift_exceeded": sum("shift_exceeded" in e.flags for e in evs),
               "max_shift": max(e.shift for e in evs),
               "borrowed": sum("borrowed" in e.flags for e in evs if e.first),
               "irregular_bars": grid.irregular_bars > 0},
        # 검증·시각화용 이벤트: [kind, tick(샘플 첫 마디 기준), dur, syl, pitch, on_s, phrase]
        "events": [[e.kind, e.tick - base, e.dur, e.syl, e.pitch, round(e.on_s, 4), pi]
                   for pi, ph in enumerate(group) for e in ph],
        "tokens": " ".join(toks),
    }


def assign(samples: list[dict], cfg) -> dict:
    base = {}
    bp = cfg.paths.get("base_splits")
    if bp and os.path.exists(bp):
        base = io.read_json(bp).get("pieces", {})
    rows = [{"uuid": s["uuid"], "n_bars": s["n_bars"], "song_start": s["song_start"], "song_end": s["song_end"],
             "speaker": s["speaker"]} for s in samples]
    new = [r for r in rows if r["uuid"] not in base]
    mapping = {u: base[u] for u in {r["uuid"] for r in rows} if u in base}
    if new:
        mapping.update(assign_splits(new, cfg.split_fractions, cfg.split_seed))
    for s in samples:
        s["split"] = mapping[s["uuid"]]
    return {"from_base": sum(1 for u in mapping if u in base), "new": len(mapping) - sum(1 for u in mapping if u in base)}


def leakage(samples: list[dict]) -> dict:
    split_of = collections.defaultdict(set)
    text_split = collections.defaultdict(set)
    tok_split = collections.defaultdict(set)
    stem_split = collections.defaultdict(set)
    for s in samples:
        split_of[s["uuid"]].add(s["split"])
        text_split["".join(s["syllables"])].add(s["split"])
        tok_split[s["tokens"]].add(s["split"])
        stem_split[s["song_stem"].split("-", 3)[-1]].add(s["split"])
    return {
        "uuid_in_multiple_splits": sorted(u for u, v in split_of.items() if len(v) > 1),
        "identical_tokens_across_splits": sum(1 for v in tok_split.values() if len(v) > 1),
        "identical_lyrics_across_splits": sum(1 for v in text_split.values() if len(v) > 1),
        "identical_lyrics_examples": [t for t, v in text_split.items() if len(v) > 1][:10],
        "same_title_across_splits": sorted(t for t, v in stem_split.items() if len(v) > 1),
    }
