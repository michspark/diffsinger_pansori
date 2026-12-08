"""생성 행 → GT 박 시계(beat_times)·청으로 청크 행을 조립해 DiffSinger 악보로; GT와 나란히 보는 inspect."""
from __future__ import annotations

import os

from tools.beatgrid import export_ds, io
from tools.beatgrid.pitch import clamp_rel, note_name

from .config import Config


def gen_to_chunk_row(gen: dict, meta: dict) -> dict:
    events = []
    for e in gen["events"]:
        d = {"k": e["k"], "on": e["on"], "dur": e["dur"], "pos": e["on"] % meta["ticks_per_beat"]}
        if e["k"] == "n":
            rel = clamp_rel(int(e["rel"]))
            d.update(syl=e["syl"], cont=e["cont"], rel=rel, midi=meta["tonic"]["midi"] + rel)
        events.append(d)
    n_ticks = sum(e["dur"] for e in events)
    return {"chunk_id": gen["chunk_id"], "song_stem": meta.get("song_stem", ""), "speaker": meta.get("speaker", "unknown"),
            "mode": gen.get("requested_mode", meta["mode_binary"]), "tonic": meta["tonic"], "tempo_bpm": meta["tempo_bpm"],
            "jangdan": meta["jangdan"], "ticks_per_beat": meta["ticks_per_beat"], "tick0_abs": meta["tick0_abs"], "n_ticks": n_ticks,
            "beat_times": meta["beat_times"], "beat_times_first_index": meta["beat_times_first_index"],
            "song_start": meta["song_start"], "song_end": export_ds.tick_to_sec(meta, meta["tick0_abs"] + n_ticks), "events": events}


def score_text(row: dict) -> str:
    return export_ds.score_text(row)


def write_scores(cfg: Config, system: str, split: str = "test") -> int:
    from . import data as datamod
    meta = datamod.load_chunk_meta(cfg)
    gen_rows = io.read_jsonl(os.path.join(cfg.paths.out_dir, "gen", system, f"{split}.jsonl"))
    d = os.path.join(cfg.paths.out_dir, "gen", system, "scores", split); os.makedirs(d, exist_ok=True)
    n = 0
    for g in gen_rows:
        with open(os.path.join(d, f"{g['chunk_id']}.txt"), "w", encoding="utf-8") as fp:
            fp.write(score_text(gen_to_chunk_row(g, meta[g["chunk_id"]])))
        n += 1
    return n


def _by_syllable(events, tonic_midi):
    out, cur = [], None
    for e in events:
        if e["k"] == "r":
            out.append(["_", f"rest×{e['dur']}"]); cur = None
        elif not e["cont"]:
            cur = [e["syl"], f"{note_name(tonic_midi + clamp_rel(int(e['rel'])))}×{e['dur']}"]; out.append(cur)
        else:
            cur[1] += f" {note_name(tonic_midi + clamp_rel(int(e['rel'])))}×{e['dur']}"
    return out


def inspect_text(row: dict, gen: dict) -> str:
    m = row["meta"]
    tm = m["tonic"]["midi"]
    gt_s = _by_syllable([{"k": e["k"], "syl": e.get("syl"), "cont": e.get("cont", False), "rel": e.get("rel", 0), "dur": e["dur"]} for e in m["events"]], tm)
    gn_s = _by_syllable(gen["events"], tm)
    lines = [f"{row['chunk_id']}  {m.get('song_stem', '')}  {m['mode_binary']} → requested {gen.get('requested_mode')}  tonic {m['tonic']['name']}  "
             f"tempo {m['tempo_bpm']:.0f}  T={m['n_ticks']}  gen ok={gen.get('ok')}",
             f"{'GT':<40} | gen"]
    for i in range(max(len(gt_s), len(gn_s))):
        a = " ".join(gt_s[i]) if i < len(gt_s) else ""
        b = " ".join(gn_s[i]) if i < len(gn_s) else ""
        lines.append(f"{a:<40} | {b}")
    gt_row = {**m, "chunk_id": row["chunk_id"], "mode": m["mode_binary"], "song_stem": m.get("song_stem", ""), "speaker": m.get("speaker", "unknown"),
              "events": [{**e, "midi": e.get("midi", tm + e.get("rel", 0))} for e in m["events"]]}
    lines += ["", "[score GT]", export_ds.score_text(gt_row), "[score gen]", score_text(gen_to_chunk_row(gen, m))]
    return "\n".join(lines)
