"""python -m tools.remitok <build|inspect|check> [--config tools/remitok/config.yaml]"""
from __future__ import annotations

import argparse
import collections
import os
import sys

import numpy as np

from tools.beatgrid import io

from . import build as buildmod
from . import tokens
from .config import load_config

DEFAULT_CONFIG = os.path.join(os.path.dirname(__file__), "config.yaml")


def _pct(xs, qs=(5, 25, 50, 75, 95)):
    if not len(xs):
        return {}
    return {f"p{q}": round(float(np.percentile(xs, q)), 3) for q in qs}


def _hist(xs, edges):
    h, _ = np.histogram(xs, bins=edges)
    return {"edges": [float(e) for e in edges], "counts": [int(c) for c in h]}


def report(res, cfg) -> dict:
    S = res["samples"]
    f = res["funnel"]
    tpb = cfg.ticks_per_beat
    b = np.array([x[0] for x in res["beat_pos"]])
    bd = np.array([x[1] for x in res["beat_pos"]])
    qerr = {}
    for p in (4, 6, 8, 12):
        e = np.abs(b - np.round(b * p) / p)
        qerr[p] = {"mean_beats": round(float(e.mean()), 4), "mean_ms": round(float((e * bd).mean() * 1000), 1),
                   "p95_ms": round(float(np.percentile(e * bd, 95) * 1000), 1)}
    rests_ticks = collections.Counter()
    rest_block_beats, phrase_bars, phrase_syl = [], [], []
    for s in S:
        ev = s["events"]
        i = 0
        while i < len(ev):
            if ev[i][0] != "note":
                j = i
                while j < len(ev) and ev[j][0] != "note":
                    rests_ticks[ev[j][0]] += ev[j][2]
                    j += 1
                rest_block_beats.append(sum(x[2] for x in ev[i:j]) / tpb)
                i = j
            else:
                i += 1
        for pi in range(s["n_phrases"]):
            pe = [x for x in ev if x[6] == pi]
            phrase_syl.append(sum(1 for x in pe if x[0] == "note" and x[3]))
            span = pe[-1][1] + pe[-1][2] - pe[0][1]
            phrase_bars.append(span / (s["cycle"] * tpb))
    vocab = collections.Counter(t for s in S for t in s["tokens"].split(" "))
    fam = collections.Counter()
    for t, c in vocab.items():
        key = t.split("=")[0].split(":")[0] + "]" if ("=" in t or ":" in t) else t
        fam[key] += 1
    by_split = collections.defaultdict(lambda: collections.Counter())
    for s in S:
        d = by_split[s["split"]]
        d["samples"] += 1
        d["sec"] += s["song_end"] - s["song_start"]
        d["tokens"] += s["n_tokens"]
        d["pieces_set"] = 0
    pieces = collections.defaultdict(set)
    for s in S:
        pieces[s["split"]].add(s["uuid"])
    splits = {k: {"samples": v["samples"], "hours": round(v["sec"] / 3600, 3), "tokens": v["tokens"],
                  "pieces": len(pieces[k])} for k, v in sorted(by_split.items())}
    dec_bad = 0
    dec_ev = 0
    irregular = 0
    for s in S:
        d = tokens.decode(s["tokens"].split(" "), tpb)
        c = tokens.consistency(d)
        dec_ev += c["n_events"]
        if c["n_gap_mismatch"]:
            dec_bad += 1
            irregular += bool(s["qc"]["irregular_bars"])
        exp = [(x[0], x[1], x[2], x[3], x[4]) for x in s["events"]]
        got = [(e["kind"], e["tick"], e["dur"], e["syl"] if e["first"] else None, e.get("pitch")) for e in d["events"]]
        if exp != got and not s["qc"]["irregular_bars"]:
            raise AssertionError(f"역변환 불일치: {s['sample_id']}")
    return {
        "config": {"ticks_per_beat": tpb, "header_fields": cfg.header_fields, "tempo_bin_bpm": cfg.tempo_bin_bpm,
                   "align": vars(cfg.align), "boundary": vars(cfg.boundary),
                   "max_onset_shift_ticks": cfg.max_onset_shift_ticks},
        "funnel": {**{k: v for k, v in f.items() if not k.startswith("s_")},
                   **{k.replace("s_", "hours_", 1): round(v / 3600, 3) for k, v in f.items() if k.startswith("s_")},
                   "passages": len(res["passages"]), "samples": len(S),
                   "hours_samples": round(sum(s["song_end"] - s["song_start"] for s in S) / 3600, 3)},
        "cut_reasons": dict(sorted(res["reasons"].items(), key=lambda kv: -kv[1])),
        "quant_qc": res["quant_qc"],
        "quant_error_by_tpb": qerr,
        "samples": {"bars": _pct([s["n_bars"] for s in S]), "tokens": _pct([s["n_tokens"] for s in S]),
                    "syllables": _pct([s["n_syllables"] for s in S]), "phrases": _pct([s["n_phrases"] for s in S]),
                    "notes_per_syllable": round(sum(s["n_notes"] for s in S) / max(1, sum(s["n_syllables"] for s in S)), 3),
                    "flagged_shift": sum(1 for s in S if s["qc"]["shift_exceeded"]),
                    "bars_hist": _hist([s["n_bars"] for s in S], np.arange(0.5, 12.5, 1)),
                    "tokens_hist": _hist([s["n_tokens"] for s in S], np.arange(0, 1601, 100))},
        "phrases": {"bars": _pct(phrase_bars), "syllables": _pct(phrase_syl), "n": len(phrase_bars),
                    "bars_hist": _hist(phrase_bars, np.arange(0, 4.51, 0.25))},
        "rests": {"ticks_by_kind": dict(rests_ticks), "block_beats": _pct(rest_block_beats),
                  "block_beats_hist": _hist(rest_block_beats, np.arange(0, 6.51, 0.25))},
        "akjo": dict(collections.Counter(s["akjo"] for s in S)),
        "jangdan": dict(collections.Counter(str(s.get("jangdan")) for s in S)),
        "cycle": dict(collections.Counter(str(s["cycle"]) for s in S)),
        "tempo_bins": dict(sorted(collections.Counter(int(round(np.median(s["bar_bpm"]) / cfg.tempo_bin_bpm))
                                                      for s in S if s["bar_bpm"]).items())),
        "vocab_size": len(vocab), "vocab_families": dict(fam.most_common()),
        "splits": splits,
        "decode_check": {"samples": len(S), "events": dec_ev, "samples_with_gap_mismatch": dec_bad,
                         "of_which_irregular_bars": irregular},
    }


def cmd_build(cfg, args) -> int:
    res = buildmod.build(cfg, limit=args.limit)
    S = res["samples"]
    split_info = buildmod.assign(S, cfg)
    leak = buildmod.leakage(S)
    rep = report(res, cfg)
    rep["split_source"] = split_info
    rep["leakage"] = leak
    out = cfg.out_dir
    io.write_jsonl(os.path.join(out, "samples.jsonl"), S)
    io.write_jsonl(os.path.join(out, "passages.jsonl"), res["passages"])
    for sp in sorted({s["split"] for s in S}):
        rows = [s for s in S if s["split"] == sp]
        os.makedirs(os.path.join(out, "tokens"), exist_ok=True)
        with open(os.path.join(out, "tokens", f"{sp}.txt"), "w", encoding="utf-8") as fp:
            for s in rows:
                fp.write(s["tokens"] + "\n")
    vocab = collections.Counter(t for s in S for t in s["tokens"].split(" "))
    io.write_json(os.path.join(out, "vocab.json"), dict(vocab.most_common()))
    io.write_json(os.path.join(out, "report.json"), rep)
    print(f"samples {len(S)}  passages {len(res['passages'])}  vocab {len(vocab)}  -> {out}")
    print("funnel", rep["funnel"])
    print("splits", rep["splits"])
    print("leakage", {k: (v if not isinstance(v, list) else len(v)) for k, v in leak.items()})
    if leak["uuid_in_multiple_splits"]:
        print("ERROR: 곡이 split을 넘었습니다", file=sys.stderr)
        return 1
    return 0


def cmd_inspect(cfg, args) -> int:
    for s in io.iter_jsonl(os.path.join(cfg.out_dir, "samples.jsonl")):
        if s["sample_id"] == args.sample or (args.sample is None):
            toks = s["tokens"].split(" ")
            print(s["sample_id"], s["song_stem"], f"{s['song_start']:.2f}-{s['song_end']:.2f}s", s["split"])
            line = []
            for t in toks:
                if t in ("[Phrase]", "[Bar]") or t.startswith("[Syl:") or t in ("[AP]", "[SP]"):
                    if line:
                        print("  " + " ".join(line))
                    line = []
                line.append(t)
            print("  " + " ".join(line))
            return 0
    print("not found", file=sys.stderr)
    return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.remitok")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--limit", type=int, default=None, help="앞 N개 박 세그먼트만(스모크)")
    i = sub.add_parser("inspect")
    i.add_argument("--sample", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    return {"build": cmd_build, "inspect": cmd_inspect}[args.cmd](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
