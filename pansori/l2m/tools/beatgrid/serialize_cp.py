"""Compound-word 토큰(계획 §5, 2순위). 이벤트 1개 = [SYL, DEG, OCT, POS, DUR] id 묶음, 청크 메타는 별도.

DUR은 1..48 tick 직접, 넘침은 DUR_60/72/96/MAX bin(대표값 = 데이터에서 그 bin에 든 길이의 중앙값, cp_vocab.json에 저장).
decode_tokens는 serialize_tuples.parse_tuples와 같은 형태를 돌려주므로 tuples_to_events/tuples_match_events를 그대로 쓴다.
"""
from __future__ import annotations

import os
import statistics

from . import io, pitch
from .serialize_tuples import select_rows

SPECIAL = ("PAD", "BOS", "EOS")
DUR_DIRECT = 48
DUR_BINS = (("DUR_60", 49, 60), ("DUR_72", 61, 72), ("DUR_96", 73, 96), ("DUR_MAX", 97, 10 ** 9))


def _family(tokens) -> dict:
    return {t: i for i, t in enumerate(list(SPECIAL) + list(tokens))}


def dur_token(dur: int) -> str:
    if dur <= DUR_DIRECT:
        return f"DUR_{dur}"
    for name, lo, hi in DUR_BINS:
        if lo <= dur <= hi:
            return name
    return "DUR_MAX"


def build_vocab(rows, tpb: int = 12) -> dict:
    syls = sorted({e["syl"] for r in rows for e in r["events"] if e["k"] == "n" and not e["cont"]})
    overflow: dict[str, list[int]] = {name: [] for name, _, _ in DUR_BINS}
    for r in rows:
        for e in r["events"]:
            if e["dur"] > DUR_DIRECT:
                overflow[dur_token(e["dur"])].append(e["dur"])
    reps = {name: int(round(statistics.median(v))) if v else hi if hi < 10 ** 9 else 120
            for (name, lo, hi), v in zip(DUR_BINS, (overflow[n] for n, _, _ in DUR_BINS))}
    return {"ticks_per_beat": tpb,
            "SYL": _family(syls + ["-", "_", "UNK"]),
            "DEG": _family([str(i) for i in range(12)] + ["R"]),
            "OCT": _family([str(i) for i in range(-1, 3)] + ["R"]),
            "POS": _family([str(i) for i in range(tpb)]),
            "DUR": _family([f"DUR_{i}" for i in range(1, DUR_DIRECT + 1)] + [n for n, _, _ in DUR_BINS]),
            "dur_representatives": reps}


def meta_tokens(row: dict) -> dict:
    return {"MODE": f"MODE_{row['mode']}", "MODE2": f"MODE2_{row['mode_binary']}", "TONIC": f"TONIC_{row['tonic']['midi']}",
            "TEMPO": f"TEMPO_{int(row['tempo_bpm'] // 8 * 8)}", "JANGDAN": f"JANGDAN_{row['jangdan']['name'] or 'NONE'}"}


def encode_chunk(row: dict, vocab: dict) -> dict:
    toks = []
    for e in row["events"]:
        if e["k"] == "r":
            syl, deg, octv = "_", "R", "R"
        else:
            rel = pitch.clamp_rel(e["rel"])
            syl, deg, octv = ("-" if e["cont"] else e["syl"]), str(rel % 12), str(rel // 12)
        toks.append([vocab["SYL"].get(syl, vocab["SYL"]["UNK"]), vocab["DEG"][deg], vocab["OCT"][octv], vocab["POS"][str(e["pos"])],
                     vocab["DUR"][dur_token(e["dur"])]])
    return {"chunk_id": row["chunk_id"], "split": row["split"], "n_bars": row["n_bars"], "meta": meta_tokens(row),
            "lyrics": row["lyrics"], "tokens": toks}


def decode_tokens(tokens, vocab: dict) -> list[dict]:
    inv = {fam: {i: t for t, i in vocab[fam].items()} for fam in ("SYL", "DEG", "OCT", "POS", "DUR")}
    reps = vocab["dur_representatives"]
    out = []
    for s, d, o, p, du in tokens:
        syl, deg, octv, pos, dur = inv["SYL"][s], inv["DEG"][d], inv["OCT"][o], inv["POS"][p], inv["DUR"][du]
        if syl in SPECIAL:
            continue
        dur_v = reps[dur] if dur in reps else int(dur[4:])
        if syl == "_":
            out.append({"k": "r", "syl": "_", "cont": False, "deg": None, "oct": None, "pos": int(pos), "dur": dur_v})
        else:
            out.append({"k": "n", "syl": syl, "cont": syl == "-", "deg": int(deg), "oct": int(octv), "pos": int(pos), "dur": dur_v})
    return out


def write_split_files(rows, out_dir: str, min_bars: int = 1, qc: str = "none") -> dict:
    os.makedirs(out_dir, exist_ok=True)
    selected = list(select_rows(rows, min_bars, qc))
    vocab = build_vocab(rows, (rows[0]["ticks_per_beat"] if rows else 12))     # 어휘는 필터와 무관하게 전체에서
    io.write_json(os.path.join(out_dir, "cp_vocab.json"), vocab)
    by_split: dict[str, list[dict]] = {}
    for r in selected:
        by_split.setdefault(r["split"] or "unsplit", []).append(encode_chunk(r, vocab))
    counts = {}
    for split in sorted(set(list(by_split) + ["train", "val", "test"])):
        io.write_jsonl(os.path.join(out_dir, f"{split}.jsonl"), by_split.get(split, []))
        counts[split] = len(by_split.get(split, []))
    counts["vocab"] = {k: len(v) for k, v in vocab.items() if isinstance(v, dict) and k != "dur_representatives"}
    return counts
