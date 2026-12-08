"""LLM 튜플 텍스트(계획 §5, 1순위). 한 청크 = header / lyrics / target 세 줄.

튜플 (syl, deg, oct, pos, dur): syl은 음절 | '-'(멜리스마 이어짐) | '_'(쉼, 음높이 자리는 R,R). pos는 박 내 위치(0..tpb-1),
길이 누적으로 복원 가능한 중복 정보라 emit_pos=False로 뺄 수 있다. parse_tuples가 정확한 역변환.
"""
from __future__ import annotations

import os
import re

from . import io, pitch

TUPLE_RE = re.compile(r"\(([^,()]*),([^,()]*),([^,()]*),(\d+)(?:,(\d+))?\)")


def select_rows(rows, min_bars: int = 1, qc: str = "none"):
    for r in rows:
        if r["n_bars"] < min_bars:
            continue
        if qc == "strict" and not r["qc"]["all_pass"]:
            continue
        if qc == "relaxed" and not r["qc"]["all_relaxed"]:
            continue
        yield r


def header(row: dict) -> str:
    j = row["jangdan"]["name"] or "none"
    return (f"<mode={row['mode']}> <mode2={row['mode_binary']}> <tonic={row['tonic']['name']}> "
            f"<tempo={int(round(row['tempo_bpm']))}> <jangdan={j}> <tpb={row['ticks_per_beat']}>")


def event_tuple(e: dict, emit_pos: bool = True) -> str:
    if e["k"] == "r":
        syl, deg, octv = "_", "R", "R"
    else:
        rel = pitch.clamp_rel(e["rel"])
        syl, deg, octv = ("-" if e["cont"] else e["syl"]), rel % 12, rel // 12
    fields = [syl, deg, octv] + ([e["pos"]] if emit_pos else []) + [e["dur"]]
    return "(" + ",".join(str(f) for f in fields) + ")"


def serialize_chunk(row: dict, emit_pos: bool = True) -> dict:
    out = {"chunk_id": row["chunk_id"], "split": row["split"], "n_bars": row["n_bars"],
           "header": header(row), "lyrics": " ".join(row["lyrics"]),
           "target": " ".join(event_tuple(e, emit_pos) for e in row["events"])}
    if row.get("aug"):
        out["aug"] = True
    return out


def parse_tuples(text: str) -> list[dict]:
    out = []
    for m in TUPLE_RE.finditer(text):
        syl, deg, octv, a, b = m.groups()
        pos, dur = (int(a), int(b)) if b is not None else (None, int(a))
        if syl == "_":
            out.append({"k": "r", "syl": "_", "cont": False, "deg": None, "oct": None, "pos": pos, "dur": dur})
        else:
            out.append({"k": "n", "syl": syl, "cont": syl == "-", "deg": int(deg), "oct": int(octv), "pos": pos, "dur": dur})
    return out


def tuples_to_events(parsed: list[dict], tpb: int = 12) -> list[dict]:
    """길이 누적으로 on을 복원. pos는 체크섬으로만 쓴다."""
    out, cur = [], 0
    for p in parsed:
        e = dict(p, on=cur)
        if p["k"] == "n":
            e["rel"] = p["deg"] + 12 * p["oct"]
        out.append(e)
        cur += p["dur"]
    return out


def tuples_match_events(parsed: list[dict], row: dict) -> dict:
    """파싱 결과가 row.events와 같은지. 반환: {"n": 비교한 수, "pos_mismatch": pos가 다른 수}; 내용이 다르면 ValueError."""
    ev = row["events"]
    if len(parsed) != len(ev):
        raise ValueError(f"{row['chunk_id']}: 이벤트 수 {len(parsed)} ≠ {len(ev)}")
    mism = 0
    for p, e in zip(parsed, ev):
        if p["k"] != e["k"] or p["dur"] != e["dur"]:
            raise ValueError(f"{row['chunk_id']}: {p} ≠ {e}")
        if e["k"] == "n":
            rel = pitch.clamp_rel(e["rel"])
            want_syl = "-" if e["cont"] else e["syl"]
            if (p["syl"], p["deg"], p["oct"]) != (want_syl, rel % 12, rel // 12):
                raise ValueError(f"{row['chunk_id']}: {p} ≠ {e}")
        if p["pos"] is not None and p["pos"] != e["pos"]:
            mism += 1
    return {"n": len(ev), "pos_mismatch": mism}


def write_split_files(rows, out_dir: str, min_bars: int = 1, qc: str = "none", emit_pos: bool = True,
                      aug_splits=("train",)) -> dict:
    """aug(sliding window) 청크는 aug_splits에만 쓴다(val·test는 겹치는 창 없이 v1과 같게)."""
    os.makedirs(out_dir, exist_ok=True)
    by_split: dict[str, list[dict]] = {}
    for r in select_rows(rows, min_bars, qc):
        if r.get("aug") and r["split"] not in aug_splits:
            continue
        by_split.setdefault(r["split"] or "unsplit", []).append(serialize_chunk(r, emit_pos))
    counts = {}
    for split in sorted(set(list(by_split) + ["train", "val", "test"])):
        items = by_split.get(split, [])
        io.write_jsonl(os.path.join(out_dir, f"{split}.jsonl"), items)
        with open(os.path.join(out_dir, f"{split}.txt"), "w", encoding="utf-8") as fp:
            for it in items:
                fp.write(f"# {it['chunk_id']}\n{it['header']}\n{it['lyrics']}\n{it['target']}\n\n")
        counts[split] = len(items)
    return counts
