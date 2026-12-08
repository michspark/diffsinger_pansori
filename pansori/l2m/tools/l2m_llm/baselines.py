"""기준선(계획 §7): 같은 조 무작위 청크 / 검색 청크를 음절 수와 길이에 맞춰 다시 끼운다. 후보는 train에서만."""
from __future__ import annotations

import os
import random
import time

from tools.beatgrid import io

from .config import Config


def _copy(e: dict) -> dict:
    return dict(e)


def refit_events(src_events, lyrics, target_ticks: int) -> list[dict]:
    n = len(lyrics)
    seq = [_copy(e) for e in src_events]
    # 1) 음절 머리가 N개 될 때까지 반복(반복본 앞의 쉼은 뺀다)
    def n_heads(s): return sum(1 for e in s if e["k"] == "n" and not e["cont"])
    base = [_copy(e) for e in src_events]
    guard = 0
    while n_heads(seq) < n and guard < 1000:
        extra = [_copy(e) for e in base]
        while extra and extra[0]["k"] == "r":
            extra.pop(0)
        if not extra or n_heads(extra) == 0:
            break
        seq.extend(extra); guard += 1
    # 2) (N+1)번째 머리 앞에서 자른다
    out, hi = [], 0
    for e in seq:
        if e["k"] == "n" and not e["cont"]:
            if hi == n:
                break
            hi += 1
        out.append(e)
    # 쉼 뒤 "-"가 오면 머리로 승격(원본에는 없지만 반복 경계에서 생길 수 있음)
    for a, b in zip(out, out[1:]):
        if a["k"] == "r" and b["k"] == "n" and b["cont"]:
            b["cont"] = False
    # 3) 머리 재명명
    hi = 0
    cur = None
    for e in out:
        if e["k"] == "n":
            if not e["cont"]:
                cur = lyrics[hi]; hi += 1
            e["syl"] = cur if not e["cont"] else "-"
    # 머리가 N보다 적으면(원본이 비정상) 남은 음절을 1 tick 음표로 덧붙인다
    while hi < n:
        out.append({"k": "n", "syl": lyrics[hi], "cont": False, "deg": 0, "oct": 0, "rel": 0, "pos": 0, "on": 0, "dur": 1}); hi += 1
    # 4) 길이를 정확히 T로: 길이는 보존한다. 모자라면 끝에 쉼을 붙이고(이웃 쉼과 합침), 넘칠 때만 비례 축소한다.
    total = sum(e["dur"] for e in out)
    if total <= target_ticks:
        pad = target_ticks - total
        if pad > 0:
            if out and out[-1]["k"] == "r":
                out[-1]["dur"] += pad
            else:
                out.append({"k": "r", "syl": "_", "cont": False, "deg": None, "oct": None, "pos": 0, "on": 0, "dur": pad})
        on = 0
        for e in out:
            e["on"] = on; e["pos"] = on % 12; on += int(e["dur"])
        return out
    if len(out) > target_ticks:
        out = _collapse_to(out, target_ticks)
        total = sum(e["dur"] for e in out)
    scaled = [max(1, int(round(e["dur"] * target_ticks / total))) for e in out]
    diff = target_ticks - sum(scaled)
    order = sorted(range(len(out)), key=lambda i: -out[i]["dur"])
    k = 0
    while diff != 0 and order:
        i = order[k % len(order)]
        if diff > 0:
            scaled[i] += 1; diff -= 1
        elif scaled[i] > 1:
            scaled[i] -= 1; diff += 1
        k += 1
        if k > 10000:
            break
    on = 0
    for e, d in zip(out, scaled):
        e["dur"] = int(d); e["on"] = on; e["pos"] = on % 12; on += int(d)
    return out


def _collapse_to(out, target_ticks):
    """이벤트 수가 tick보다 많을 때: 머리 음표만 남기고 cont·쉼을 앞 이벤트에 흡수."""
    keep = []
    for e in out:
        if e["k"] == "n" and not e["cont"]:
            keep.append(e)
        elif keep:
            keep[-1]["dur"] += e["dur"]
        else:
            keep.append(e)
    # 그래도 많으면 앞쉼을 첫 음표에 흡수한다(머리 음표는 N ≤ T 개라 남는다)
    while len(keep) > target_ticks and len(keep) > 1 and keep[0]["k"] == "r":
        keep[1]["dur"] += keep[0]["dur"]; keep.pop(0)
    return keep[:target_ticks] if len(keep) > target_ticks else keep


def random_same_mode(train_rows, mode_binary: str, rng: random.Random) -> dict:
    pool = [r for r in train_rows if r["meta"]["mode_binary"] == mode_binary] or list(train_rows)
    return rng.choice(pool)


def retrieval(train_rows, mode_binary: str, jangdan, n_syl: int, tempo: float) -> dict:
    pool = [r for r in train_rows if r["meta"]["mode_binary"] == mode_binary] or list(train_rows)
    if jangdan:
        same = [r for r in pool if r["meta"]["jangdan"]["name"] == jangdan]
        if same:
            pool = same
    def syls(r): return r["meta"].get("n_syllables", len(r["lyrics_list"]))
    return min(pool, key=lambda r: (abs(syls(r) - n_syl), abs(float(r["meta"]["tempo_bpm"]) - float(tempo)), r["chunk_id"]))


def retrieval_len(train_rows, mode_binary: str, jangdan, n_syl: int, n_ticks: int, tempo: float) -> dict:
    """retrieval + 길이(Σtick)가 가까운 후보 우선: 음절 수 → |Σtick − T| → 템포."""
    pool = [r for r in train_rows if r["meta"]["mode_binary"] == mode_binary] or list(train_rows)
    if jangdan:
        same = [r for r in pool if r["meta"]["jangdan"]["name"] == jangdan]
        if same:
            pool = same
    def syls(r): return r["meta"].get("n_syllables", len(r["lyrics_list"]))
    return min(pool, key=lambda r: (abs(syls(r) - n_syl), abs(int(r["meta"]["n_ticks"]) - int(n_ticks)),
                                    abs(float(r["meta"]["tempo_bpm"]) - float(tempo)), r["chunk_id"]))


def run_baselines(cfg: Config, train_rows, test_rows, split: str = "test", seed: int = 0) -> dict:
    from . import textfmt
    rng = random.Random(seed)
    outputs = {}
    for system in ("random_same_mode", "retrieval"):
        rows = []
        for row in test_rows:
            m = row["meta"]
            t0 = time.time()
            if system == "random_same_mode":
                src = random_same_mode(train_rows, m["mode_binary"], rng)
            else:
                src = retrieval_len(train_rows, m["mode_binary"], m["jangdan"]["name"], len(row["lyrics_list"]), m["n_ticks"], m["tempo_bpm"])
            events = refit_events(src["meta"]["events"], row["lyrics_list"], m["n_ticks"])
            chk = textfmt.parse_generation(_events_text(events), row["lyrics_list"], m["n_ticks"])
            rows.append({"chunk_id": row["chunk_id"], "system": system, "split": split, "header_used": row["header"],
                         "lyrics": row["lyrics"], "target_ticks": m["n_ticks"], "requested_mode": m["mode_binary"],
                         "orig_mode": m["mode_binary"], "n_bars": row["n_bars"], "source_chunk": src["chunk_id"],
                         "text": _events_text(events), "events": chk["events"], "n_ticks": chk["n_ticks"], "n_tuples": chk["n_tuples"],
                         "ok": chk["ok"], "parse_ok": chk["parse_ok"], "align_ok": chk["align_ok"], "len_ok": chk["len_ok"],
                         "truncated": False, "seed": seed, "greedy": True, "elapsed_s": round(time.time() - t0, 4)})
        path = os.path.join(cfg.paths.out_dir, "gen", system, f"{split}.jsonl")
        io.write_jsonl(path, rows)
        outputs[system] = {"path": path, "ok": sum(r["ok"] for r in rows), "n": len(rows)}
    return outputs


def _events_text(events) -> str:
    from tools.beatgrid.pitch import clamp_rel
    parts = []
    for e in events:
        if e["k"] == "r":
            parts.append(f"(_,R,R,{e['on'] % 12},{e['dur']})")
        else:
            rel = clamp_rel(int(e["rel"]))
            parts.append(f"({'-' if e['cont'] else e['syl']},{rel % 12},{rel // 12},{e['on'] % 12},{e['dur']})")
    return " " + " ".join(parts)
