"""평가 지표(계획 §6). 입력은 tuples_to_events 형태의 이벤트 목록(k, syl, cont, rel, on, dur). numpy 순수 함수."""
from __future__ import annotations

import numpy as np

from tools.beatgrid.pitch import clamp_rel

REL_MIN, REL_MAX = -12, 24
DUR_BINS = 48          # 1..48 + 넘침
DA_BINS = 8            # 1..8 + 넘침


def overlap(p, q) -> float:
    p = np.asarray(p, dtype=float); q = np.asarray(q, dtype=float)
    if p.sum() <= 0 or q.sum() <= 0:
        return 0.0
    return float(np.minimum(p / p.sum(), q / q.sum()).sum())


def notes(events):
    return [e for e in events if e["k"] == "n"]


def heads(events):
    return [e for e in events if e["k"] == "n" and not e["cont"]]


def _rel(e) -> int:
    return clamp_rel(int(e["rel"]))


def rel_hist(events) -> np.ndarray:
    h = np.zeros(REL_MAX - REL_MIN + 1)
    for e in notes(events):
        h[_rel(e) - REL_MIN] += e["dur"]
    return h


def degree_hist12(events) -> np.ndarray:
    h = np.zeros(12)
    for e in notes(events):
        h[_rel(e) % 12] += e["dur"]
    return h


def _capped_hist(values, n_bins) -> np.ndarray:
    h = np.zeros(n_bins + 1)
    for v in values:
        h[min(max(int(v), 1), n_bins + 1) - 1] += 1
    return h


def dur_hist(events) -> np.ndarray:
    return _capped_hist([e["dur"] for e in notes(events)], DUR_BINS)


def ioi_hist(events) -> np.ndarray:
    ons = [e["on"] for e in notes(events)]
    return _capped_hist([b - a for a, b in zip(ons, ons[1:])], DUR_BINS)


def da_hist(events) -> np.ndarray:
    counts, cur = [], 0
    for e in events:
        if e["k"] != "n":
            continue
        if not e["cont"]:
            if cur:
                counts.append(cur)
            cur = 1
        else:
            cur += 1
    if cur:
        counts.append(cur)
    return _capped_hist(counts, DA_BINS)


def pos_hist(events, tpb: int = 12) -> np.ndarray:
    h = np.zeros(tpb)
    for e in heads(events):
        h[e["on"] % tpb] += 1
    return h


def pd(gen, gt): return overlap(rel_hist(gen), rel_hist(gt))
def pd12(gen, gt): return overlap(degree_hist12(gen), degree_hist12(gt))
def dd(gen, gt): return overlap(dur_hist(gen), dur_hist(gt))
def ioi(gen, gt): return overlap(ioi_hist(gen), ioi_hist(gt))
def da(gen, gt): return overlap(da_hist(gen), da_hist(gt))
def pos_sim(gen, gt): return overlap(pos_hist(gen), pos_hist(gt))


def pitch_series(events) -> np.ndarray:
    """tick마다 rel. 쉼은 직전 음을 유지, 앞쉼은 첫 음을 쓴다."""
    ns = notes(events)
    if not ns:
        return np.zeros(0)
    cur = _rel(ns[0])
    out = []
    for e in events:
        if e["k"] == "n":
            cur = _rel(e)
        out.extend([cur] * int(e["dur"]))
    return np.asarray(out, dtype=float)


def dtw(a: np.ndarray, b: np.ndarray) -> float:
    """|a_i − b_j| 비용의 DTW 총합. O(n·m), 행마다 벡터화."""
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return float("inf") if n != m else 0.0
    cost = np.abs(a[:, None] - b[None, :])
    D = np.full((n + 1, m + 1), np.inf); D[0, 0] = 0.0
    for i in range(1, n + 1):
        prev = D[i - 1]
        row = D[i]
        diag = prev[:-1]; up = prev[1:]
        best = np.minimum(diag, up)
        c = cost[i - 1]
        # 왼쪽 의존(D[i, j-1])은 순차적으로
        acc = np.inf
        for j in range(m):
            acc = c[j] + min(best[j], acc)
            row[j + 1] = acc
    return float(D[n, m])


def md(gen, gt) -> float:
    a, b = pitch_series(gen), pitch_series(gt)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    a = a - a.mean(); b = b - b.mean()
    return dtw(a, b) / max(len(a), len(b))


def rule_metrics(events, lyrics, target_ticks: int, tpb: int = 12) -> dict:
    ns, hs = notes(events), heads(events)
    total = sum(e["dur"] for e in events)
    rests = [e for e in events if e["k"] == "r"]
    rest_ticks = sum(e["dur"] for e in rests)
    rels = [_rel(e) for e in ns]
    last_note_end = max((e["on"] + e["dur"] for e in ns), default=0)
    tail = sum(e["dur"] for e in events if e["k"] == "r" and e["on"] >= last_note_end)
    return {"parse_ok": int(bool(events)),
            "tail_frac": tail / max(total, 1),
            "align_acc": int([e["syl"] for e in hs] == list(lyrics)),
            "len_err": abs(total - target_ticks) / max(target_ticks, 1),
            "len_exact": int(total == target_ticks),
            "rest_frac": rest_ticks / max(total, 1),
            "rest_at_beat": (sum(1 for e in rests if e["on"] % tpb == 0) / len(rests)) if rests else 0.0,
            "range": (max(rels) - min(rels)) if rels else 0,
            "melisma_rate": (sum(1 for e in ns if e["cont"]) / len(ns)) if ns else 0.0,
            "notes_per_syl": (len(ns) / len(hs)) if hs else 0.0,
            "n_notes": len(ns), "n_syllables": len(hs), "n_rests": len(rests)}


def profile_oa(events, profile_pct) -> float:
    return overlap(degree_hist12(events), np.asarray(profile_pct, dtype=float))


def prof_margin(events, profiles: dict, mode: str) -> float:
    other = "우조" if mode == "계면조" else "계면조"
    return profile_oa(events, profiles[mode]) - profile_oa(events, profiles[other])


def score_pair(gen, gt, lyrics, target_ticks, mode, profiles) -> dict:
    out = {"PD": pd(gen, gt), "PD12": pd12(gen, gt), "DD": dd(gen, gt), "IOI": ioi(gen, gt), "MD": md(gen, gt),
           "DA": da(gen, gt), "POS": pos_sim(gen, gt)}
    out.update(rule_metrics(gen, lyrics, target_ticks))
    out["prof_oa"] = profile_oa(gen, profiles[mode])
    out["prof_margin"] = prof_margin(gen, profiles, mode)
    return out
