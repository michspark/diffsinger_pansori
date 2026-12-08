"""01_tokenize: v0(초) / v1(박) 토큰화와 역변환 검증.

v0:  [BOS] 가사음절… [SEP] ([Syl] ([Pitch][Dur])+ ([Rest]|[AP])?)… [EOS]
v1:  [BOS] 가사음절… [SEP] [Div] [Tempo] ([Syl] [Sub] ([Pitch][Dur])+ …)… [EOS]
가사 음절은 토큰 LYR 하나 + 초성·중성·종성 번호(jamo)로 넣는다. [Syl]도 jamo 칸을 가지며, 그 음절 내용을
넣을지는 실험 설정(syl_content)이 정한다.
"""
from __future__ import annotations

import collections
import json
import math

import numpy as np

from . import data as D
from .config import out

SPECIAL = ["PAD", "BOS", "SEP", "EOS", "LYR", "SYL"]


# ------------------------------------------------------------------ 어휘

class Vocab:
    def __init__(self, tcfg):
        self.t = tcfg
        toks = list(SPECIAL)
        toks += [f"P{p}" for p in range(tcfg.pitch_min, tcfg.pitch_max + 1)]
        for kind in ("D0", "R0", "A0"):
            toks += [f"{kind}_{k}" for k in range(tcfg.dur_bins)]
        for kind in ("D1", "R1", "A1"):
            toks += [f"{kind}_{k}" for k in range(1, tcfg.max_ticks + 1)]
        toks += [f"S{k}" for k in range(3 * tcfg.ticks_per_sub * 2)]       # Sub: 박 안 칸(Div ≤ 3 … 여유)
        toks += ["DIV2", "DIV3"]
        toks += [f"T{k}" for k in range(4, 49)]                            # Tempo: round(BPM/5)
        self.itos = toks
        self.stoi = {t: i for i, t in enumerate(toks)}
        self.ratio = (tcfg.dur_max_s / tcfg.dur_min_s) ** (1.0 / (tcfg.dur_bins - 1))

    def __len__(self):
        return len(self.itos)

    def __getitem__(self, s):
        return self.stoi[s]

    def ids(self, prefix):
        return [i for t, i in self.stoi.items() if t.startswith(prefix)]

    # v0 길이: 로그 간격
    def dur_bin(self, sec: float) -> int:
        k = round(math.log(max(sec, 1e-6) / self.t.dur_min_s) / math.log(self.ratio))
        return int(min(max(k, 0), self.t.dur_bins - 1))

    def bin_sec(self, k: int) -> float:
        return self.t.dur_min_s * self.ratio ** k

    def tempo_tok(self, bpm: float) -> str:
        return f"T{int(min(max(round(bpm / self.t.tempo_bin_bpm), 4), 48))}"


# ------------------------------------------------------------------ 한글 자모

def jamo(syl: str) -> tuple[int, int, int]:
    """음절 → (초성 1..19, 중성 1..21, 종성 1..28; 0은 없음). 처음 보는 음절도 자모 합으로 표현된다."""
    c = ord(syl) - 0xAC00
    if not 0 <= c < 11172:
        return (0, 0, 0)
    return (c // 588 + 1, (c % 588) // 28 + 1, c % 28 + 1)


# ------------------------------------------------------------------ v0

def encode_v0(u: dict, V: Vocab) -> tuple[list, list]:
    """발화 → (토큰 문자열, 자리별 음절 번호 −1|i). 음절 번호는 가사 칸과 [Syl] 칸에 붙는다."""
    toks, sidx = ["BOS"], [-1]
    for i in range(len(u["syls"])):
        toks.append("LYR"); sidx.append(i)
    toks.append("SEP"); sidx.append(-1)
    cur = -1
    for kind, p, on, dur, si in u["ev"]:
        if kind == "n":
            if si != cur:
                toks.append("SYL"); sidx.append(si); cur = si
            toks += [f"P{p}", f"D0_{V.dur_bin(dur)}"]; sidx += [-1, -1]
        else:
            toks.append(f"{'R0' if kind == 'r' else 'A0'}_{V.dur_bin(dur)}"); sidx.append(-1)
    toks.append("EOS"); sidx.append(-1)
    return toks, sidx


def music_part(toks: list) -> list:
    i = toks.index("SEP")
    j = i + 1
    while j < len(toks) and (toks[j].startswith("DIV") or (toks[j].startswith("T") and toks[j][1:].isdigit())):
        j += 1
    return toks[j:]


def decode_v0(toks: list, V: Vocab) -> list:
    """토큰 → 이벤트 [kind, pitch, onset_s, dur_s, syl_idx]. 음표 시작은 앞 길이들의 누적."""
    ev, t, si = [], 0.0, -1
    m = music_part(toks)
    k = 0
    while k < len(m):
        x = m[k]
        if x == "EOS":
            break
        if x == "SYL":
            si += 1
        elif x.startswith("P"):
            d = V.bin_sec(int(m[k + 1].split("_")[1]))
            ev.append(["n", int(x[1:]), t, d, si]); t += d; k += 1
        elif x.startswith(("R0", "A0")):
            d = V.bin_sec(int(x.split("_")[1]))
            ev.append(["r" if x[0] == "R" else "a", 0, t, d, si]); t += d
        k += 1
    return ev


# ------------------------------------------------------------------ v1

class BeatMap:
    """초 ↔ 박 위치. 박 시각 사이는 선형, 바깥은 끝 간격으로 외삽. offset(박 비율)만큼 격자를 옮긴다."""

    def __init__(self, times, offset=0.0):
        self.b = np.asarray(times, float)
        self.off = float(offset)

    def pos(self, t):
        b = self.b
        if t <= b[0]:
            return (t - b[0]) / (b[1] - b[0]) - self.off
        if t >= b[-1]:
            return len(b) - 1 + (t - b[-1]) / (b[-1] - b[-2]) - self.off
        i = int(np.searchsorted(b, t, side="right")) - 1
        return i + (t - b[i]) / (b[i + 1] - b[i]) - self.off

    def time(self, pos):
        pos = pos + self.off
        b = self.b
        if pos <= 0:
            return b[0] + pos * (b[1] - b[0])
        if pos >= len(b) - 1:
            return b[-1] + (pos - len(b) + 1) * (b[-1] - b[-2])
        i = int(math.floor(pos))
        return b[i] + (pos - i) * (b[i + 1] - b[i])


def quantize_v1(u: dict, tps: int, max_ticks: int):
    """발화 이벤트 → 칸 단위 이벤트 [kind, pitch, onset_tick, dur_tick, si] (발화 첫 박 기준) + 통계."""
    div = u["div"]
    per_beat = div * tps
    bm = BeatMap(u["beat"]["times"], u.get("beat_offset", 0.0))
    ev = u["ev"]
    raw_on = [bm.pos(e[2]) * per_beat for e in ev]
    raw_end = bm.pos(ev[-1][2] + ev[-1][3]) * per_beat
    q = [int(round(x)) for x in raw_on] + [int(round(raw_end))]
    # 단조 증가 + 음절 시작은 앞 음절 시작보다 최소 1칸 뒤
    last_syl_on = -10 ** 9
    first_of = {}
    for j, e in enumerate(ev):
        if e[0] == "n" and e[4] not in first_of:
            first_of[e[4]] = j
    for j in range(len(q)):
        if j > 0:
            q[j] = max(q[j], q[j - 1])
        if j < len(ev) and first_of.get(ev[j][4]) == j:
            q[j] = max(q[j], last_syl_on + 1)
            last_syl_on = q[j]
    # 음절마다 최소 한 음표가 1칸 이상: 없으면 음절 구간 전체를 첫 음표에 준다
    out, stats = [], collections.Counter()
    syl_ids = sorted(first_of)
    for n, si in enumerate(syl_ids):
        js = [j for j, e in enumerate(ev) if e[4] == si]
        lo = q[first_of[si]]
        hi = q[js[-1] + 1]
        items = [(ev[j], q[j], q[j + 1] - q[j]) for j in js if j >= first_of[si]]
        if not any(e[0] == "n" and d > 0 for e, _, d in items):
            items = [(ev[first_of[si]], lo, max(1, hi - lo))]
            stats["syl_collapsed"] += 1
        for e, on, d in items:
            if d <= 0:
                stats["drop_" + e[0]] += 1
                continue
            if d > max_ticks:
                stats["clip"] += 1
                d = max_ticks
            out.append([e[0], e[1], on, d, si])
    # 음절 첫 음표보다 앞에 남은 쉼(첫 음표가 0칸이 되어 사라진 경우)은 앞 음절 몫으로, 발화 맨 앞이면 버린다
    fixed, seen_note = [], set()
    for e in out:
        if e[0] != "n" and e[4] not in seen_note:
            if e[4] == syl_ids[0] and not seen_note:
                stats["drop_lead_rest"] += 1
                continue
            e = [e[0], e[1], e[2], e[3], max(seen_note)]
        if e[0] == "n":
            seen_note.add(e[4])
        fixed.append(e)
    out = fixed
    # 자르기(clip)로 생긴 틈을 없애 시작 칸을 누적으로 다시 맞춘다(토큰에는 길이만 들어가므로)
    for k in range(1, len(out)):
        out[k][2] = out[k - 1][2] + out[k - 1][3]
    stats["notes_in"] = sum(1 for e in ev if e[0] == "n")
    stats["notes_out"] = sum(1 for e in out if e[0] == "n")
    return out, stats


def encode_v1(u: dict, V: Vocab, tps: int) -> tuple[list, list, dict]:
    qev, st = quantize_v1(u, tps, V.t.max_ticks)
    per_beat = u["div"] * tps
    toks, sidx = ["BOS"], [-1]
    for i in range(len(u["syls"])):
        toks.append("LYR"); sidx.append(i)
    toks += ["SEP", f"DIV{u['div']}", V.tempo_tok(u["beat"]["bpm"])]; sidx += [-1, -1, -1]
    cur = -1
    for kind, p, on, d, si in qev:
        if kind == "n":
            if si != cur:
                toks += ["SYL", f"S{on % per_beat}"]; sidx += [si, -1]; cur = si
            toks += [f"P{p}", f"D1_{d}"]; sidx += [-1, -1]
        else:
            toks.append(f"{'R1' if kind == 'r' else 'A1'}_{d}"); sidx.append(-1)
    toks.append("EOS"); sidx.append(-1)
    return toks, sidx, {"stats": st, "qev": qev}


def decode_v1_ticks(toks: list) -> tuple[list, int, int]:
    """토큰 → 칸 이벤트. 첫 음절의 Sub로 시작 칸을 박 안에 놓는다. → (이벤트, div, tempo토큰값)."""
    i = toks.index("SEP")
    div = int(toks[i + 1][3:]) if toks[i + 1].startswith("DIV") else 2
    tempo = int(toks[i + 2][1:]) if len(toks) > i + 2 and toks[i + 2].startswith("T") else 14
    m = music_part(toks)
    ev, t, si, k = [], None, -1, 0
    while k < len(m):
        x = m[k]
        if x == "EOS":
            break
        if x == "SYL":
            si += 1
            sub = int(m[k + 1][1:]) if k + 1 < len(m) and m[k + 1].startswith("S") else 0
            if t is None:
                t = sub
            k += 1
        elif x.startswith("P"):
            d = int(m[k + 1].split("_")[1])
            t = 0 if t is None else t
            ev.append(["n", int(x[1:]), t, d, si]); t += d; k += 1
        elif x.startswith(("R1", "A1")):
            d = int(x.split("_")[1])
            t = 0 if t is None else t
            ev.append(["r" if x[0] == "R" else "a", 0, t, d, si]); t += d
        k += 1
    return ev, div, tempo


def ticks_to_seconds(ev_ticks: list, div: int, tps: int, bpm: float) -> list:
    sec = 60.0 / bpm / (div * tps)
    return [[k, p, on * sec, d * sec, si] for k, p, on, d, si in ev_ticks]


def decode(toks: list, V: Vocab, tps: int) -> list:
    """어느 버전이든 토큰 → 초 단위 이벤트(v1은 Tempo 토큰의 고정 빠르기). 시작 0 기준."""
    if any(t.startswith("DIV") for t in toks[:toks.index("SEP") + 2]):
        evt, div, tempo = decode_v1_ticks(toks)
        ev = ticks_to_seconds(evt, div, tps, tempo * V.t.tempo_bin_bpm)
    else:
        ev = decode_v0(toks, V)
    if ev:
        t0 = ev[0][2]
        ev = [[k, p, on - t0, d, si] for k, p, on, d, si in ev]
    return ev


# ------------------------------------------------------------------ 역변환 검증

def roundtrip_v0(u, V):
    toks, _ = encode_v0(u, V)
    ev = decode_v0(toks, V)
    orig = u["ev"]
    ok_struct = ([(e[0], e[1], e[4]) for e in ev] == [(e[0], e[1], e[4]) for e in orig])
    re_toks, _ = encode_v0({"syls": u["syls"], "ev": ev}, V)
    rel = [abs(a[3] - b[3]) / b[3] for a, b in zip(ev, orig)]
    o0 = orig[0][2]
    drift = abs((ev[-1][2] + ev[-1][3]) - (orig[-1][2] + orig[-1][3] - o0))
    on_err = [abs(a[2] - (b[2] - o0)) for a, b in zip(ev, orig)]
    return {"struct_ok": ok_struct, "idempotent": re_toks == toks, "rel_dur_err": rel, "end_drift_s": drift,
            "onset_err_s": on_err, "n_tok": len(toks)}


def roundtrip_v1(u, V, tps):
    toks, _, info = encode_v1(u, V, tps)
    evt, div, _ = decode_v1_ticks(toks)
    q = info["qev"]
    # 칸 이벤트 구조 일치(시작 칸은 박 안 위치까지만 보존되므로 첫 시작 기준으로 비교)
    base_q = q[0][2] - (q[0][2] % (div * tps))
    same = [(e[0], e[1], e[2] - base_q, e[3], e[4]) for e in q] == [tuple(e) for e in evt]
    # 원래 시각과의 오차: 실제 박 시각으로 되돌려 잰다
    bm = BeatMap(u["beat"]["times"], u.get("beat_offset", 0.0))
    per = div * tps
    first_on = {}
    for e in q:
        if e[0] == "n" and e[4] not in first_on:
            first_on[e[4]] = bm.time(e[2] / per)
    orig_on = {}
    for e in u["ev"]:
        if e[0] == "n" and e[4] not in orig_on:
            orig_on[e[4]] = e[2]
    err = [abs(first_on[s] - orig_on[s]) for s in first_on]
    beat_s = 60.0 / u["beat"]["bpm"]
    return {"struct_ok": same, "syl_onset_err_s": err, "syl_onset_err_beats": [x / beat_s for x in err],
            "stats": info["stats"], "n_tok": len(toks)}


def _pct(xs, qs=(50, 90, 99)):
    xs = np.asarray(xs, float)
    return {f"p{q}": round(float(np.percentile(xs, q)), 4) for q in qs} if len(xs) else {}


def run(cfg) -> dict:
    V = Vocab(cfg.tokens)
    utts = list(D.iter_jsonl(out(cfg, "00_check", "utts.jsonl")))
    rep = {"vocab": len(V)}
    # v0
    rows, rt = [], collections.defaultdict(list)
    bad = 0
    for u in utts:
        toks, sidx = encode_v0(u, V)
        r = roundtrip_v0(u, V)
        bad += (not r["struct_ok"]) or (not r["idempotent"])
        rt["rel"] += r["rel_dur_err"]; rt["drift"].append(r["end_drift_s"]); rt["on"] += r["onset_err_s"]
        rows.append(_row(u, toks, sidx, V))
    rep["v0"] = {"utts": len(rows), "roundtrip_fail": bad,
                 "rel_dur_err": _pct(rt["rel"]), "end_drift_s": _pct(rt["drift"]), "onset_err_s": _pct(rt["on"]),
                 "tokens": _tok_stats(rows, cfg.tokens.max_len)}
    D.write_jsonl(out(cfg, "01_tokens", "v0.jsonl"), rows)
    # v1: ticks_per_sub 후보별 손실도 같이 잰다(기본값 선택 근거)
    beat_utts = [u for u in utts if u.get("div")]
    rep["v1_tps_scan"] = {}
    for tps in sorted({1, 2, 4, cfg.tokens.ticks_per_sub}):
        st, err, errb, fails = collections.Counter(), [], [], 0
        for u in beat_utts:
            r = roundtrip_v1(u, V, tps)
            st.update(r["stats"]); err += r["syl_onset_err_s"]; errb += r["syl_onset_err_beats"]
            fails += not r["struct_ok"]
        rep["v1_tps_scan"][tps] = {
            "roundtrip_fail": fails,
            "notes_kept_frac": round(st["notes_out"] / max(st["notes_in"], 1), 4),
            "syl_collapsed": st["syl_collapsed"], "dropped_rests": st["drop_r"] + st["drop_a"], "clipped": st["clip"],
            "syl_onset_err_ms": {k: round(v * 1000, 1) for k, v in _pct(err).items()},
            "syl_onset_err_beats": _pct(errb)}
    tps = cfg.tokens.ticks_per_sub
    rows1 = []
    for u in beat_utts:
        toks, sidx, _ = encode_v1(u, V, tps)
        rows1.append(_row(u, toks, sidx, V))
    rep["v1"] = {"utts": len(rows1), "ticks_per_sub": tps, "tokens": _tok_stats(rows1, cfg.tokens.max_len),
                 "div": dict(collections.Counter(u["div"] for u in beat_utts)),
                 "tempo_tok": dict(sorted(collections.Counter(V.tempo_tok(u["beat"]["bpm"]) for u in beat_utts).items()))}
    D.write_jsonl(out(cfg, "01_tokens", "v1.jsonl"), rows1)
    with open(out(cfg, "01_tokens", "vocab.json"), "w", encoding="utf-8") as fp:
        json.dump(V.itos, fp, ensure_ascii=False)
    D.write_json(out(cfg, "01_tokens", "report.json"), rep)
    # 예시 한 줄씩
    ex = rows[0]
    rep["example_v0"] = " ".join(_pretty(ex)[:40])
    if rows1:
        rep["example_v1"] = " ".join(_pretty(rows1[0])[:40])
    D.write_json(out(cfg, "01_tokens", "report.json"), rep)
    return rep


def _pretty(row):
    out_ = []
    for t, s in zip(row["tok"], row["sidx"]):
        if t == "LYR":
            out_.append(row["syls"][s])
        elif t == "SYL":
            out_.append(f"[Syl:{row['syls'][s]}]")
        else:
            out_.append(f"[{t}]")
    return out_


def _row(u, toks, sidx, V):
    return {"item": u["item"], "uuid": u["uuid"], "split": u["split"], "spk": u["spk"], "mode": u["mode"],
            "syls": u["syls"], "tok": toks, "ids": [V[t] for t in toks], "sidx": sidx,
            "div": u.get("div"), "bpm": (u.get("beat") or {}).get("bpm")}


def _tok_stats(rows, max_len):
    n = np.array([len(r["tok"]) for r in rows])
    by = collections.Counter()
    for r in rows:
        by[r["split"]] += len(r["tok"])
    return {"total": int(n.sum()), "by_split": dict(by), "median": int(np.median(n)), "p99": int(np.percentile(n, 99)),
            "max": int(n.max()), "over_max_len": int((n > max_len).sum())}
