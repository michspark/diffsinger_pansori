"""05_eval: 지표 A–E. 기준선(실제·n-gram·가사 없는 모델) 사이에서 생성물이 어디 놓이는지 본다.

A 음절당 bit(held-out NLL)         — 같은 토큰끼리만 비교(v0: E0·E1·E2·E5·E6, 비트 test: E0beat·E1·E3)
B 분포 거리(JS) + PD·DD·MD          — 음절당 음표 수, 음절 길이, 음정 간격, 구 음역, 쉼 비율
C 베끼기 검사                        — 생성 선율과 train의 최장 일치 구간(음 수)
D 가사 반응                          — 가사 섞기 NLL 증가, 구 끝 음절 늘이기
E 제어(v1)                           — Div·Tempo를 바꿔 주면 Sub 분포·박당 음절 수가 따라 바뀌는가
"""
from __future__ import annotations

import collections
import json
import math
import os
import random

import numpy as np

from . import data as D
from .config import out
from .train import exp_cfg, load_model, load_rows, nll_rows, summarize_nll, LOG2

SYSTEMS = ["E0", "E1", "E2", "E3", "E4", "E5a", "E5b", "E6"]


# ------------------------------------------------------------------ 이벤트 → 특징

def norm_events(ev):
    if not ev:
        return []
    t0 = ev[0][2]
    return [[k, p, on - t0, d, si] for k, p, on, d, si in ev]


def syl_groups(ev):
    g = collections.OrderedDict()
    for e in ev:
        if e[0] == "n":
            g.setdefault(e[4], []).append(e)
    return list(g.values())


def features(ev):
    notes = [e for e in ev if e[0] == "n"]
    if not notes:
        return None
    groups = syl_groups(ev)
    total = sum(e[3] for e in ev)
    rest = sum(e[3] for e in ev if e[0] != "n")
    ps = [e[1] for e in notes]
    syl_d = [sum(n[3] for n in g) for g in groups]
    return {
        "npsyl": [len(g) for g in groups],
        "syldur": syl_d,
        "interval": list(np.diff(ps)) if len(ps) > 1 else [],
        "range": [max(ps) - min(ps)],
        "restfrac": [rest / total if total > 0 else 0.0],
        "final_len": ([math.log(syl_d[-1] / np.median(syl_d))] if len(syl_d) >= 4 and np.median(syl_d) > 0 else []),
    }


BINS = {
    "npsyl": np.arange(0.5, 13.5, 1.0),
    "syldur": np.geomspace(0.03, 8.0, 25),
    "interval": np.arange(-12.5, 13.5, 1.0),
    "range": np.arange(-0.5, 30.5, 1.0),
    "restfrac": np.linspace(0, 0.8, 17),
}
FEAT_KO = {"npsyl": "음절당 음표 수", "syldur": "음절 길이(초)", "interval": "음정 간격(반음)",
           "range": "구의 음역(반음)", "restfrac": "쉼 비율"}


def hist(vals, key):
    e = BINS[key]
    v = np.clip(np.asarray(vals, float), e[0] + 1e-9, e[-1] - 1e-9)
    h, _ = np.histogram(v, bins=e)
    return h.astype(float)


def js(p, q):
    p = p / max(p.sum(), 1e-12); q = q / max(q.sum(), 1e-12)
    m = 0.5 * (p + q)

    def kl(a, b):
        nz = a > 0
        return float((a[nz] * np.log2(a[nz] / b[nz])).sum())
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def pooled(evs):
    acc = collections.defaultdict(list)
    for ev in evs:
        f = features(ev)
        if f:
            for k, v in f.items():
                acc[k] += v
    return acc


# ------------------------------------------------------------------ 짝 지표 PD·DD·MD

def rel_pitch_hist(ev):
    notes = [e for e in ev if e[0] == "n"]
    med = np.median([e[1] for e in notes])
    h = np.zeros(37)
    for e in notes:
        h[int(np.clip(round(e[1] - med), -18, 18)) + 18] += e[3]
    return h


def dur_hist(ev):
    return np.histogram(np.clip([e[3] for e in ev if e[0] == "n"], 0.031, 5.9), bins=np.geomspace(0.03, 6, 25))[0].astype(float)


def overlap(p, q):
    if p.sum() <= 0 or q.sum() <= 0:
        return 0.0
    return float(np.minimum(p / p.sum(), q / q.sum()).sum())


def contour(ev, hop=0.05):
    notes = [e for e in ev if e[0] == "n"]
    med = np.median([e[1] for e in notes])
    end = max(e[2] + e[3] for e in notes)
    t = np.arange(0, end, hop)
    y = np.full(len(t), np.nan)
    for e in notes:
        y[(t >= e[2]) & (t < e[2] + e[3])] = e[1] - med
    y = y[~np.isnan(y)]
    return y[:: max(1, len(y) // 200)]           # DTW 비용 제한


def dtw(a, b):
    if not len(a) or not len(b):
        return float("nan")
    return float(_dtw(np.asarray(a, np.float64), np.asarray(b, np.float64)))


try:
    from numba import njit
except ImportError:                       # numba 없으면 느린 순수 파이썬
    def njit(f):
        return f


@njit
def _dtw(a, b):
    n, m = len(a), len(b)
    D_ = np.full((n + 1, m + 1), np.inf)
    D_[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D_[i, j] = abs(a[i - 1] - b[j - 1]) + min(D_[i - 1, j], D_[i, j - 1], D_[i - 1, j - 1])
    return D_[n, m] / (n + m)


def pair_metrics(gen_ev, real_ev):
    return {"PD": overlap(rel_pitch_hist(gen_ev), rel_pitch_hist(real_ev)),
            "DD": overlap(dur_hist(gen_ev), dur_hist(real_ev)),
            "MD": dtw(contour(gen_ev), contour(real_ev))}


# ------------------------------------------------------------------ C 베끼기: 일반화 접미사 자동자

class SAM:
    def __init__(self):
        self.next, self.link, self.len = [{}], [-1], [0]

    def add_string(self, s):
        last = 0
        for c in s:
            if c in self.next[last]:                       # 이미 있는 전이(일반화 SAM)
                q = self.next[last][c]
                if self.len[q] == self.len[last] + 1:
                    last = q
                    continue
                clone = self._clone(q, self.len[last] + 1)
                p = last
                while p != -1 and self.next[p].get(c) == q:
                    self.next[p][c] = clone
                    p = self.link[p]
                last = clone
                continue
            cur = len(self.len)
            self.next.append({}); self.link.append(0); self.len.append(self.len[last] + 1)
            p = last
            while p != -1 and c not in self.next[p]:
                self.next[p][c] = cur
                p = self.link[p]
            if p != -1:
                q = self.next[p][c]
                if self.len[p] + 1 == self.len[q]:
                    self.link[cur] = q
                else:
                    clone = self._clone(q, self.len[p] + 1)
                    while p != -1 and self.next[p].get(c) == q:
                        self.next[p][c] = clone
                        p = self.link[p]
                    self.link[cur] = clone
            last = cur

    def _clone(self, q, ln):
        c = len(self.len)
        self.next.append(dict(self.next[q])); self.link.append(self.link[q]); self.len.append(ln)
        self.link[q] = c
        return c

    def lcs(self, s):
        v, l, best = 0, 0, 0
        for c in s:
            while v and c not in self.next[v]:
                v = self.link[v]; l = self.len[v]
            if c in self.next[v]:
                v = self.next[v][c]; l += 1
            best = max(best, l)
        return best


def copy_seq(ev, levels):
    """음표열 → (음정 간격, 거친 길이 단계) 기호열. 조옮김에 무관."""
    notes = [e for e in ev if e[0] == "n"]
    edges = np.geomspace(0.06, 1.5, levels - 1)
    out_ = []
    for a, b in zip(notes, notes[1:]):
        out_.append((int(np.clip(b[1] - a[1], -12, 12)), int(np.searchsorted(edges, b[3]))))
    return out_


# ------------------------------------------------------------------ 실행

def real_events(cfg):
    return {u["item"]: norm_events(u["ev"]) for u in D.iter_jsonl(out(cfg, "00_check", "utts.jsonl"))}, \
        {u["item"]: u for u in D.iter_jsonl(out(cfg, "00_check", "utts.jsonl"))}


def load_gen(cfg, sysname):
    p = out(cfg, "04_gen", f"{sysname}.jsonl")
    if not os.path.exists(p):
        return None
    return list(D.iter_jsonl(p))


def bootstrap_diff(a: dict, b: dict, groups: dict, n=1000, seed=0):
    """발화별 값(합 nats) 차이 a−b를 곡 단위로 재표집 → 음절당 bit 차이 95% 구간."""
    items = [k for k in a if k in b]
    by = collections.defaultdict(list)
    for k in items:
        by[groups[k][0]].append(k)
    keys = list(by)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.choice(len(keys), len(keys))
        ks = [k for i in pick for k in by[keys[i]]]
        d = sum(a[k] - b[k] for k in ks) / LOG2
        s = sum(groups[k][1] for k in ks)
        vals.append(d / s)
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def run(cfg):
    real, utt = real_events(cfg)
    R = {"A": {}, "B": {}, "C": {}, "D": {}, "E": {}}
    test_all = [u for u in utt.values() if u["split"] == "test"]
    test_beat = [u for u in test_all if u.get("div")]
    sets = {"all": {u["item"] for u in test_all}, "beat": {u["item"] for u in test_beat}}
    groups = {u["item"]: (u["uuid"], len(u["syls"])) for u in test_all}

    # ---------- A + D1 (NLL, 가사 섞기)
    base = D.read_json(out(cfg, "02_baseline", "report.json"))
    nll_items = {"E0": D.read_json(out(cfg, "02_baseline", "E0_nll.json")),
                 "E0beat": D.read_json(out(cfg, "02_baseline", "E0beat_nll.json"))}
    R["A"]["E0"] = {"set": "all", **{k: base["E0"][k] for k in ("bits_per_syl", "nats_per_tok")}}
    R["A"]["E0beat"] = {"set": "beat", **{k: base["E0beat"][k] for k in ("bits_per_syl", "nats_per_tok")}}
    rng = random.Random(0)
    for exp in ["E1", "E2", "E3", "E4", "E5a", "E5b", "E6"]:
        if not os.path.exists(out(cfg, "03_runs", exp, "best.pt")):
            continue
        e = exp_cfg(cfg, exp)
        model, V = load_model(cfg, exp)
        for setname in (["all", "beat"] if e["subset"] == "all" else ["beat"]):
            rows = load_rows(cfg, exp, "test")
            if setname == "beat":
                rows = [r for r in rows if r["item"] in sets["beat"]]
            nll = nll_rows(model, rows, e, V, "cuda")
            key = exp if setname == ("all" if e["subset"] == "all" else "beat") else f"{exp}@beat"
            R["A"][key] = {"set": setname, **summarize_nll(rows, nll)}
            nll_items[key] = nll
            if setname == "all" or exp in ("E3", "E4"):
                shuf = {}
                for r in rows:
                    s = list(r["syls"])
                    rng.shuffle(s)
                    shuf[r["item"]] = s
                nll_s = nll_rows(model, rows, e, V, "cuda", syl_override=shuf)
                sm = summarize_nll(rows, nll_s)
                R["D"].setdefault("shuffle", {})[exp] = {
                    "bits_per_syl": sm["bits_per_syl"], "delta_bits_per_syl": sm["bits_per_syl"] - R["A"][key]["bits_per_syl"],
                    "ci95": bootstrap_diff(nll_s, nll, groups)}
        del model
    if "E1" in nll_items and "E2" in nll_items:
        R["A"]["E2_minus_E1_ci95"] = bootstrap_diff(nll_items["E2"], nll_items["E1"], groups)
    if "E0" in nll_items and "E1" in nll_items:
        R["A"]["E0_minus_E1_ci95"] = bootstrap_diff(nll_items["E0"], nll_items["E1"], groups)
    if "E6" in nll_items and "E1" in nll_items:
        R["A"]["E1_minus_E6_ci95"] = bootstrap_diff(nll_items["E1"], nll_items["E6"], groups)
    if "E1@beat" in nll_items and "E3" in nll_items:
        R["A"]["E1beat_minus_E3_ci95"] = bootstrap_diff(nll_items["E1@beat"], nll_items["E3"], groups)

    # ---------- B, C, D2
    tr_items = [u["item"] for u in utt.values() if u["split"] == "train"]
    random.Random(1).shuffle(tr_items)
    sam = SAM()
    for k in tr_items:
        sam.add_string(copy_seq(real[k], cfg.eval.copy_dur_levels))
    ref_train = tr_items[:cfg.eval.ref_train_sample]
    for setname in ("all", "beat"):
        items = sets[setname]
        real_feat = pooled([real[k] for k in items])
        tr_feat = pooled([real[k] for k in ref_train if (setname == "all" or utt[k].get("div"))])
        rows = {}
        rows["real(train 표본)"] = {"js": {f: js(hist(tr_feat[f], f), hist(real_feat[f], f)) for f in BINS},
                                   "final_len": float(np.mean(tr_feat["final_len"]))}
        rows["real(test)"] = {"js": {f: 0.0 for f in BINS}, "final_len": float(np.mean(real_feat["final_len"]))}
        lc = [sam.lcs(copy_seq(real[k], cfg.eval.copy_dur_levels)) for k in items]
        rows["real(test)"]["copy"] = _copy_stats(lc)
        hists = {"real(test)": {f: hist(real_feat[f], f).tolist() for f in BINS}}
        extra = sorted(os.path.basename(f)[:-6] for f in __import__("glob").glob(out(cfg, "04_gen", "*_p1.jsonl")))
        for sysname in SYSTEMS + extra:
            gen = load_gen(cfg, sysname)
            if gen is None:
                continue
            gen = [g for g in gen if g["item"] in items]
            if not gen:
                continue
            per_seed = []
            for s in sorted({g["sample"] for g in gen}):
                f = pooled([g["ev"] for g in gen if g["sample"] == s])
                per_seed.append({k: js(hist(f[k], k), hist(real_feat[k], k)) for k in BINS})
            allf = pooled([g["ev"] for g in gen])
            pm = collections.defaultdict(list)
            for g in gen:
                if g["sample"] == 0:
                    for k, v in pair_metrics(g["ev"], real[g["item"]]).items():
                        pm[k].append(v)
            lc = [sam.lcs(copy_seq(g["ev"], cfg.eval.copy_dur_levels)) for g in gen]
            rows[sysname] = {
                "js": {k: float(np.mean([p[k] for p in per_seed])) for k in BINS},
                "js_sd": {k: float(np.std([p[k] for p in per_seed])) for k in BINS},
                "pair": {k: float(np.nanmean(v)) for k, v in pm.items()},
                "final_len": float(np.mean(allf["final_len"])) if allf["final_len"] else float("nan"),
                "copy": _copy_stats(lc), "n": len(gen),
                "notes_per_syl": float(np.mean(allf["npsyl"])),
                "restfrac": float(np.mean(allf["restfrac"])),
            }
            hists[sysname] = {f: hist(allf[f], f).tolist() for f in BINS}
        rows["real(test)"]["notes_per_syl"] = float(np.mean(real_feat["npsyl"]))
        rows["real(test)"]["restfrac"] = float(np.mean(real_feat["restfrac"]))
        R["B"][setname] = rows
        D.write_json(out(cfg, "05_eval", f"hists_{setname}.json"), {"bins": {k: v.tolist() for k, v in BINS.items()},
                                                                   "hists": hists})

    # ---------- E 제어
    ctrl = load_gen(cfg, "E4_control")
    if ctrl:
        from .tokens import decode_v1_ticks
        tbl = []
        per_ = cfg.tokens.ticks_per_sub
        for div in (2, 3):
            for tempo in cfg.eval.control_tempos:
                xs = [x for x in ctrl if x["ctrl_div"] == div and x["ctrl_tempo"] == tempo]
                subs, spb, sec_syl = collections.Counter(), [], []
                for x in xs:
                    evt, d, _ = decode_v1_ticks(x["tok"])
                    per = d * per_
                    seen = set()
                    for e in evt:
                        if e[0] == "n" and e[4] not in seen:
                            seen.add(e[4])
                            subs[(e[2] % per) / per] += 1
                    span = (evt[-1][2] + evt[-1][3] - evt[0][2]) / per
                    nsyl = len(seen)
                    if span > 0:
                        spb.append(nsyl / span)
                        sec_syl.append(span * 60.0 / (tempo * cfg.tokens.tempo_bin_bpm) / nsyl)
                tot = sum(subs.values())
                tbl.append({"div": div, "tempo_tok": tempo, "bpm": tempo * cfg.tokens.tempo_bin_bpm,
                            "syl_per_beat": float(np.mean(spb)), "sec_per_syl": float(np.mean(sec_syl)),
                            "onbeat_frac": subs.get(0.0, 0) / tot,
                            "half_frac": subs.get(0.5, 0) / tot,
                            "third_frac": (subs.get(1 / 3, 0) + subs.get(2 / 3, 0)) / tot,
                            "sub_dist": {f"{k:.3f}": v / tot for k, v in sorted(subs.items())}})
        R["E"]["control"] = tbl
        # 실제 데이터의 같은 관계(빠르기 ↔ 박당 음절 수, Div ↔ Sub 분포)
        from .tokens import Vocab, quantize_v1
        Vv = Vocab(cfg.tokens)
        realrel = collections.defaultdict(list)
        rsub = {2: collections.Counter(), 3: collections.Counter()}
        for u in utt.values():
            if not u.get("div") or u["split"] != "train":
                continue
            q, _ = quantize_v1(u, per_, cfg.tokens.max_ticks)
            per = u["div"] * per_
            span = (q[-1][2] + q[-1][3] - q[0][2]) / per
            if span <= 0:
                continue
            tb = int(np.clip(round(u["beat"]["bpm"] / cfg.tokens.tempo_bin_bpm), 4, 48))
            bucket = min(cfg.eval.control_tempos, key=lambda t: abs(t - tb))
            realrel[(u["div"], bucket)].append(len(u["syls"]) / span)
            seen = set()
            for e in q:
                if e[0] == "n" and e[4] not in seen:
                    seen.add(e[4]); rsub[u["div"]][(e[2] % per) / per] += 1
        R["E"]["real"] = [{"div": d, "tempo_tok": t, "syl_per_beat": float(np.mean(v)), "n": len(v)}
                          for (d, t), v in sorted(realrel.items())]
        R["E"]["real_sub"] = {str(d): {f"{k:.3f}": v / max(sum(c.values()), 1) for k, v in sorted(c.items())}
                              for d, c in rsub.items()}

    D.write_json(out(cfg, "05_eval", "results.json"), R)
    _log_wandb(cfg, R)
    _plots(cfg, R)
    return R


def _copy_stats(lc):
    lc = np.asarray(lc)
    return {"median": float(np.median(lc)), "p90": float(np.percentile(lc, 90)), "max": int(lc.max()),
            "frac_ge16": float((lc >= 16).mean())}


def _log_wandb(cfg, R):
    """학습 run의 summary에 test 지표를 붙인다."""
    if not cfg.train.wandb:
        return
    try:
        import wandb
        api = wandb.Api()
    except Exception as ex:                                  # noqa: BLE001
        print("wandb api 실패:", ex)
        return
    for exp in ["E1", "E2", "E3", "E4", "E5a", "E5b", "E6"]:
        p = out(cfg, "03_runs", exp, "wandb.json")
        if not os.path.exists(p):
            continue
        w = D.read_json(p)
        try:
            run = api.run(f"{w['entity']}/{w['project']}/{w['id']}")
            s = {}
            if exp in R["A"]:
                s["test/bits_per_syl"] = R["A"][exp]["bits_per_syl"]
            setname = "beat" if exp in ("E3", "E4") else "all"
            b = R["B"].get(setname, {}).get(exp)
            if b:
                for k, v in b["js"].items():
                    s[f"test/js_{k}"] = v
                for k, v in b["pair"].items():
                    s[f"test/{k}"] = v
                s["test/copy_median"] = b["copy"]["median"]
                s["test/final_len"] = b["final_len"]
            b1 = R["B"].get(setname, {}).get(exp + "_p1")
            if b1:
                for k, v in b1["js"].items():
                    s[f"test_p1/js_{k}"] = v
                s["test_p1/js_mean"] = float(np.mean(list(b1["js"].values())))
                s["test_p1/final_len"] = b1["final_len"]
            if exp in R["D"].get("shuffle", {}):
                s["test/shuffle_delta_bits"] = R["D"]["shuffle"][exp]["delta_bits_per_syl"]
            run.summary.update(s)
        except Exception as ex:                              # noqa: BLE001
            print(f"wandb summary {exp} 실패:", ex)


def _plots(cfg, R):
    from .plotutil import setup
    plt = setup()
    H = D.read_json(out(cfg, "05_eval", "hists_all.json"))
    fig, axes = plt.subplots(1, 5, figsize=(20, 3.4))
    colors = {"real(test)": "#222", "E1": "#2a6fdb", "E2": "#e07b39", "E0": "#999", "E6": "#3aa36b"}
    for ax, f in zip(axes, BINS):
        e = np.asarray(H["bins"][f])
        c = (e[:-1] + e[1:]) / 2
        for s, col in colors.items():
            if s in H["hists"]:
                h = np.asarray(H["hists"][s][f]); h = h / max(h.sum(), 1)
                ax.plot(c, h, color=col, lw=2 if s == "real(test)" else 1.3, label=s)
        if f == "syldur":
            ax.set_xscale("log")
        ax.set_title(FEAT_KO[f])
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out(cfg, "05_eval", "feature_hists.png"), dpi=110)
    plt.close(fig)
