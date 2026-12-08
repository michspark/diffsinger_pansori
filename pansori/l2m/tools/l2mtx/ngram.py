"""02_baseline: v0 음악 토큰 n-gram(Witten-Bell 보간). 가사를 보지 않는다 → 바닥선 E0.

NLL은 Transformer와 같은 자리(첫 [Syl]~EOS)에서 잰다. 생성은 같은 문법·같은 nucleus 샘플링.
"""
from __future__ import annotations

import collections
import math
import pickle

import numpy as np

from . import data as D
from .config import out
from .generate import check_and_events, prefix_of, sample_from
from .grammar import Grammar, GrammarSpec
from .tokens import Vocab
from .train import LOG2, load_rows, music_start


class NGram:
    def __init__(self, n, V, add_k):
        self.n, self.V, self.k = n, V, add_k
        self.ctx = [collections.defaultdict(collections.Counter) for _ in range(n)]   # 차수 o: 길이 o 문맥

    def fit(self, seqs):
        for s in seqs:
            s = ["<s>"] * (self.n - 1) + s
            for i in range(self.n - 1, len(s)):
                for o in range(self.n):
                    h = tuple(s[i - o:i]) if o else ()
                    self.ctx[o][h][self.V[s[i]]] += 1
        self.uni = np.full(len(self.V), self.k)
        for w, c in self.ctx[0][()].items():
            self.uni[w] += c
        self.uni = self.uni / self.uni.sum()
        # 조회용 배열
        self.tab = []
        for o in range(self.n):
            d = {}
            for h, cnt in self.ctx[o].items():
                ws = np.fromiter(cnt.keys(), int); cs = np.fromiter(cnt.values(), float)
                d[h] = (ws, cs, cs.sum(), len(ws))
            self.tab.append(d)
        del self.ctx

    def dist(self, hist):
        """hist: 앞 토큰 문자열 목록 → 다음 토큰 확률 벡터."""
        h = (["<s>"] * (self.n - 1) + list(hist))[-(self.n - 1):]
        p = self.uni.copy()
        for o in range(1, self.n):
            e = self.tab[o].get(tuple(h[len(h) - o:]))
            if e is None:
                continue
            ws, cs, tot, typ = e
            q = typ * p
            q[ws] += cs
            p = q / (tot + typ)
        return p


def music_seq(row):
    return row["tok"][music_start(row["tok"]):]


def run(cfg, top_p=None, tag=""):
    V = Vocab(cfg.tokens)
    B = cfg.baseline
    res = {}
    for name, exp_like in (("E0", "E1"), ("E0beat", "E3")):
        tr = load_rows(cfg, exp_like, "train")
        te = load_rows(cfg, exp_like, "test")
        m = NGram(B.ngram_n, V, B.add_k)
        m.fit([music_seq(r) for r in tr])
        # NLL
        nll = {}
        for r in te:
            s = music_seq(r)
            tot = 0.0
            for i, w in enumerate(s):
                tot -= math.log(m.dist(s[:i])[V[w]])
            nll[r["item"]] = tot
        D.write_json(out(cfg, "02_baseline", f"{name}_nll.json"), nll)
        nsyl = sum(len(r["syls"]) for r in te)
        ntok = sum(len(music_seq(r)) for r in te)
        res[name] = {"bits_per_syl": sum(nll.values()) / LOG2 / nsyl, "nats_per_tok": sum(nll.values()) / ntok,
                     "test_utts": len(te)}
        if name != "E0":
            continue
        if top_p is not None:
            from .config import Cfg
            cfg = Cfg({**cfg, "generate": Cfg({**dict(cfg.generate), "top_p": top_p})})
        # 생성
        G = cfg.generate
        spec = GrammarSpec(V, "v0", G.max_notes_per_syl)
        rng = np.random.default_rng(G.seed)
        gen = []
        for r in te:
            pre = prefix_of(r)
            for s_ in range(G.n_samples):
                g = Grammar(spec, len(r["syls"]))
                hist = []
                while not g.done and len(pre) + len(hist) < V.t.max_len:
                    p = m.dist(hist) * g.allowed()
                    if p.sum() <= 0:
                        p = g.allowed().astype(float)
                    p = p ** (1.0 / G.temperature)
                    t = sample_from(p / p.sum(), G.top_p, rng)
                    g.step(t)
                    hist.append(V.itos[t])
                tok = pre + hist + ([] if hist and hist[-1] == "EOS" else ["EOS"])
                gen.append({"item": r["item"], "sample": s_, "tok": tok, "complete": g.done})
        bad = check_and_events(gen, {r["item"]: r for r in te}, V)
        D.write_jsonl(out(cfg, "04_gen", f"E0{tag}.jsonl"), gen)
        res[name]["grammar_failures"] = bad
    if not tag:
        D.write_json(out(cfg, "02_baseline", "report.json"), res)
    return res
