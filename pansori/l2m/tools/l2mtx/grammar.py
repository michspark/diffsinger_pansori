"""생성 문법(제약 디코딩). 강제하는 것:
1. [Syl] 개수 = 가사 음절 수 (모자라면 EOS 금지, 다 쓰면 [Syl] 금지)
2. 순서: [Syl] → (v1: [Sub]) → [Pitch] → [Dur] → [Pitch]|[Syl]|[Rest/AP]|[EOS]
3. v1 [Sub]는 Div 범위 안. 첫 음절만 자유(못갖춘 시작), 이후는 지금까지 길이 합으로 정해지는 박 안 위치와 같아야 한다.
"""
from __future__ import annotations

import numpy as np


class GrammarSpec:
    def __init__(self, V, tok_version: str, max_notes: int):
        n = len(V)
        self.V, self.ver, self.max_notes = V, tok_version, max_notes
        self.n = n

        def mask(pred):
            m = np.zeros(n, bool)
            for i, t in enumerate(V.itos):
                if pred(t):
                    m[i] = True
            return m
        dk = "D0" if tok_version == "v0" else "D1"
        rk = ("R0", "A0") if tok_version == "v0" else ("R1", "A1")
        self.P = mask(lambda t: t[0] == "P" and t[1:].isdigit())
        self.D = mask(lambda t: t.startswith(dk + "_"))
        self.RA = mask(lambda t: t.startswith(rk))
        self.SYL = mask(lambda t: t == "SYL")
        self.EOS = mask(lambda t: t == "EOS")
        self.S = {int(t[1:]): mask(lambda x, t=t: x == t) for t in V.itos if t[0] == "S" and t[1:].isdigit()}
        self.kind = {}
        for i, t in enumerate(V.itos):
            if t == "SYL":
                self.kind[i] = "syl"
            elif t == "EOS":
                self.kind[i] = "eos"
            elif t[0] == "P" and t[1:].isdigit():
                self.kind[i] = "p"
            elif t.startswith(dk + "_"):
                self.kind[i] = "d"
            elif t.startswith(rk):
                self.kind[i] = "r"
            elif t[0] == "S" and t[1:].isdigit():
                self.kind[i] = "s"
        self.val = {i: int(t.split("_")[1]) for i, t in enumerate(V.itos) if "_" in t and t[:2] in ("D1", "R1", "A1")}


class Grammar:
    def __init__(self, spec: GrammarSpec, n_syl: int, per_beat: int = 0):
        self.g, self.N, self.per = spec, n_syl, per_beat
        self.last = "start"
        self.k = 0               # 지금까지 [Syl] 수
        self.notes = 0           # 현재 음절 음표 수
        self.tick = None         # v1: 현재 칸 위치
        self.done = False

    def allowed(self) -> np.ndarray:
        g = self.g
        if self.done:
            return g.EOS
        L = self.last
        if L == "start":
            return g.SYL
        if L == "syl":
            if g.ver == "v1":
                if self.tick is None:
                    m = np.zeros(g.n, bool)
                    for s in range(self.per):
                        m |= g.S[s]
                    return m
                return g.S[self.tick % self.per]
            return g.P
        if L == "s":
            return g.P
        if L == "p":
            return g.D
        more = self.k < self.N
        m = np.zeros(g.n, bool)
        if L == "d":
            if self.notes < g.max_notes:
                m |= g.P
            m |= g.RA
        elif L == "r":
            if self.notes < g.max_notes:
                m |= g.P
        m |= g.SYL if more else g.EOS
        return m

    def step(self, tid: int):
        g = self.g
        kd = g.kind.get(tid)
        if kd == "syl":
            self.k += 1
            self.notes = 0
        elif kd == "p":
            self.notes += 1
        elif kd == "s":
            if self.tick is None:
                self.tick = int(g.V.itos[tid][1:])
        elif kd in ("d", "r") and g.ver == "v1":
            self.tick = (self.tick or 0) + g.val[tid]
        elif kd == "eos":
            self.done = True
        self.last = kd or self.last
