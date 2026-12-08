"""튜플 문법(계획 §5): 조각(Fragments) · 유한 상태 기계(TupleFSM) · 토큰 trie. torch 의존 없음.

튜플 = OPEN 조각(" (음절," | " (-," | " (_,R,R,") + [DEGOCT 조각 "deg,oct,"] + POS 조각 "p," + [REM 조각 "r,"] + DUR 조각 "d)".
REM(남은 tick)은 format.rem_field일 때만 있고 POS처럼 강제한다.
Qwen 전토크나이저는 이 조각 경계에서 항상 끊어지므로 조각마다 한 번 인코딩해 두면 문맥과 무관하게 재사용할 수 있다.
"""
from __future__ import annotations

import re

GENERIC_TUPLE_RE = re.compile(r"\(([^()]*)\)")

DEG_RANGE = range(12)
OCT_RANGE = range(-1, 3)


class Fragments:
    def __init__(self, tok, lyrics, max_dur: int, lead_space: bool = True):
        enc = lambda s: list(tok.encode(s, add_special_tokens=False))
        sp = " " if lead_space else ""
        self.lead = sp
        self.open_syl = [enc(f"{sp}({s},") for s in lyrics]
        self.open_cont = enc(f"{sp}(-,")
        self.open_rest = enc(f"{sp}(_,R,R,")
        self.degoct = {(d, o): enc(f"{d},{o},") for d in DEG_RANGE for o in OCT_RANGE}
        self.pos = {p: enc(f"{p},") for p in range(12)}
        self.dur = {d: enc(f"{d})") for d in range(1, max_dur + 1)}
        self.max_dur = max_dur
        self._tok = tok
        self._rem: dict[int, list[int]] = {}

    def rem(self, r: int) -> list[int]:
        if r not in self._rem:
            self._rem[r] = list(self._tok.encode(f"{r},", add_special_tokens=False))
        return self._rem[r]

    @classmethod
    def build(cls, tok, lyrics, max_dur: int = 143, lead_space: bool = True) -> "Fragments":
        return cls(tok, lyrics, max_dur, lead_space)

    @staticmethod
    def split_target_kinds(target: str, lead_space: bool = True) -> list[tuple[str, str]]:
        """튜플 열(4·5·6필드) → (조각 문자열, 종류) 열. 종류 ∈ open, degoct, pos, rem, dur. 6필드는 (syl,deg,oct,pos,rem,dur)."""
        sp = " " if lead_space else ""
        out = []
        for m in GENERIC_TUPLE_RE.finditer(target):
            f = m.group(1).split(",")
            if len(f) not in (4, 5, 6):
                raise ValueError(f"튜플 필드 수 {len(f)}: {m.group(0)}")
            syl, deg, octv, dur = f[0], f[1], f[2], f[-1]
            pos = f[3] if len(f) >= 5 else None
            rem = f[4] if len(f) == 6 else None
            if syl == "_":
                out.append((f"{sp}(_,R,R,", "open"))
            else:
                out.append((f"{sp}({syl},", "open"))
                out.append((f"{deg},{octv},", "degoct"))
            if pos is not None:
                out.append((f"{pos},", "pos"))
            if rem is not None:
                out.append((f"{rem},", "rem"))
            out.append((f"{dur})", "dur"))
        return out

    @staticmethod
    def split_target(target: str, lead_space: bool = True) -> list[str]:
        """target 텍스트를 조각 문자열 열로(check-grammar용)."""
        return [s for s, _ in Fragments.split_target_kinds(target, lead_space)]

    def tokens_of_target(self, target: str) -> list[int]:
        """조각별 인코딩을 이어 붙인 토큰열. tok(" "+target)와 같아야 한다(불변식)."""
        enc = lambda s: list(self._tok.encode(s, add_special_tokens=False))
        return [t for frag in self.split_target(target, bool(self.lead)) for t in enc(frag)]


class TupleFSM:
    """상태: field ∈ {OPEN, DEGOCT, POS, DUR}, syl_idx, cum, prev_was_rest, n_tuples. options()는 (payload, tokens) 목록."""

    def __init__(self, frags: Fragments, lyrics, target_ticks: int, max_dur: int | None = None, max_tuples: int = 400,
                 rem_field: bool = False):
        self.fr = frags
        self.rem_field = rem_field
        self.lyrics = list(lyrics)
        self.T = int(target_ticks)
        self.max_dur = min(frags.max_dur, max_dur or frags.max_dur)
        self.max_tuples = max_tuples
        self.field = "OPEN"
        self.syl_idx = 0
        self.cum = 0
        self.prev_was_rest = False
        self.n_tuples = 0
        self.cur_kind = None          # 현재 튜플이 syl/cont/rest 중 무엇인지
        self.text = ""
        self.truncated = False
        self.done = False
        self.ticks_after_lyrics = 0   # 가사를 다 쓴 뒤 "-"/"_"로 채운 tick(= 모델이 길이를 못 채워 문법이 메운 양)

    # ---- 허용 집합 ----
    @property
    def remaining_syl(self) -> int:
        return len(self.lyrics) - self.syl_idx

    def options(self) -> list[tuple[tuple, list[int]]]:
        if self.done:
            return []
        R = self.T - self.cum
        if self.field == "OPEN":
            out = []
            if self.remaining_syl > 0:
                out.append((("syl", self.syl_idx), self.fr.open_syl[self.syl_idx]))
            # "-"/"_"는 이 튜플 뒤에 남는 음절마다 1 tick을 남길 수 있을 때만
            if R - 1 >= self.remaining_syl:
                if self.n_tuples > 0 and not self.prev_was_rest:
                    out.append((("cont",), self.fr.open_cont))
                out.append((("rest",), self.fr.open_rest))
            return out
        if self.field == "DEGOCT":
            return [(("degoct", d, o), toks) for (d, o), toks in self.fr.degoct.items()]
        if self.field == "POS":
            p = self.cum % 12
            return [(("pos", p), self.fr.pos[p])]
        if self.field == "REM":
            return [(("rem", R), self.fr.rem(R))]
        if self.field == "DUR":
            after = self.remaining_syl - (1 if self.cur_kind == "syl" else 0)
            d_max = min(self.max_dur, R - after)
            return [(("dur", d), self.fr.dur[d]) for d in range(1, max(d_max, 0) + 1)]
        raise AssertionError(self.field)

    @property
    def forced(self) -> bool:
        return self.field in ("POS", "REM")

    # ---- 전이 ----
    def apply(self, payload: tuple) -> None:
        kind = payload[0]
        if self.field == "OPEN":
            if kind == "syl":
                self.cur_kind = "syl"; self.text += f"{self.fr.lead}({self.lyrics[payload[1]]},"; self.field = "DEGOCT"
            elif kind == "cont":
                self.cur_kind = "cont"; self.text += f"{self.fr.lead}(-,"; self.field = "DEGOCT"
            elif kind == "rest":
                self.cur_kind = "rest"; self.text += f"{self.fr.lead}(_,R,R,"; self.field = "POS"
            else:
                raise ValueError(f"OPEN에서 {payload}")
        elif self.field == "DEGOCT":
            assert kind == "degoct", payload
            self.text += f"{payload[1]},{payload[2]},"; self.field = "POS"
        elif self.field == "POS":
            assert kind == "pos" and payload[1] == self.cum % 12, payload
            self.text += f"{payload[1]},"; self.field = "REM" if self.rem_field else "DUR"
        elif self.field == "REM":
            assert kind == "rem" and payload[1] == self.T - self.cum, payload
            self.text += f"{payload[1]},"; self.field = "DUR"
        elif self.field == "DUR":
            assert kind == "dur", payload
            d = int(payload[1])
            self.text += f"{d})"
            self.cum += d
            if self.remaining_syl == 0 and self.cur_kind != "syl":
                self.ticks_after_lyrics += d
            if self.cur_kind == "syl":
                self.syl_idx += 1
            self.prev_was_rest = self.cur_kind == "rest"
            self.n_tuples += 1
            self.field = "OPEN"
            if self.remaining_syl == 0 and self.cum >= self.T:
                self.done = True
            elif self.n_tuples >= self.max_tuples:
                self.done = True; self.truncated = True
        else:
            raise AssertionError(self.field)


class Trie:
    """options()의 토큰열들을 trie로. 노드 = 정수 id, children(node) = {token: node}, payload(node) = 잎의 payload."""

    def __init__(self, options):
        self.root = 0
        self._children: list[dict] = [{}]
        self._payload: list = [None]
        for payload, toks in options:
            node = self.root
            for t in toks:
                nxt = self._children[node].get(t)
                if nxt is None:
                    nxt = len(self._children); self._children.append({}); self._payload.append(None)
                    self._children[node][t] = nxt
                node = nxt
            if self._payload[node] is not None and self._payload[node] != payload:
                raise ValueError(f"조각 충돌: {payload} vs {self._payload[node]}")
            self._payload[node] = payload

    def children(self, node: int) -> dict:
        return self._children[node]

    def payload(self, node: int):
        return self._payload[node]

    def is_leaf(self, node: int) -> bool:
        return not self._children[node]
