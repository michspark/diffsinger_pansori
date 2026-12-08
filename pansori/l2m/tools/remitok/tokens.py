"""샘플 → 토큰 문자열, 토큰 → 이벤트(역변환).

```
[Cycle=12] [Akjo=계면]                       ← 대목 머리 (header_fields)
[Phrase]
[Bar] [Tempo=14]
[Syl:적] [Beat=1] [Sub=0] [Pitch=62] [Dur=6]
[Beat=2] [Sub=4] [Pitch=62] [Dur=2]          ← [Syl] 없음 = 같은 음절의 다음 음
[AP] [Beat=6] [Sub=0] [Dur=3]                ← 숨 (SP = 무음)
```
순서 규칙: 이벤트 앞에 (프레이즈 시작이면) [Phrase], 그다음 그 이벤트까지 지나간 마디선마다 [Bar] [Tempo].
샘플 첫 [Bar]는 첫 onset이 든 마디다(마디 중간에서 시작할 수 있다). 음이 없는 마디도 [Bar]를 낸다.
"""
from __future__ import annotations

import re

from .grid import Grid

_TOK = re.compile(r"\[(Syl):(.+?)\]|\[(\w+)(?:=([^\]]+))?\]")


def header_tokens(meta: dict, fields) -> list[str]:
    names = {"cycle": "Cycle", "akjo": "Akjo", "jangdan": "Jangdan", "tempo": "Tempo0"}
    return [f"[{names[f]}={meta.get(f) if meta.get(f) is not None else 'NA'}]" for f in fields]


def encode(phrases, grid: Grid, header: list[str], tempo_bin: float) -> tuple[list[str], dict]:
    toks = list(header)
    first = phrases[0][0]
    bar = grid.bar_of_tick(first.tick) - 1
    bars = []
    for ph in phrases:
        for n, ev in enumerate(ph):
            if n == 0:
                toks.append("[Phrase]")
            k, beat, sub = grid.position(ev.tick)
            while bar < k:
                bar += 1
                bpm = grid.bar_bpm(bar)
                bars.append(round(bpm, 2))
                toks += ["[Bar]", f"[Tempo={int(round(bpm / tempo_bin))}]"]
            if ev.kind == "note":
                if ev.first:
                    toks.append(f"[Syl:{ev.syl}]")
                toks += [f"[Beat={beat}]", f"[Sub={sub}]", f"[Pitch={ev.pitch}]", f"[Dur={ev.dur}]"]
            else:
                toks += [f"[{ev.kind}]", f"[Beat={beat}]", f"[Sub={sub}]", f"[Dur={ev.dur}]"]
    return toks, {"bar_bpm": bars}


def split_tokens(text: str) -> list[str]:
    return re.findall(r"\[[^\]]*\]", text)


def decode(toks: list[str], tpb: int) -> dict:
    """→ {"header": {..}, "events": [...]}. 이벤트 tick = 마디번호·cycle·tpb + (Beat−1)·tpb + Sub (규칙 마디 가정)."""
    header, events = {}, []
    cycle = None
    bar = -1
    phrase = 0
    pending = {}
    tempos = []

    def flush():
        if pending:
            events.append(dict(pending))
            pending.clear()

    for t in toks:
        m = _TOK.fullmatch(t)
        if not m:
            raise ValueError(f"토큰 형식 오류: {t}")
        if m.group(1):
            flush()
            pending.update(kind="note", syl=m.group(2), first=True, bar=bar, phrase=phrase)
            continue
        name, val = m.group(3), m.group(4)
        if name in ("Cycle", "Akjo", "Jangdan", "Tempo0") and bar < 0 and not events and not pending:
            header[name] = val
            if name == "Cycle":
                cycle = int(val)
            continue
        if name == "Phrase":
            flush()
            phrase += 1
        elif name == "Bar":
            flush()
            bar += 1
        elif name == "Tempo":
            tempos.append(int(val))
        elif name in ("AP", "SP"):
            flush()
            pending.update(kind=name, syl=None, first=False, bar=bar, phrase=phrase)
        elif name == "Beat":
            if "beat" in pending or not pending:
                flush()
                pending.update(kind="note", syl=None, first=False, bar=bar, phrase=phrase)
            pending["beat"] = int(val)
        elif name == "Sub":
            pending["sub"] = int(val)
        elif name == "Pitch":
            pending["pitch"] = int(val)
        elif name == "Dur":
            pending["dur"] = int(val)
        else:
            raise ValueError(f"모르는 토큰: {t}")
    flush()
    cyc = cycle or 12
    for e in events:
        e["tick"] = e["bar"] * cyc * tpb + (e["beat"] - 1) * tpb + e["sub"]
        e["phrase"] = e["phrase"] - 1
    return {"header": header, "events": events, "tempos": tempos}


def consistency(dec: dict) -> dict:
    """onset + dur == 다음 onset 이 몇 번 깨지는지(불규칙 마디에서만 깨져야 한다)."""
    ev = dec["events"]
    bad = sum(1 for a, b in zip(ev, ev[1:]) if a["tick"] + a["dur"] != b["tick"])
    return {"n_events": len(ev), "n_gap_mismatch": bad}
