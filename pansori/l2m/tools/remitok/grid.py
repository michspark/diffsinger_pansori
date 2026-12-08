"""박 격자: 손 박(BeatClock) 위에 마디(1박 = `down`)와 마디별 템포, 그리고 시간 이벤트의 tick 양자화.

마디는 라벨의 `down`에서 온다. 첫 1박 앞·마지막 1박 뒤는 같은 주기(cycle)로 가상 마디선을 늘려 덮는다.
양자화 규칙(quantize):
- onset tick = round(박 위치 × tpb). tick은 엄격히 증가해야 한다.
- 충돌(앞 이벤트 tick 이하)하면: 쉼·멜리스마 조각은 버린다(앞 음이 이어짐). 음절 첫 음이면 앞이 쉼·멜리스마일 때
  그 앞을 버리고 자리를 차지하고, 앞도 음절 첫 음이면 한 tick 뒤로 민다(밀린 양을 기록).
- 길이 = 다음 onset − 이 onset (단선율·빈틈 없음). 마지막은 끝 시각까지(최소 1).
- 버린 뒤 같은 음절 안에서 같은 음높이가 붙으면 합치고, 같은 종류 쉼이 붙으면 합친다.
"""
from __future__ import annotations

import bisect
import collections
from dataclasses import dataclass, field

import numpy as np

from tools.beatgrid.beatclock import BeatClock


def cycle_of(clock: BeatClock) -> int:
    gaps = [b - a for a, b in zip(clock.downbeat_idx, clock.downbeat_idx[1:])]
    return collections.Counter(gaps).most_common(1)[0][0] if gaps else 12


class Grid:
    def __init__(self, clock: BeatClock, cycle: int | None = None):
        self.clock = clock
        self.tpb = clock.ticks_per_beat
        self.cycle = cycle or cycle_of(clock)
        n = len(clock.t)
        downs = clock.downbeat_idx or [0]
        starts = set(downs)
        b = downs[0] - self.cycle
        lo = -int(np.ceil(clock.extrapolate_beats)) - self.cycle
        while b > lo:
            starts.add(b)
            b -= self.cycle
        b = downs[-1] + self.cycle
        hi = n - 1 + int(np.ceil(clock.extrapolate_beats)) + self.cycle
        while b < hi:
            starts.add(b)
            b += self.cycle
        self.bar_starts = sorted(starts)          # 박 index(정수, 음수 가능)
        self.irregular_bars = sum(1 for a, c in zip(self.bar_starts, self.bar_starts[1:]) if c - a != self.cycle)

    def bar_of_tick(self, tick: int) -> int:
        beat = tick // self.tpb
        return bisect.bisect_right(self.bar_starts, beat) - 1

    def bar_start_tick(self, k: int) -> int:
        return self.bar_starts[k] * self.tpb

    def position(self, tick: int) -> tuple[int, int, int]:
        """→ (bar index, Beat 1-based, Sub)."""
        k = self.bar_of_tick(tick)
        beat = tick // self.tpb
        return k, beat - self.bar_starts[k] + 1, tick % self.tpb

    def bar_bpm(self, k: int) -> float:
        t = self.clock.t
        lo = max(0, self.bar_starts[k])
        hi = min(len(t) - 1, self.bar_starts[k + 1] if k + 1 < len(self.bar_starts) else lo + self.cycle)
        if hi <= lo:
            lo, hi = max(0, min(lo, len(t) - 2)), min(len(t) - 1, max(lo, 0) + 1)
        return float(60.0 / np.median(np.diff(t[lo:hi + 1])))


@dataclass
class QEv:
    kind: str
    tick: int
    dur: int
    syl: str | None
    pitch: int | None
    utt: str
    si: int
    on_s: float
    err_beats: float                  # 양자화 오차(박 단위, 부호 있음)
    shift: int = 0                    # 충돌로 밀린 tick
    flags: list = field(default_factory=list)

    @property
    def first(self) -> bool:
        return self.kind == "note" and self.syl is not None


def quantize(events, clock: BeatClock, max_shift: int, merge_rest_runs: bool = False):
    """시간 이벤트 → QEv 목록과 qc. OutsideClock은 호출자가 잡는다."""
    tpb = clock.ticks_per_beat
    qc = collections.Counter()
    out: list[QEv] = []
    for ev in events:
        b = clock.to_beat(ev.on)
        t0 = int(round(b * tpb))
        t = t0
        if out and t <= out[-1].tick:
            prev = out[-1]
            if not ev.first:
                qc["dropped_rest" if ev.kind != "note" else "dropped_piece"] += 1
                continue
            if not prev.first:
                out.pop()
                qc["replaced_prev"] += 1
                if out and t <= out[-1].tick:
                    t = out[-1].tick + 1
            else:
                t = prev.tick + 1
        q = QEv(ev.kind, t, 0, ev.syl, ev.pitch, ev.utt, ev.si, ev.on, b - t / tpb, t - t0, list(ev.flags))
        if q.shift > 0:
            qc["shifted"] += 1
            qc["shift_ticks"] += q.shift
            if q.shift > max_shift:
                q.flags.append("shift_exceeded")
                qc["shift_exceeded"] += 1
        out.append(q)
    if not out:
        return out, dict(qc)
    end_tick = int(round(clock.to_beat(events[-1].off) * tpb))
    for a, c in zip(out, out[1:]):
        a.dur = c.tick - a.tick
    out[-1].dur = max(1, end_tick - out[-1].tick)
    # 합치기
    merged: list[QEv] = []
    for q in out:
        p = merged[-1] if merged else None
        if p and q.kind == "note" and not q.first and p.kind == "note" and p.si == q.si and p.utt == q.utt \
                and p.pitch == q.pitch:
            p.dur += q.dur
            qc["merged_same_pitch"] += 1
            continue
        if p and q.kind != "note" and p.kind != "note" and (q.kind == p.kind or merge_rest_runs):
            if q.kind != p.kind:
                p.kind = "AP" if "AP" in (p.kind, q.kind) else p.kind
            p.dur += q.dur
            qc["merged_rest"] += 1
            continue
        merged.append(q)
    return merged, dict(qc)
