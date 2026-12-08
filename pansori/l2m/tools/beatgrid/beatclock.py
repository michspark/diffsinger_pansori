"""박 시계: 손으로 찍은 박 열(초) ↔ 실수 박 ↔ tick. 마디는 `down` 플래그에서만 온다.

Compound Word Transformer가 madmom 박 사이를 tick으로 선형 보간한 방식과 같다. 양끝은 인접 박 간격으로
최대 `extrapolate_beats`만큼 외삽하고, 그 밖은 OutsideClock이다.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field

import numpy as np


class OutsideClock(ValueError):
    """박 시계가 덮지 않는 시각."""


@dataclass
class BeatClock:
    t: np.ndarray                      # 박 시각(초), 오름차순, 중복 제거됨
    down: list                         # 박마다 1박 여부
    seg_start: float
    seg_end: float
    ticks_per_beat: int = 12
    extrapolate_beats: float = 1.0
    n_merged: int = 0
    downbeat_idx: list = field(init=False)
    bars: list = field(init=False)     # [(start_idx, end_idx)] 연속 down 쌍

    def __post_init__(self):
        if len(self.t) < 2:
            raise ValueError("박이 2개 이상 있어야 합니다")
        self.downbeat_idx = [i for i, d in enumerate(self.down) if d]
        self.bars = list(zip(self.downbeat_idx, self.downbeat_idx[1:]))

    # ---- 생성 ----
    @classmethod
    def from_segment(cls, seg: dict, ticks_per_beat: int = 12, dedup_s: float = 0.1,
                     extrapolate_beats: float = 1.0) -> "BeatClock":
        beats = sorted(seg["beats"], key=lambda b: b["t"])
        times: list[float] = []
        downs: list[bool] = []
        merged = 0
        for b in beats:
            if times and b["t"] - times[-1] < dedup_s:
                downs[-1] = downs[-1] or bool(b.get("down"))
                merged += 1
                continue
            times.append(float(b["t"]))
            downs.append(bool(b.get("down")))
        return cls(np.asarray(times, dtype=float), downs, float(seg["start"]), float(seg["end"]),
                   ticks_per_beat, extrapolate_beats, merged)

    # ---- 변환 ----
    def to_beat(self, sec: float) -> float:
        n = len(self.t)
        i = int(np.searchsorted(self.t, sec, side="right")) - 1
        i = min(max(i, 0), n - 2)
        beat = i + (sec - self.t[i]) / (self.t[i + 1] - self.t[i])
        if beat < -self.extrapolate_beats - 1e-9 or beat > n - 1 + self.extrapolate_beats + 1e-9:
            raise OutsideClock(f"{sec:.3f}s is {beat:.2f} beats, outside [{-self.extrapolate_beats}, "
                               f"{n - 1 + self.extrapolate_beats}]")
        return float(beat)

    def to_tick(self, sec: float) -> int:
        return int(round(self.to_beat(sec) * self.ticks_per_beat))

    def tick_to_sec(self, tick: float) -> float:
        beat = tick / self.ticks_per_beat
        n = len(self.t)
        i = int(np.floor(beat))
        i = min(max(i, 0), n - 2)
        return float(self.t[i] + (beat - i) * (self.t[i + 1] - self.t[i]))

    # ---- 마디 ----
    @property
    def beats_per_bar(self) -> list[int]:
        return [e - s for s, e in self.bars]

    @property
    def irregular(self) -> bool:
        return any(b != 12 for b in self.beats_per_bar)

    def bar_tick(self, k: int) -> int:
        return self.bars[k][0] * self.ticks_per_beat

    def bar_end_tick(self, k: int) -> int:
        return self.bars[k][1] * self.ticks_per_beat

    def bar_of_tick(self, tick: int):
        """tick이 속한 마디 index, 어느 마디에도 안 속하면 None."""
        if not self.bars:
            return None
        starts = [s * self.ticks_per_beat for s, _ in self.bars]
        k = bisect.bisect_right(starts, tick) - 1
        if k < 0 or tick >= self.bar_end_tick(k):
            return None
        return k

    @property
    def last_tick(self) -> int:
        return (len(self.t) - 1) * self.ticks_per_beat

    def beat_time(self, idx: int) -> float:
        """박 index의 시각. 범위 밖은 양끝 간격으로 외삽."""
        return self.tick_to_sec(idx * self.ticks_per_beat)

    # ---- 템포 ----
    def tempo_bpm(self, tick_a: int, tick_b: int) -> tuple[float, float, float]:
        """[tick_a, tick_b)와 겹치는 박 간격들의 60/Δt (median, min, max)."""
        tpb = self.ticks_per_beat
        lo = max(0, int(np.floor(tick_a / tpb)))
        hi = min(len(self.t) - 1, int(np.ceil(tick_b / tpb)))
        if hi <= lo:
            lo, hi = max(0, min(lo, len(self.t) - 2)), max(1, min(lo + 1, len(self.t) - 1))
        bpm = 60.0 / np.diff(self.t[lo:hi + 1])
        return float(np.median(bpm)), float(bpm.min()), float(bpm.max())
