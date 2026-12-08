"""run(연속 usable 발화) → 덮을 수 있는 마디 → 마디 경계에서 자른 청크(계획 §4 청크).

청크 안 이벤트는 tick0_abs 기준으로 재기준되고 [0, n_ticks)를 빈틈 없이 덮는다. 마디 경계가 음표 안에 떨어지면
그 음절의 시작/끝 중 가까운 쪽으로 절단점을 옮긴다(동률이면 뒤쪽). 쉼 안이면 그대로 자른다.
"""
from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field, replace

from .beatclock import BeatClock
from .config import Config
from .index import Utterance, usable_reason
from .quantize import DropUtterance, NoteEvent, UttEvents, quantize_utterance


@dataclass
class Run:
    items: list[tuple[Utterance, UttEvents]] = field(default_factory=list)
    mode: str = ""

    @property
    def start_tick(self) -> int:
        return self.items[0][1].utt_on

    @property
    def end_tick(self) -> int:
        return self.items[-1][1].utt_off

    def note_span(self) -> tuple[int, int]:
        notes = [e for _, ue in self.items for e in ue.events if e.kind == "n"]
        return min(e.on for e in notes), max(e.off for e in notes)

    def events(self) -> list[NoteEvent]:
        """발화 이벤트를 이어 붙이고 발화 사이 빈 tick은 rest로 채운다."""
        out: list[NoteEvent] = []
        cursor = None
        for _, ue in self.items:
            if cursor is not None and ue.utt_on > cursor:
                out.append(NoteEvent("r", cursor, ue.utt_on - cursor))
            out.extend(ue.events)
            cursor = ue.utt_off
        return out


@dataclass
class ChunkDraft:
    run: Run
    bar_start: int
    bar_end: int                      # 끝 미포함 마디 index
    tick0_abs: int
    n_ticks: int
    bar_tick0_abs: int
    bar_end_tick_abs: int
    events: list[NoteEvent]
    utterances: list[Utterance]
    aug: bool = False                 # sliding window로 추가된 겹치는 창(train 전용)

    @property
    def n_bars(self) -> int:
        return self.bar_end - self.bar_start

    @property
    def cut_offset_start(self) -> int:
        return self.tick0_abs - self.bar_tick0_abs

    @property
    def cut_offset_end(self) -> int:
        return self.tick0_abs + self.n_ticks - self.bar_end_tick_abs


# ---------------------------------------------------------------- runs

def _trim_tail(ue: UttEvents, new_off: int) -> None:
    kept = []
    for e in ue.events:
        if e.on >= new_off:
            continue
        if e.off > new_off:
            e.dur = new_off - e.on
        kept.append(e)
    ue.events = kept
    ue.utt_off = new_off


def _trim_head(ue: UttEvents, new_on: int) -> None:
    kept = []
    for e in ue.events:
        if e.off <= new_on:
            continue
        if e.on < new_on:
            e.dur = e.off - new_on
            e.on = new_on
        kept.append(e)
    ue.events = kept
    ue.utt_on = new_on


def build_runs(utts: list[Utterance], clock: BeatClock, cfg: Config, excluded=()) -> tuple[list[Run], collections.Counter]:
    tpb = cfg.ticks_per_beat
    runs: list[Run] = []
    cur: Run | None = None
    counters: collections.Counter = collections.Counter()

    def close():
        nonlocal cur
        if cur is not None and cur.items:
            runs.append(cur)
        cur = None

    for u in utts:
        reason = None if u.contained else "opaque"
        if reason is None:
            reason = usable_reason(u, cfg.qc_mode, cfg.modes_kept)
        ue = None
        if reason is None:
            try:
                ue = quantize_utterance(u, clock, cfg, excluded=excluded)
            except DropUtterance as exc:
                reason = exc.reason
        if reason is not None:
            counters[f"drop_{reason}"] += 1
            if cur is not None:
                counters["break_unusable"] += 1
            close()
            continue
        counters["usable"] += 1
        if cur is not None:
            prev_ue = cur.items[-1][1]
            prev_last_off = max(e.off for e in prev_ue.events if e.kind == "n")
            first_on = min(e.on for e in ue.events if e.kind == "n")
            why = None
            if u.mode != cur.mode:
                why = "mode"
            elif ue.utt_on - prev_ue.utt_off > cfg.max_gap_beats * tpb:
                why = "gap"
            elif first_on < prev_last_off:
                why = "note_overlap"
            if why is not None:
                counters[f"break_{why}"] += 1
                close()
            elif ue.utt_on < prev_ue.utt_off:
                boundary = max(prev_last_off, ue.utt_on)
                _trim_tail(prev_ue, boundary)
                if ue.utt_on < boundary:
                    _trim_head(ue, boundary)
                counters["utt_overlap_clamped"] += 1
        if cur is None:
            cur = Run([], u.mode)
        cur.items.append((u, ue))
    close()
    counters["runs"] = len(runs)
    return runs, counters


# ---------------------------------------------------------------- bars

def _clamped_tick(clock: BeatClock, sec: float) -> int:
    sec = min(max(sec, float(clock.t[0])), float(clock.t[-1]))
    return clock.to_tick(sec)


def coverable_bars(run: Run, clock: BeatClock, all_utts: list[Utterance]) -> list[int]:
    """run이 덮을 수 있는 마디 index. 이웃 non-run 발화(opaque·unusable)의 바깥쪽 경계와 run의 음표 범위로 한정한다."""
    in_run = {u.item_name for u, _ in run.items}
    first_start = run.items[0][0].song_start
    last_start = run.items[-1][0].song_start
    span_lo = 0
    span_hi = clock.last_tick
    for u in all_utts:
        if u.item_name in in_run:
            continue
        if u.song_start < first_start:
            span_lo = max(span_lo, _clamped_tick(clock, u.song_end))
        elif u.song_start >= last_start:
            span_hi = min(span_hi, _clamped_tick(clock, u.song_start))
    note_lo, note_hi = run.note_span()
    bars = []
    for k in range(len(clock.bars)):
        a, b = clock.bar_tick(k), clock.bar_end_tick(k)
        if a >= span_lo and b <= span_hi and b > note_lo and a < note_hi:
            bars.append(k)
    return bars


def partition(n: int, max_bars: int) -> list[int]:
    m = math.ceil(n / max_bars)
    base, rem = divmod(n, m)
    return [base + 1] * rem + [base] * (m - rem)


def contiguous_groups(bars: list[int]) -> list[list[int]]:
    groups: list[list[int]] = []
    for k in bars:
        if groups and k == groups[-1][-1] + 1:
            groups[-1].append(k)
        else:
            groups.append([k])
    return groups


# ---------------------------------------------------------------- cuts

def _syllable_bounds(events: list[NoteEvent], e: NoteEvent) -> tuple[int, int]:
    same = [x for x in events if x.kind == "n" and x.utt == e.utt and x.syl_idx == e.syl_idx]
    return min(x.on for x in same), max(x.off for x in same)


def cut_at(events: list[NoteEvent], target: int) -> int:
    """target이 쉼 안이거나 음절의 첫 음표 시작과 일치하면 그대로. 음표 안(멜리스마 내부 경계 포함)이면 음절 양끝 중 가까운 쪽(동률은 뒤)."""
    for e in events:
        if e.on <= target < e.off:
            if e.kind == "r" or (e.on == target and not e.cont):
                return target
            lo, hi = _syllable_bounds(events, e)
            return lo if target - lo < hi - target else hi
    return target


def _slice(events: list[NoteEvent], lo: int, hi: int) -> list[NoteEvent]:
    """[lo, hi)를 덮는 이벤트 사본. 걸치는 이벤트는 쉼이어야 하며 잘라 넣고, 비는 양끝은 쉼으로 채운다."""
    out: list[NoteEvent] = []
    cursor = lo
    for e in events:
        if e.off <= lo or e.on >= hi:
            continue
        a, b = max(e.on, lo), min(e.off, hi)
        if (a, b) != (e.on, e.off) and e.kind != "r":
            raise AssertionError(f"절단점이 음표 안에 있습니다: {e} vs [{lo},{hi})")
        if a > cursor:
            out.append(NoteEvent("r", cursor, a - cursor))
        out.append(replace(e, on=a, dur=b - a))
        cursor = b
    if cursor < hi:
        out.append(NoteEvent("r", cursor, hi - cursor))
    # 이웃한 쉼은 하나로(발화 꼬리 쉼 + 마디 채움 쉼 등)
    merged: list[NoteEvent] = []
    for e in out:
        if merged and e.kind == "r" and merged[-1].kind == "r":
            merged[-1] = replace(merged[-1], dur=merged[-1].dur + e.dur)
        else:
            merged.append(e)
    return merged


def window_spans(first_bar: int, sizes: list[int], stride: int) -> list[tuple[int, int, bool]]:
    """균등 분할 청크 (시작, 끝, False) + stride>0이면 각 청크 시작에서 stride마디씩 민 같은 길이 창 (시작, 끝, True).
    창은 연속 마디 묶음 끝을 넘지 않는다. 시작 마디가 모두 달라서 chunk_id(시작 마디)가 겹치지 않는다."""
    bounds = [first_bar]
    for s in sizes:
        bounds.append(bounds[-1] + s)
    spans = [(bounds[j], bounds[j + 1], False) for j in range(len(sizes))]
    if stride > 0:
        for j, s in enumerate(sizes):
            for d in range(stride, s, stride):
                lo = bounds[j] + d
                if lo + s <= bounds[-1]:
                    spans.append((lo, lo + s, True))
    return sorted(spans)


def make_chunks(run: Run, bars: list[int], clock: BeatClock, cfg: Config,
                counters: collections.Counter | None = None) -> list[ChunkDraft]:
    """연속 마디 목록을 max_bars 이하로 균등 분할하고, 각 경계에서 자른다. 절단 뒤 음표가 없는 청크는 버린다.
    cfg.window_stride > 0이면 겹치는 창(aug)을 더한다(window_spans)."""
    if not bars:
        return []
    events = run.events()
    sizes = partition(len(bars), cfg.max_bars)
    spans = window_spans(bars[0], sizes, getattr(cfg, "window_stride", 0))
    nominal_of = lambda k: clock.bar_tick(k) if k < len(clock.bars) else clock.bar_end_tick(k - 1)
    utt_by_name = {u.item_name: u for u, _ in run.items}
    chunks = []
    for b_lo, b_hi, aug in spans:
        lo, hi = cut_at(events, nominal_of(b_lo)), cut_at(events, nominal_of(b_hi))
        if hi <= lo:
            continue
        sliced = []
        if not any(e.kind == "n" for e in _slice(events, lo, hi)):
            if counters is not None:
                counters["chunks_empty"] += 1
            continue
        for e in _slice(events, lo, hi):
            e2 = replace(e, on=e.on - lo)
            e2.pos = (lo + e2.on) % cfg.ticks_per_beat
            sliced.append(e2)
        names = []
        for e in sliced:
            if e.kind == "n" and e.utt not in names:
                names.append(e.utt)
        chunks.append(ChunkDraft(run, b_lo, b_hi, lo, hi - lo, nominal_of(b_lo), nominal_of(b_hi),
                                 sliced, [utt_by_name[n] for n in names], aug))
    return chunks


def chunks_for_segment(utts: list[Utterance], clock: BeatClock, cfg: Config, excluded=()
                       ) -> tuple[list[ChunkDraft], collections.Counter]:
    runs, counters = build_runs(utts, clock, cfg, excluded)
    chunks: list[ChunkDraft] = []
    for run in runs:
        bars = coverable_bars(run, clock, utts)
        counters["bars_coverable"] += len(bars)
        for group in contiguous_groups(bars):
            chunks.extend(make_chunks(run, group, clock, cfg, counters))
    counters["chunks"] = len(chunks)
    return chunks, counters
