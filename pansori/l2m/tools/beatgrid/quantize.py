"""발화 하나의 음표를 박 시계 위의 tick 이벤트로. 세그먼트 절대 tick을 돌려준다.

규칙(계획 §4 양자화): 반올림 → 단조 패스(밀기·최소 1 tick) → 밀린 양이 max_onset_shift_ticks를 넘으면 병합 →
음절 안 gap 흡수 → 음절 사이·양끝 gap은 rest. 결과는 [utt_on, utt_off)를 빈틈 없이 덮는다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .beatclock import BeatClock, OutsideClock
from .config import Config
from .index import Utterance


class DropUtterance(Exception):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(reason if not detail else f"{reason}: {detail}")
        self.reason = reason


@dataclass
class NoteEvent:
    kind: str                     # "n" 음표 | "r" 쉼
    on: int                       # 세그먼트 절대 tick
    dur: int
    syl: str | None = None
    cont: bool = False            # 같은 음절의 2번째 이후 음표(멜리스마)
    midi: int | None = None
    syl_idx: int | None = None
    note_idx: int | None = None
    utt: str | None = None
    on_sec: float | None = None   # 원래 시각(곡 절대 초)
    off_sec: float | None = None
    pos: int | None = None        # 박 내 위치(청크로 재기준할 때 채움)

    @property
    def off(self) -> int:
        return self.on + self.dur


@dataclass
class UttEvents:
    item_name: str
    utt_on: int
    utt_off: int
    events: list[NoteEvent]
    qc: dict = field(default_factory=dict)


@dataclass
class _Note:
    si: int
    ni: int
    midi: int
    s: float
    e: float
    on_f: float
    off_f: float
    on: int
    off: int
    on0: int                      # 반올림 직후 onset(밀림 측정 기준)


def quantize_utterance(utt: Utterance, clock: BeatClock, cfg: Config, excluded=()) -> UttEvents:
    tpb = cfg.ticks_per_beat
    mel = utt.melody
    if mel is None:
        raise DropUtterance("no_melody_row")
    raw = []
    for si, syl in enumerate(mel["syllables"]):
        for ni, (midi, s, e) in enumerate(syl["notes"]):
            raw.append((si, ni, int(midi), utt.song_start + float(s), utt.song_start + float(e)))
    if not raw:
        raise DropUtterance("no_notes")
    raw.sort(key=lambda r: (r[3], r[0], r[1]))

    def beat_tick(sec: float) -> float:
        return clock.to_beat(sec) * tpb

    try:
        utt_on_f, utt_off_f = beat_tick(utt.song_start), beat_tick(utt.song_end)
        notes = []
        for si, ni, midi, s, e in raw:
            on_f, off_f = beat_tick(s), beat_tick(e)
            on, off = int(round(on_f)), int(round(off_f))
            notes.append(_Note(si, ni, midi, s, e, on_f, off_f, on, off, on))
    except OutsideClock as exc:
        raise DropUtterance("outside_clock", str(exc)) from exc

    for a, b in excluded or ():
        for n in notes:
            lo, hi = max(n.s, float(a)), min(n.e, float(b))
            if hi > lo:
                try:
                    if beat_tick(hi) - beat_tick(lo) > 1.0:
                        raise DropUtterance("excluded_overlap", f"{lo:.3f}-{hi:.3f}")
                except OutsideClock:
                    raise DropUtterance("excluded_overlap")

    rounding_err_ms = []
    for n in notes:
        rounding_err_ms.append(abs(clock.tick_to_sec(n.on) - n.s) * 1000)
        rounding_err_ms.append(abs(clock.tick_to_sec(n.off) - n.e) * 1000)

    # 단조 패스 + 연쇄 가드
    out: list[_Note] = []
    n_shift = n_clamp = n_merged = 0
    for n in notes:
        if out and n.on < out[-1].off:
            shift = out[-1].off - n.on0
            if shift > cfg.max_onset_shift_ticks:
                prev = out[-1]
                if (n.off_f - n.on_f) < (prev.off - prev.on):
                    prev.off = max(prev.off, n.off)
                    n_merged += 1
                    continue
                out.pop()
                n_merged += 1
                n.on = prev.on
                n.off = max(n.off, prev.off)
            else:
                n.on = out[-1].off
                n_shift += 1
        if n.off < n.on + 1:
            n.off = n.on + 1
            n_clamp += 1
        out.append(n)

    had_notes = {si for si, *_ in raw}
    survived = {n.si for n in out}
    lost = sorted(had_notes - survived)
    if lost:
        raise DropUtterance("syllable_lost", f"syllables {lost}")

    # 음절 안 gap 흡수
    n_absorbed = 0
    for a, b in zip(out, out[1:]):
        if a.si == b.si and b.on > a.off:
            a.off = b.on
            n_absorbed += 1

    utt_on = min(int(round(utt_on_f)), out[0].on)
    utt_off = max(int(round(utt_off_f)), out[-1].off)

    # 이벤트 + 쉼
    events: list[NoteEvent] = []
    seen: set[int] = set()
    cursor = utt_on
    n_small_gaps = 0

    def push_gap(upto: int):
        nonlocal cursor, n_small_gaps
        gap = upto - cursor
        if gap <= 0:
            return
        if gap >= cfg.min_rest_ticks:
            events.append(NoteEvent("r", cursor, gap, utt=utt.item_name))
        else:
            if events:
                events[-1].dur += gap
            n_small_gaps += 1
        cursor = upto

    for n in out:
        push_gap(n.on)
        cont = n.si in seen
        seen.add(n.si)
        events.append(NoteEvent("n", n.on, n.off - n.on, syl=mel["syllables"][n.si]["syl"], cont=cont,
                                midi=n.midi, syl_idx=n.si, note_idx=n.ni, utt=utt.item_name,
                                on_sec=n.s, off_sec=n.e))
        cursor = n.off
    push_gap(utt_off)

    qc = {"n_notes_in": len(notes), "n_notes_merged": n_merged, "n_min_dur_clamped": n_clamp,
          "n_onset_shifted": n_shift, "n_intra_syl_gaps_absorbed": n_absorbed, "n_small_gaps_absorbed": n_small_gaps,
          "n_syl_no_note": sum(1 for s in mel["syllables"] if not s["notes"]),
          "rounding_err_ms": rounding_err_ms}
    return UttEvents(utt.item_name, utt_on, utt_off, events, qc)
