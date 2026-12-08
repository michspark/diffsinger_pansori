import pytest

from tools.beatgrid.beatclock import BeatClock, OutsideClock


def seg(times, downs, start=None, end=None):
    beats = [{"t": t, "down": d} for t, d in zip(times, downs)]
    return {"id": "0000000", "start": times[0] if start is None else start,
            "end": (times[-1] + 0.4) if end is None else end, "status": "done",
            "source": "madmom", "beats": beats, "excluded": []}


def regular(n_beats=13, dt=0.5, t0=10.0, bar=12):
    times = [t0 + i * dt for i in range(n_beats)]
    downs = [i % bar == 0 for i in range(n_beats)]
    return seg(times, downs)


def test_interpolates_seconds_to_fractional_beats_and_ticks():
    c = BeatClock.from_segment(regular())
    assert c.to_beat(10.0) == pytest.approx(0.0)
    assert c.to_beat(10.25) == pytest.approx(0.5)
    assert c.to_beat(15.5) == pytest.approx(11.0)
    assert c.to_tick(10.25) == 6
    assert c.tick_to_sec(6) == pytest.approx(10.25)
    assert c.tick_to_sec(c.to_tick(13.37)) == pytest.approx(13.37, abs=0.5 / 12 / 2)


def test_extrapolates_at_most_one_beat_each_side():
    c = BeatClock.from_segment(regular())
    assert c.to_beat(9.75) == pytest.approx(-0.5)
    assert c.to_beat(16.4) == pytest.approx(12.8)
    with pytest.raises(OutsideClock):
        c.to_beat(9.4)
    with pytest.raises(OutsideClock):
        c.to_beat(16.6)


def test_bars_come_from_down_flags():
    c = BeatClock.from_segment(regular(n_beats=25))
    assert c.downbeat_idx == [0, 12, 24]
    assert c.bars == [(0, 12), (12, 24)]
    assert c.beats_per_bar == [12, 12]
    assert c.bar_tick(0) == 0 and c.bar_tick(1) == 144
    assert not c.irregular


def test_thirteen_beat_bar_is_kept_and_flagged():
    times = [10.0 + i * 0.5 for i in range(14)]
    downs = [i in (0, 13) for i in range(14)]
    c = BeatClock.from_segment(seg(times, downs))
    assert c.bars == [(0, 13)]
    assert c.beats_per_bar == [13]
    assert c.irregular


def test_pickup_beats_belong_to_no_bar():
    times = [10.0 + i * 0.5 for i in range(16)]
    downs = [i in (2, 14) for i in range(16)]
    c = BeatClock.from_segment(seg(times, downs))
    assert c.bars == [(2, 14)]
    assert c.bar_of_tick(0) is None
    assert c.bar_of_tick(2 * 12) == 0
    assert c.bar_of_tick(14 * 12) is None


def test_duplicate_beats_are_merged_keeping_down():
    times = [10.0, 10.5, 11.0, 11.025, 11.5, 12.0]
    downs = [True, False, False, True, False, False]
    c = BeatClock.from_segment(seg(times, downs))
    assert c.n_merged == 1
    assert list(c.t) == [10.0, 10.5, 11.0, 11.5, 12.0]
    assert c.downbeat_idx == [0, 2]


def test_tempo_statistics_over_tick_range():
    times = [10.0, 10.5, 11.0, 11.6, 12.2]
    c = BeatClock.from_segment(seg(times, [True, False, False, False, False]))
    med, lo, hi = c.tempo_bpm(0, 4 * 12)
    assert lo == pytest.approx(100.0) and hi == pytest.approx(120.0)
    assert med == pytest.approx(110.0)
    assert c.last_tick == 48
