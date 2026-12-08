import pytest

from tools.beatgrid import config as cfgmod
from tools.beatgrid.beatclock import BeatClock
from tools.beatgrid.index import Utterance
from tools.beatgrid.quantize import DropUtterance, quantize_utterance
from tools.beatgrid.tests.conftest import beat_segment, utt, UUID

CFG = cfgmod.Config(paths=None)          # 기본값만 쓴다
CLOCK = BeatClock.from_segment(beat_segment())   # 10.0부터 0.5 s, tick = 41.7 ms


def make_utt(start, end, syllables):
    seg, mel = utt(0, start, end, syllables=syllables)
    return Utterance(item_name=seg["item_name"], uuid=UUID, song_stem=seg["song_stem"], song_start=start,
                     song_end=end, mode="계면조", melody=mel, lyrics=None, speaker="x", contained=True)


def S(syl, *notes):
    return {"syl": syl, "start": notes[0][1], "end": notes[-1][2], "notes": [list(n) for n in notes]}


def ev(out):
    return [(e.kind, e.syl, e.on, e.dur, e.cont) for e in out.events]


def test_contiguous_notes_tile_the_utterance_without_rests():
    u = make_utt(10.0, 12.0, [S("가", (60, 0.0, 1.0)), S("나", (62, 1.0, 2.0))])
    out = quantize_utterance(u, CLOCK, CFG)
    assert (out.utt_on, out.utt_off) == (0, 48)
    assert ev(out) == [("n", "가", 0, 24, False), ("n", "나", 24, 24, False)]
    assert out.qc["n_notes_in"] == 2 and out.qc["n_onset_shifted"] == 0


def test_silence_at_edges_and_between_syllables_becomes_rests():
    u = make_utt(10.0, 12.0, [S("가", (60, 0.5, 0.9)), S("나", (62, 1.1, 1.5))])
    out = quantize_utterance(u, CLOCK, CFG)
    assert ev(out) == [("r", None, 0, 12, False), ("n", "가", 12, 10, False), ("r", None, 22, 4, False),
                       ("n", "나", 26, 10, False), ("r", None, 36, 12, False)]


def test_melisma_marks_continuation_and_absorbs_intra_syllable_gap():
    u = make_utt(10.0, 11.0, [S("가", (60, 0.0, 0.4), (62, 0.6, 1.0))])
    out = quantize_utterance(u, CLOCK, CFG)
    assert ev(out) == [("n", "가", 0, 14, False), ("n", "가", 14, 10, True)]
    assert out.qc["n_intra_syl_gaps_absorbed"] == 1


def test_sub_tick_note_is_clamped_and_next_onset_shifted():
    u = make_utt(10.0, 10.5, [S("가", (60, 0.0, 0.01), (61, 0.01, 0.5))])
    out = quantize_utterance(u, CLOCK, CFG)
    assert ev(out) == [("n", "가", 0, 1, False), ("n", "가", 1, 11, True)]
    assert out.qc["n_min_dur_clamped"] == 1 and out.qc["n_onset_shifted"] == 1


def test_cascade_beyond_max_shift_merges_notes_keeping_syllable_head():
    tiny = [(60 + i, i * 0.01, (i + 1) * 0.01) for i in range(5)] + [(70, 0.05, 0.5)]
    u = make_utt(10.0, 10.5, [S("가", *tiny)])
    out = quantize_utterance(u, CLOCK, CFG)
    assert out.qc["n_notes_merged"] >= 1
    assert len(out.events) == 6 - out.qc["n_notes_merged"]
    assert out.events[0].cont is False and all(e.cont for e in out.events[1:])
    assert out.events[-1].on + out.events[-1].dur == 12


def test_syllable_losing_its_only_note_drops_the_utterance():
    syls = [S("가", (60, 0.0, 0.02)), S("나", (62, 0.02, 0.03)), S("다", (64, 0.03, 0.04)),
            S("라", (66, 0.04, 0.05)), S("마", (68, 0.05, 1.0))]
    with pytest.raises(DropUtterance, match="syllable_lost"):
        quantize_utterance(make_utt(10.0, 11.0, syls), CLOCK, CFG)


def test_outside_clock_drops_the_utterance():
    u = make_utt(8.0, 9.0, [S("가", (60, 0.0, 1.0))])       # 2 beats before the first beat
    with pytest.raises(DropUtterance, match="outside_clock"):
        quantize_utterance(u, CLOCK, CFG)


def test_excluded_span_overlap_drops_the_utterance():
    seg = beat_segment()
    seg["excluded"] = [[10.4, 10.8]]
    clock = BeatClock.from_segment(seg)
    u = make_utt(10.0, 11.0, [S("가", (60, 0.0, 1.0))])
    with pytest.raises(DropUtterance, match="excluded_overlap"):
        quantize_utterance(u, clock, CFG, excluded=seg["excluded"])


def test_rounding_error_is_recorded_in_ms_and_bounded_by_half_tick():
    u = make_utt(10.0, 11.0, [S("가", (60, 0.0, 0.37)), S("나", (62, 0.37, 1.0))])
    out = quantize_utterance(u, CLOCK, CFG)
    assert len(out.qc["rounding_err_ms"]) == 4
    assert max(out.qc["rounding_err_ms"]) <= 0.5 / 12 * 1000 / 2 + 1e-6
