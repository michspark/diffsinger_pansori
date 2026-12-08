import pytest

from tools.beatgrid import chunk, config as cfgmod, index
from tools.beatgrid.beatclock import BeatClock
from tools.beatgrid.tests.conftest import beat_segment, UUID

CLOCK = BeatClock.from_segment(beat_segment())          # 10.0 s + 0.5 s × 60 간격 = 5마디, 마디 tick 0,144,...,720


def cfg(**kw):
    c = cfgmod.Config(paths=None)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def S(syl, *notes):
    return {"syl": syl, "start": notes[0][1], "end": notes[-1][2], "notes": [list(n) for n in notes]}


def load(corpus):
    c = corpus.write()
    utts = index.load_utterances(c)
    clocks = index.load_clocks(c)
    key = next(iter(clocks))
    groups = index.assign_to_segments(utts, clocks, c.containment_tol_s)
    return groups[key], clocks[key]["clock"]


def test_runs_break_on_unusable_mode_change_and_big_gap(corpus):
    corpus.add_beats()
    corpus.add_utt(0, 10.0, 12.0)
    corpus.add_utt(1, 12.0, 14.0, qc_pass=False)          # unusable (strict)
    corpus.add_utt(2, 14.0, 16.0)
    corpus.add_utt(3, 16.0, 18.0, mode="우조")             # mode change
    corpus.add_utt(4, 18.0, 20.0, mode="우조")
    corpus.add_utt(5, 23.0, 25.0, mode="우조")             # 3 s = 6 beats gap > 4
    corpus.add_utt(6, 25.5, 27.0, mode="우조")             # 1 beat gap: same run
    utts, clock = load(corpus)
    runs, counters = chunk.build_runs(utts, clock, cfg(qc_mode="strict"))
    assert [[u.item_name[-4:] for u, _ in r.items] for r in runs] == [["0000"], ["0002"], ["0003", "0004"], ["0005", "0006"]]
    assert counters["break_unusable"] == 1 and counters["break_mode"] == 1 and counters["break_gap"] == 1
    rests = [e for e in runs[-1].events() if e.kind == "r"]
    assert [(r.on, r.dur) for r in rests] == [(360, 12)]                               # inter-utterance gap is a rest


def test_utterance_boundary_overlap_without_note_overlap_is_clamped(corpus):
    corpus.add_beats()
    corpus.add_utt(0, 10.0, 12.1, syllables=[S("가", (60, 0.0, 1.9))])
    corpus.add_utt(1, 12.0, 14.0, syllables=[S("나", (62, 0.2, 2.0))])
    utts, clock = load(corpus)
    runs, counters = chunk.build_runs(utts, clock, cfg())
    assert len(runs) == 1
    ev = runs[0].events()
    cur = ev[0].on
    for e in ev:
        assert e.on == cur
        cur = e.off
    assert cur == 96 and counters["utt_overlap_clamped"] == 1


def test_note_overlap_between_utterances_breaks_the_run(corpus):
    corpus.add_beats()
    corpus.add_utt(0, 10.0, 12.3, syllables=[S("가", (60, 0.0, 2.3))])
    corpus.add_utt(1, 12.0, 14.0, syllables=[S("나", (62, 0.0, 2.0))])
    utts, clock = load(corpus)
    runs, counters = chunk.build_runs(utts, clock, cfg())
    assert len(runs) == 2 and counters["break_note_overlap"] == 1


def test_coverable_bars_bounded_by_neighbours_and_run_span(corpus):
    corpus.add_beats()
    corpus.add_utt(0, 10.0, 10.8, melody=False)            # opaque, ends at tick 19
    corpus.add_utt(1, 11.0, 18.0)
    corpus.add_utt(2, 18.0, 25.0)
    corpus.add_utt(3, 26.0, 28.0, melody=False)            # opaque, starts at tick 384
    utts, clock = load(corpus)
    runs, _ = chunk.build_runs(utts, clock, cfg())
    assert len(runs) == 1
    assert chunk.coverable_bars(runs[0], clock, utts) == [1]          # bar 0 blocked by the lead-in, bar 2 by the follower
    # without neighbours: bars intersecting the run span [24, 360) → 0, 1, 2 (bars 3-4 would be pure rest)
    alone = [u for u in utts if u.melody is not None]
    assert chunk.coverable_bars(runs[0], clock, alone) == [0, 1, 2]


@pytest.mark.parametrize("n, want", [(5, [3, 2]), (9, [3, 3, 3]), (1, [1]), (8, [4, 4]), (4, [4]), (6, [3, 3]), (7, [4, 3])])
def test_partition_is_even(n, want):
    assert chunk.partition(n, 4) == want


def test_cut_moves_to_nearest_syllable_boundary_tie_goes_later(corpus):
    corpus.add_beats()
    corpus.add_utt(0, 10.0, 22.0, syllables=[S("가", (60, 0.0, 5.5)), S("나", (62, 5.5, 6.5)), S("다", (64, 6.5, 12.0))])
    utts, clock = load(corpus)
    runs, _ = chunk.build_runs(utts, clock, cfg())
    chunks = chunk.make_chunks(runs[0], [0, 1], clock, cfg(max_bars=1))
    assert [(c.bar_start, c.bar_end) for c in chunks] == [(0, 1), (1, 2)]
    a, b = chunks
    assert (a.tick0_abs, a.n_ticks) == (0, 156) and (b.tick0_abs, b.n_ticks) == (156, 132)
    assert a.cut_offset_end == 12 and b.cut_offset_start == 12
    assert [e.syl for e in a.events if e.kind == "n"] == ["가", "나"]
    assert [(e.on, e.dur) for e in b.events] == [(0, 132)]            # rebased
    assert all(e.pos == (b.tick0_abs + e.on) % 12 for e in b.events)


def test_cut_inside_a_rest_splits_the_rest(corpus):
    corpus.add_beats()
    corpus.add_utt(0, 10.0, 22.0, syllables=[S("가", (60, 0.0, 5.0)), S("나", (62, 7.0, 12.0))])
    utts, clock = load(corpus)
    runs, _ = chunk.build_runs(utts, clock, cfg())
    a, b = chunk.make_chunks(runs[0], [0, 1], clock, cfg(max_bars=1))
    assert [(e.kind, e.on, e.dur) for e in a.events] == [("n", 0, 120), ("r", 120, 24)]
    assert [(e.kind, e.on, e.dur) for e in b.events] == [("r", 0, 24), ("n", 24, 120)]
    assert a.cut_offset_end == 0 and b.n_ticks == 144


def test_chunks_for_segment_fills_bar_edges_with_rests_and_counts_syllables(corpus):
    corpus.add_beats()
    corpus.add_utt(0, 11.0, 13.0, text="가나")
    corpus.add_utt(1, 13.0, 15.5, text="다라마")
    utts, clock = load(corpus)
    chunks, counters = chunk.chunks_for_segment(utts, clock, cfg(min_bars=1))
    assert len(chunks) == 1
    c = chunks[0]
    assert (c.bar_start, c.bar_end, c.tick0_abs, c.n_ticks) == (0, 1, 0, 144)
    assert c.events[0].kind == "r" and c.events[0].dur == 24          # 10.0-11.0 lead-in
    assert c.events[-1].kind == "r" and c.events[-1].off == 144        # 15.5-16.0 tail
    assert [e.syl for e in c.events if e.kind == "n" and not e.cont] == list("가나다라마")
    assert [u.item_name[-4:] for u in c.utterances] == ["0000", "0001"]
    assert counters["chunks"] == 1


def test_cut_on_a_boundary_inside_a_melisma_moves_to_the_syllable_edge(corpus):
    corpus.add_beats()
    corpus.add_utt(0, 10.0, 22.0, syllables=[S("가", (60, 0.0, 6.0), (62, 6.0, 7.0)), S("나", (64, 7.0, 12.0))])
    utts, clock = load(corpus)
    runs, _ = chunk.build_runs(utts, clock, cfg())
    a, b = chunk.make_chunks(runs[0], [0, 1], clock, cfg(max_bars=1))
    assert b.tick0_abs == 168 and b.events[0].cont is False
    assert [e.syl for e in a.events if e.kind == "n"] == ["가", "가"]


def test_chunk_left_with_no_notes_after_cutting_is_dropped(corpus):
    corpus.add_beats()
    corpus.add_utt(0, 10.0, 20.0, syllables=[S("가", (60, 5.95, 7.0)), S("나", (62, 7.0, 10.0))])
    utts, clock = load(corpus)
    chunks, counters = chunk.chunks_for_segment(utts, clock, cfg(max_bars=1, min_bars=1))
    assert counters["chunks_empty"] == 1
    assert [(c.tick0_abs, c.n_ticks) for c in chunks] == [(143, 145)]
    assert [e.syl for e in chunks[0].events if e.kind == "n"] == ["가", "나"]


def test_window_spans_off_is_partition():
    assert chunk.window_spans(10, [4, 3, 3], 0) == [(10, 14, False), (14, 17, False), (17, 20, False)]


def test_window_spans_stride1_adds_shifted_same_size_windows():
    got = chunk.window_spans(0, [4, 3, 3], 1)
    base = [s for s in got if not s[2]]
    aug = [s for s in got if s[2]]
    assert base == [(0, 4, False), (4, 7, False), (7, 10, False)]
    # 4마디 창은 1·2·3, 3마디 창은 5·6, 마지막 3마디 묶음은 끝(10)을 넘으므로 없음
    assert aug == [(1, 5, True), (2, 6, True), (3, 7, True), (5, 8, True), (6, 9, True)]
    assert len({s[0] for s in got}) == len(got)          # 시작 마디가 모두 달라 chunk_id가 겹치지 않는다
