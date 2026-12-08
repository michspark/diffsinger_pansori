import os
import struct

import pytest

from tools.beatgrid.beatclock import BeatClock
from tools.remitok import boundary, sources, tokens
from tools.remitok.align import Ev, bind_utterance
from tools.remitok.config import Align, Boundary, from_dict
from tools.remitok.grid import Grid, quantize


def clock(n=40, dt=0.5, t0=0.0, cycle=12, first_down=0, tpb=6):
    beats = [{"t": t0 + i * dt, "down": (i - first_down) % cycle == 0 and i >= first_down} for i in range(n)]
    return BeatClock.from_segment({"start": t0, "end": t0 + n * dt, "beats": beats}, tpb, 0.1, 1.0)


# ---------------------------------------------------------------- align

def test_bind_covers_syllable_and_keeps_melisma():
    words = [(0.0, 0.5, "적"), (0.5, 1.0, "벽"), (1.0, 1.3, "AP")]
    notes = [[62, 0.05, 0.5], [64, 0.5, 0.8], [62, 0.8, 1.0]]
    evs, qc = bind_utterance(words, notes, Align())
    assert qc["ok"]
    assert [(e.kind, e.syl, e.pitch, round(e.on, 2), round(e.off, 2)) for e in evs] == [
        ("note", "적", 62, 0.0, 0.5),            # 자음 구간(0~0.05)을 음절 안으로 흡수
        ("note", "벽", 64, 0.5, 0.8),
        ("note", None, 62, 0.8, 1.0),            # [Syl] 없는 같은 음절의 다음 음
        ("AP", None, None, 1.0, 1.3)]


def test_bind_drops_short_piece_and_borrows_pitch():
    words = [(0.0, 0.5, "가"), (0.6, 0.8, "나")]
    notes = [[60, 0.0, 0.48], [65, 0.48, 0.5], [67, 0.82, 1.0]]
    evs, qc = bind_utterance(words, notes, Align(min_piece_s=0.04, borrow_max_s=0.25))
    assert [e.pitch for e in evs] == [60, 67]
    assert qc["n_pieces_dropped"] == 1 and qc["n_borrowed"] == 1
    assert "borrowed" in evs[1].flags


def test_bind_rejects_squeezed_runs():
    words = [(0.0, 0.5, "가"), (0.5, 0.52, "나"), (0.52, 0.54, "다"), (0.54, 1.0, "라")]
    notes = [[60, 0.0, 1.0]]
    _, qc = bind_utterance(words, notes, Align(max_squeeze_run=1))
    assert not qc["ok"] and qc["reasons"] == ["squeeze_run"]
    _, qc = bind_utterance(words, notes, Align(max_squeeze_run=2))
    assert qc["ok"]


# ---------------------------------------------------------------- grid / quantize

def test_grid_positions_and_virtual_bars():
    g = Grid(clock(first_down=3))
    assert g.cycle == 12
    assert g.position(3 * 6) == (g.bar_of_tick(18), 1, 0)
    k, beat, sub = g.position(2 * 6 + 3)        # 첫 1박 앞 = 가상 마디의 12박째
    assert (beat, sub) == (12, 3)
    assert g.bar_bpm(g.bar_of_tick(18)) == pytest.approx(120.0)


def test_quantize_collisions():
    c = clock(tpb=6)          # 1 tick = 1/12 s
    evs = [Ev("note", 0.0, 0.5, syl="가", pitch=60, si=0),
           Ev("note", 0.5, 0.51, pitch=62, si=0),            # 멜리스마 조각
           Ev("note", 0.51, 1.0, syl="나", pitch=64, si=1),   # 같은 tick → 앞 조각을 대신한다
           Ev("note", 1.0, 1.01, syl="다", pitch=65, si=2),
           Ev("note", 1.01, 1.5, syl="라", pitch=67, si=3)]   # 같은 tick의 음절 → 한 tick 밀림
    q, qc = quantize(evs, c, max_shift=2)
    assert [(e.syl, e.tick, e.dur) for e in q] == [("가", 0, 6), ("나", 6, 6), ("다", 12, 1), ("라", 13, 5)]
    assert qc["replaced_prev"] == 1 and qc["shifted"] == 1
    assert sum(e.dur for e in q) == 18


# ---------------------------------------------------------------- boundary

def _q(spec, tpb=6):
    """spec: [(kind, syl, ticks)] → QEv 연속."""
    from tools.remitok.grid import QEv
    out, t, si = [], 0, 0
    for kind, syl, d in spec:
        out.append(QEv(kind, t, d, syl, 60 if kind == "note" else None, "u", si, 0.0, 0.0))
        si += 1 if syl else 0
        t += d
    return out


def test_phrase_split_on_breath_and_long_rest():
    g = Grid(clock(n=80))
    evs = _q([("note", "가", 6), ("note", "나", 6), ("AP", None, 6),      # AP 1박 → 경계
              ("note", "다", 6), ("SP", None, 6),                         # SP 1박 → 아님(2박 필요)
              ("note", "라", 6), ("SP", None, 12),                        # SP 2박 → 경계
              ("note", "마", 6)])
    ph = boundary.split_phrases(evs, g, Boundary(phrase_rest_beats=2.0, phrase_ap_beats=1.0))
    assert [[e.syl for e in p if e.syl] for p in ph] == [["가", "나"], ["다", "라"], ["마"]]
    assert ph[0][-1].kind == "AP"                                         # 쉼은 앞 프레이즈 끝


def test_long_phrase_is_capped_at_longest_internal_rest():
    g = Grid(clock(n=80))
    spec = [("note", "가", 30), ("SP", None, 2), ("note", "나", 30), ("SP", None, 4), ("note", "다", 30),
            ("note", "라", 30)]
    evs = _q(spec)
    ph = boundary.split_phrases(evs, g, Boundary(max_phrase_bars=1, sample_max_bars=8))
    # 가장 긴 쉼(SP 4 tick)에서 먼저, 남은 [다 라]는 쉼이 없어 마디선(72)에 가장 가까운 음절 onset(라 @96)에서
    assert [[e.syl for e in p if e.syl] for p in ph] == [["가", "나"], ["다"], ["라"]]
    assert ph[0][-1].kind == "SP" and ph[0][-1].dur == 4


def test_pack_samples_respects_max_bars():
    g = Grid(clock(n=200))
    phrases = [_q([("note", "가", 72)])]                 # 1마디
    t = 72
    for _ in range(5):
        p = _q([("note", "나", 72)])
        for e in p:
            e.tick += t
        t += 72
        phrases.append(p)
    groups = boundary.pack_samples(phrases, g, Boundary(sample_max_bars=4))
    assert [len(x) for x in groups] == [4, 2]


# ---------------------------------------------------------------- tokens

def test_encode_decode_round_trip_matches_user_format():
    g = Grid(clock(n=40, tpb=6))
    evs = _q([("note", "적", 6), ("note", "벽", 4), ("note", None, 2), ("note", "강", 18), ("AP", None, 3)])
    for e, p in zip(evs, [62, 64, 62, 60, None]):
        e.pitch = p
    evs[2].si = evs[1].si
    toks, _ = tokens.encode([evs], g, ["[Cycle=12]", "[Akjo=계면]"], 5)
    assert " ".join(toks) == (
        "[Cycle=12] [Akjo=계면] [Phrase] [Bar] [Tempo=24] "
        "[Syl:적] [Beat=1] [Sub=0] [Pitch=62] [Dur=6] "
        "[Syl:벽] [Beat=2] [Sub=0] [Pitch=64] [Dur=4] "
        "[Beat=2] [Sub=4] [Pitch=62] [Dur=2] "
        "[Syl:강] [Beat=3] [Sub=0] [Pitch=60] [Dur=18] "
        "[AP] [Beat=6] [Sub=0] [Dur=3]")
    d = tokens.decode(toks, 6)
    assert d["header"] == {"Cycle": "12", "Akjo": "계면"}
    assert [(e["kind"], e["tick"], e["dur"], e["syl"] if e["first"] else None) for e in d["events"]] == \
        [(e.kind, e.tick, e.dur, e.syl) for e in evs]
    assert tokens.consistency(d)["n_gap_mismatch"] == 0


def test_encode_starts_midbar_and_bars_only_before_onsets():
    g = Grid(clock(n=60, tpb=6))
    evs = _q([("note", "가", 6), ("note", None, 150)])
    for e in evs:
        e.tick += 30                                    # 6박째에서 시작
    toks, _ = tokens.encode([evs], g, [], 5)
    assert toks[:3] == ["[Phrase]", "[Bar]", "[Tempo=24]"]
    assert toks[3:5] == ["[Syl:가]", "[Beat=6]"]
    assert toks.count("[Bar]") == 1                    # 긴 음 안에서는 마디선을 넘어도 다음 onset이 없으면 [Bar] 없음
    d = tokens.decode(toks, 6)
    assert d["events"][0]["tick"] == 30


# ---------------------------------------------------------------- sources

def _midi(path, notes, division=480, tempo=500000):
    """notes: [(pitch, on_tick, off_tick)] → 형식 0 SMF."""
    ev = [(0, b"\xff\x51\x03" + tempo.to_bytes(3, "big"))]
    for p, a, b in notes:
        ev += [(a, bytes([0x90, p, 100])), (b, bytes([0x80, p, 0]))]
    ev.sort(key=lambda x: x[0])
    body, last = b"", 0
    for t, msg in ev:
        dt, var = t - last, []
        last = t
        var = [dt & 0x7F]
        dt >>= 7
        while dt:
            var.insert(0, (dt & 0x7F) | 0x80)
            dt >>= 7
        body += bytes(var) + msg
    body += b"\x00\xff\x2f\x00"
    with open(path, "wb") as fp:
        fp.write(b"MThd" + struct.pack(">IHHH", 6, 0, 1, division) + b"MTrk" + struct.pack(">I", len(body)) + body)


def test_read_midi_and_slice(tmp_path):
    p = os.path.join(tmp_path, "x.mid")
    _midi(p, [(60, 0, 480), (62, 480, 1440)])           # 120 BPM: 0.5 s, 1.0 s
    notes = sources.read_midi_notes(p)
    assert notes == [(60, 0.0, 0.5), (62, 0.5, 1.5)]
    assert sources.slice_notes(notes, 0.25, 1.0) == [[60, 0.0, 0.25], [62, 0.25, 0.75]]


def test_textgrid_words(tmp_path):
    p = os.path.join(tmp_path, "a.TextGrid")
    with open(p, "w", encoding="utf-8") as fp:
        fp.write('item [1]:\n class = "IntervalTier"\n name = "words"\n intervals [1]:\n xmin = 0.0\n xmax = 0.5\n'
                 ' text = "가"\n intervals [2]:\n xmin = 0.5\n xmax = 1.0\n text = "AP"\n'
                 'item [2]:\n class = "IntervalTier"\n name = "phones"\n intervals [1]:\n xmin = 0.0\n xmax = 1.0\n'
                 ' text = "g"\n')
    assert sources.read_textgrid_tier(p) == [(0.0, 0.5, "가"), (0.5, 1.0, "AP")]


def test_config_rejects_unknown_keys():
    base = {"paths": {"segments": "a", "notes": "b", "sofa_dir": "c", "spk_map": "d", "out_dir": "e",
                      "label_sources": [{"dir": "x"}]}}
    from_dict(base, check_paths=False)
    with pytest.raises(KeyError):
        from_dict({**base, "nope": 1}, check_paths=False)
    with pytest.raises(KeyError):
        from_dict({**base, "boundary": {"nope": 1}}, check_paths=False)


def test_hallucinated_text_is_dropped():
    words = [(0.0, 0.3, "감"), (0.3, 0.6, "사"), (0.6, 0.9, "합"), (0.9, 1.2, "니"), (1.2, 1.5, "다")]
    notes = [[60, 0.0, 1.5]]
    _, qc = bind_utterance(words, notes, Align(drop_text_exact=["감사합니다"]))
    assert not qc["ok"] and qc["reasons"] == ["hallucinated_text"]


def test_rest_runs_merge_to_breath():
    c = clock(tpb=6)
    evs = [Ev("note", 0.0, 0.5, syl="가", pitch=60, si=0), Ev("AP", 0.5, 1.0), Ev("SP", 1.0, 1.5),
           Ev("note", 1.5, 2.0, syl="나", pitch=60, si=1)]
    q, _ = quantize(evs, c, 2, merge_rest_runs=True)
    assert [(e.kind, e.dur) for e in q] == [("note", 6), ("AP", 12), ("note", 6)]
    q, _ = quantize(evs, c, 2, merge_rest_runs=False)
    assert [e.kind for e in q] == ["note", "AP", "SP", "note"]
