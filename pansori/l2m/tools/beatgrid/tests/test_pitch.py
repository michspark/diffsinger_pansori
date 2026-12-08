import pytest

from tools.beatgrid import pitch

TABLE = {"interval": 7, "corpus": {"tonic_pc": 2},
         "pieces": {"p1": {"pooled": {"tonic_pc": 11}, "modes": {"우조": {"tonic_pc": 9}}},
                    "p2": {"pooled": {"tonic_pc": 4}, "modes": {}}}}


def test_resolve_tonic_prefers_span_then_piece_then_corpus():
    assert pitch.resolve_tonic_pc(TABLE, "p1", "우조") == (9, "span")
    assert pitch.resolve_tonic_pc(TABLE, "p1", "계면조") == (11, "piece")
    assert pitch.resolve_tonic_pc(TABLE, "p2", "계면조") == (4, "piece")
    assert pitch.resolve_tonic_pc(TABLE, "zz", "계면조") == (2, "corpus")


def test_anchor_octave_puts_tonic_nearest_register():
    # register 66 (F#4): B is 59 or 71 → 71 is nearer? |71-66|=5, |59-66|=7 → 71
    assert pitch.anchor_octave(11, 66.0) == 71
    assert pitch.anchor_octave(11, 64.0) == 59   # |59-64|=5 < |71-64|=7
    assert pitch.anchor_octave(0, 60.0) == 60


def test_piece_register_is_duration_weighted_median():
    rows = [{"syllables": [{"notes": [[60, 0.0, 1.0], [72, 1.0, 1.1]]}]},
            {"syllables": [{"notes": [[62, 0.0, 0.5]]}]}]
    assert pitch.piece_register(rows) == pytest.approx(60.0)


def test_rel_deg_oct_and_note_name():
    assert pitch.rel_deg_oct(69, 59) == (10, 10, 0)
    assert pitch.rel_deg_oct(58, 59) == (-1, 11, -1)
    assert pitch.rel_deg_oct(83, 59) == (24, 0, 2)
    assert pitch.note_name(59) == "B3" and pitch.note_name(61) == "C#4"
