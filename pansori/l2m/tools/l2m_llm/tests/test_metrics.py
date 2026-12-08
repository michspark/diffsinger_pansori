import numpy as np
import pytest

from tools.beatgrid.serialize_tuples import parse_tuples, tuples_to_events
from tools.l2m_llm import metrics as M


def ev(text):
    return tuples_to_events(parse_tuples(text))


GT = ev("(아,10,0,0,4) (-,7,0,4,6) (이,0,0,10,6) (_,R,R,4,2) (고,2,0,6,6)")        # 24 ticks, 3 syllables, 4 notes


def test_overlap_identity_symmetry_and_disjoint():
    p = np.array([2.0, 1.0, 1.0]); q = np.array([0.0, 0.0, 4.0])
    assert M.overlap(p, p) == pytest.approx(1.0)
    assert M.overlap(p, q) == pytest.approx(M.overlap(q, p)) == pytest.approx(0.25)
    assert M.overlap(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == 0.0


def test_distribution_metrics_are_one_on_identity():
    for fn in (M.pd, M.pd12, M.dd, M.ioi, M.da, M.pos_sim):
        assert fn(GT, GT) == pytest.approx(1.0), fn.__name__


def test_pitch_series_carries_pitch_through_rests_and_leading_rest():
    s = M.pitch_series(ev("(_,R,R,0,2) (가,5,0,2,2) (_,R,R,4,1) (나,7,0,5,1)"))
    assert s.tolist() == [5, 5, 5, 5, 5, 7]


def test_dtw_values():
    assert M.dtw(np.array([0, 0, 0]), np.array([0, 0, 0])) == 0.0
    assert M.dtw(np.array([0, 1]), np.array([0, 0, 1])) == 0.0
    assert M.dtw(np.array([0, 2]), np.array([0, 0])) == 2.0
    assert M.md(GT, GT) == 0.0
    shifted = ev("(아,10,1,0,4) (-,7,1,4,6) (이,0,1,10,6) (_,R,R,4,2) (고,2,1,6,6)")   # +12 everywhere → mean-subtracted identical
    assert M.md(GT, shifted) == pytest.approx(0.0)


def test_rule_metrics_on_handmade_events():
    r = M.rule_metrics(GT, lyrics=["아", "이", "고"], target_ticks=24)
    assert r["align_acc"] == 1 and r["len_exact"] == 1 and r["len_err"] == 0
    assert r["rest_frac"] == pytest.approx(2 / 24) and r["rest_at_beat"] == 0.0        # rest onset tick 16 → pos 4
    assert r["melisma_rate"] == pytest.approx(1 / 4) and r["notes_per_syl"] == pytest.approx(4 / 3) and r["range"] == 10
    bad = M.rule_metrics(GT, lyrics=["아", "이"], target_ticks=30)
    assert bad["align_acc"] == 0 and bad["len_exact"] == 0 and bad["len_err"] == pytest.approx(6 / 30)


def test_profile_overlap_and_margin():
    prof_own = M.degree_hist12(GT) * 100 / M.degree_hist12(GT).sum()
    prof_other = np.roll(prof_own, 6)
    assert M.profile_oa(GT, prof_own) == pytest.approx(1.0)
    m = M.prof_margin(GT, {"계면조": prof_own.tolist(), "우조": prof_other.tolist()}, "계면조")
    assert m > 0


def test_score_pair_returns_every_metric():
    out = M.score_pair(GT, GT, lyrics=["아", "이", "고"], target_ticks=24, mode="계면조",
                       profiles={"계면조": [1] * 12, "우조": [1] * 12})
    for k in ("PD", "PD12", "DD", "IOI", "MD", "DA", "POS", "align_acc", "len_err", "prof_oa", "prof_margin"):
        assert k in out
    assert out["PD"] == 1.0 and out["MD"] == 0.0


def test_tail_frac_measures_rest_after_the_last_note():
    e = ev("(아,0,0,0,10) (_,R,R,10,4) (이,2,0,2,6) (_,R,R,8,20)")
    r = M.rule_metrics(e, lyrics=["아", "이"], target_ticks=40)
    assert r["tail_frac"] == pytest.approx(20 / 40) and r["rest_frac"] == pytest.approx(24 / 40)
    assert M.rule_metrics(GT, lyrics=["아", "이", "고"], target_ticks=24)["tail_frac"] == 0.0
