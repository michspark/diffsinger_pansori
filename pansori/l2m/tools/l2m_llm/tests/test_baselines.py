import random

from tools.beatgrid.serialize_tuples import parse_tuples, tuples_to_events
from tools.l2m_llm import baselines as B


def ev(text):
    return tuples_to_events(parse_tuples(text))


SRC = ev("(_,R,R,0,6) (가,0,0,6,10) (-,2,0,4,8) (나,4,0,0,12) (_,R,R,0,12) (다,7,0,0,24)")   # 3 heads, 72 ticks


def heads(events):
    return [e["syl"] for e in events if e["k"] == "n" and not e["cont"]]


def test_refit_trims_to_syllable_count_relabels_and_rescales_exactly():
    out = B.refit_events(SRC, ["아", "이"], target_ticks=50)
    assert heads(out) == ["아", "이"]
    assert sum(e["dur"] for e in out) == 50 and all(e["dur"] >= 1 for e in out)
    assert [e["k"] for e in out] == ["r", "n", "n", "n", "r"]       # trimmed before the 3rd head; keeps 가's melisma and the rest before 다
    assert out[1]["rel"] == 0 and out[2]["cont"] and out[3]["rel"] == 4
    ons = [e["on"] for e in out]
    assert ons == sorted(ons) and ons[0] == 0 and all(e["on"] + e["dur"] == n["on"] for e, n in zip(out, out[1:]))


def test_refit_repeats_source_when_too_few_syllables():
    out = B.refit_events(SRC, list("abcdefg"), target_ticks=300)
    assert heads(out) == list("abcdefg") and sum(e["dur"] for e in out) == 300
    for a, b in zip(out, out[1:]):
        assert not (a["k"] == "r" and b["k"] == "n" and b["cont"])  # "-" never follows "_"


def test_refit_handles_tiny_targets_without_zero_durations():
    out = B.refit_events(SRC, ["아", "이", "우"], target_ticks=3)
    assert sum(e["dur"] for e in out) == 3 and all(e["dur"] >= 1 for e in out) and heads(out) == ["아", "이", "우"]


def rows():
    def r(cid, mode, jang, n_syl, tempo, n_bars=2):
        return {"chunk_id": cid, "meta": {"mode_binary": mode, "jangdan": {"name": jang}, "n_syllables": n_syl, "tempo_bpm": tempo,
                                           "events": SRC, "n_ticks": 72}, "lyrics_list": ["x"] * n_syl, "n_bars": n_bars}
    return [r("a", "계면조", "중모리", 10, 90), r("b", "계면조", "자진모리", 20, 140), r("c", "우조", "중모리", 21, 95), r("d", "계면조", None, 22, 100)]


def test_retrieval_prefers_same_mode_then_jangdan_then_syllable_count():
    pool = rows()
    pick = B.retrieval(pool, mode_binary="계면조", jangdan="중모리", n_syl=21, tempo=100)
    assert pick["chunk_id"] == "a"                                   # only 계면조+중모리 candidate
    pick = B.retrieval(pool, mode_binary="계면조", jangdan="휘모리", n_syl=21, tempo=100)
    assert pick["chunk_id"] == "d"                                   # no jangdan match → nearest syllable count among 계면조: b(20) and d(22) tie → closer tempo (d)
    pick = B.retrieval(pool, mode_binary="우조", jangdan=None, n_syl=5, tempo=50)
    assert pick["chunk_id"] == "c"


def test_random_same_mode_is_seeded():
    pool = rows()
    a = B.random_same_mode(pool, "계면조", random.Random(3))["chunk_id"]
    b = B.random_same_mode(pool, "계면조", random.Random(3))["chunk_id"]
    assert a == b and a in {"a", "b", "d"}


def test_refit_preserves_durations_and_pads_with_a_rest_when_short():
    out = B.refit_events(SRC, ["아", "이"], target_ticks=60)          # trimmed source = 6+10+8+12+12 = 48 ticks
    assert [e["dur"] for e in out[:4]] == [6, 10, 8, 12]               # durations untouched
    assert out[-1]["k"] == "r" and out[-1]["dur"] == 24 and sum(e["dur"] for e in out) == 60   # source rest 12 + pad 12 merged
    assert len(out) == 5


def test_refit_scales_only_when_source_is_too_long():
    out = B.refit_events(SRC, ["아", "이"], target_ticks=24)          # 48 → 24: must shrink
    assert sum(e["dur"] for e in out) == 24 and all(e["dur"] >= 1 for e in out) and heads(out) == ["아", "이"]
