"""토큰 역변환·문법·베끼기 자동자·분할 단위 테스트(합성 데이터, 외부 파일 불필요)."""
import numpy as np

from tools.l2mtx import config as C
from tools.l2mtx import tokens as T
from tools.l2mtx.data import grid_excess, circ_offset, song_title
from tools.l2mtx.evaluate import SAM
from tools.l2mtx.grammar import Grammar, GrammarSpec

cfg = C.load()
V = T.Vocab(cfg.tokens)


def _utt():
    # 음절 3개: 가(음표 2개) 쉼 나(1개) 숨 다(1개). 박 0.5초, 2분할
    ev = [["n", 60, 0.0, 0.25, 0], ["n", 62, 0.25, 0.25, 0], ["r", 0, 0.5, 0.25, 0],
          ["n", 64, 0.75, 0.5, 1], ["a", 0, 1.25, 0.25, 1], ["n", 65, 1.5, 0.5, 2]]
    return {"syls": ["가", "나", "다"], "ev": ev, "div": 2, "beat_offset": 0.0,
            "beat": {"times": [i * 0.5 for i in range(-2, 8)], "bpm": 120.0}}


def test_jamo():
    assert T.jamo("가") == (1, 1, 1)
    assert T.jamo("힣") == (19, 21, 28)


def test_v0_roundtrip():
    r = T.roundtrip_v0(_utt(), V)
    assert r["struct_ok"] and r["idempotent"]
    assert max(r["rel_dur_err"]) < 0.06


def test_v1_roundtrip_exact_grid():
    u = _utt()
    r = T.roundtrip_v1(u, V, 4)
    assert r["struct_ok"]
    assert max(r["syl_onset_err_s"]) < 1e-6
    toks, _, _ = T.encode_v1(u, V, 4)
    assert toks[toks.index("SEP") + 1] == "DIV2" and toks[toks.index("SEP") + 2] == "T24"
    ev = T.decode(toks, V, 4)
    assert [e[1] for e in ev if e[0] == "n"] == [60, 62, 64, 65]
    assert abs(ev[-1][2] - 1.5) < 1e-9


def test_v1_sub_is_position_in_beat():
    u = _utt()
    toks, _, _ = T.encode_v1(u, V, 4)
    subs = [toks[i + 1] for i, t in enumerate(toks) if t == "SYL"]
    assert subs == ["S0", "S4", "S0"]          # 0초, 0.75초(1.5박 → ½박 = 8칸 중 4), 1.5초


def test_grammar_forces_syllable_count_and_sub():
    spec = GrammarSpec(V, "v1", 4)
    g = Grammar(spec, 2, 8)
    rng = np.random.default_rng(0)
    seq = []
    while not g.done and len(seq) < 200:
        m = g.allowed()
        t = int(rng.choice(np.flatnonzero(m)))
        g.step(t)
        seq.append(V.itos[t])
    assert seq.count("SYL") == 2 and seq[-1] == "EOS"
    # 두 번째 음절의 Sub는 앞 길이 합 % 8 과 같아야 한다
    i2 = [i for i, t in enumerate(seq) if t == "SYL"][1]
    pos = int(seq[1][1:]) + sum(int(t.split("_")[1]) for t in seq[:i2] if t[:2] in ("D1", "R1", "A1"))
    assert seq[i2 + 1] == f"S{pos % 8}"


def test_sam_lcs():
    s = SAM()
    s.add_string([1, 2, 3, 4, 5])
    s.add_string([9, 2, 3, 7])
    assert s.lcs([0, 2, 3, 4, 8]) == 3
    assert s.lcs([9, 2, 3, 7]) == 4
    assert s.lcs([6, 6]) == 0


def test_grid_excess_and_offset():
    rng = np.random.default_rng(0)
    on2 = (rng.choice([0.0, 0.5], 2000) + rng.normal(0, 0.02, 2000) - 0.08) % 1.0
    o = circ_offset(on2, 2)
    assert abs(((o + 0.08) + 0.25) % 0.5 - 0.25) < 0.02
    assert grid_excess((on2 - o) % 1, 2, 1 / 12) > 0.8
    assert abs(grid_excess(rng.random(5000), 3, 1 / 12)) < 0.05


def test_song_title():
    assert song_title("01ed19bb-06-김소희-춘향가_군로사령", {"김소희"}) == "춘향가군로사령"
