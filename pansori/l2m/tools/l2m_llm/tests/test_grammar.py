import pytest

from tools.l2m_llm import grammar


def kinds(opts):
    return sorted({p[0] for p, _ in opts})


def test_fragments_cover_every_field_and_reproduce_target_tokens(tok):
    fr = grammar.Fragments.build(tok, ["아", "이"], max_dur=20)
    assert tok.decode(fr.open_syl[0]) == " (아," and tok.decode(fr.open_cont) == " (-," and tok.decode(fr.open_rest) == " (_,R,R,"
    assert tok.decode(fr.degoct[(10, -1)]) == "10,-1," and tok.decode(fr.pos[7]) == "7," and tok.decode(fr.dur[12]) == "12)"
    target = "(아,10,0,0,4) (-,7,0,4,6) (_,R,R,10,2) (이,0,1,0,8)"
    assert fr.tokens_of_target(target) == tok.encode(" " + target)
    assert grammar.Fragments.split_target(target)[:4] == [" (아,", "10,0,", "0,", "4)"]


def test_first_tuple_cannot_be_continuation_and_rest_blocks_continuation(tok):
    fr = grammar.Fragments.build(tok, ["아", "이"], max_dur=20)
    fsm = grammar.TupleFSM(fr, ["아", "이"], target_ticks=30)
    assert kinds(fsm.options()) == ["rest", "syl"]
    fsm.apply(("rest",)); assert fsm.field == "POS"
    assert fsm.options() == [(("pos", 0), fr.pos[0])] and fsm.forced
    fsm.apply(("pos", 0)); fsm.apply(("dur", 3))
    assert kinds(fsm.options()) == ["rest", "syl"]          # after a rest: no "-"
    fsm.apply(("syl", 0)); assert fsm.field == "DEGOCT" and len(fsm.options()) == 48
    fsm.apply(("degoct", 7, 0)); assert fsm.options()[0][0] == ("pos", 3)
    fsm.apply(("pos", 3)); fsm.apply(("dur", 5))
    assert kinds(fsm.options()) == ["cont", "rest", "syl"]
    assert fsm.text == " (_,R,R,0,3) (아,7,0,3,5)"


def test_feasibility_keeps_one_tick_per_unused_syllable_and_terminates_exactly(tok):
    lyr = ["가", "나"]
    fr = grammar.Fragments.build(tok, lyr, max_dur=20)
    fsm = grammar.TupleFSM(fr, lyr, target_ticks=3)
    fsm.apply(("syl", 0)); fsm.apply(("degoct", 0, 0)); fsm.apply(("pos", 0))
    assert [p[1] for p, _ in fsm.options()] == [1, 2]              # R=3, one syllable still unused → d ≤ 2
    fsm.apply(("dur", 1))
    assert kinds(fsm.options()) == ["cont", "rest", "syl"]        # R=2: "-"/"_" allowed since R-1 ≥ 1
    fsm.apply(("syl", 1)); fsm.apply(("degoct", 2, 0)); fsm.apply(("pos", 1))
    assert [p[1] for p, _ in fsm.options()] == [1, 2]
    fsm.apply(("dur", 1))
    assert kinds(fsm.options()) == ["cont", "rest"]               # lyrics done, 1 tick left
    fsm.apply(("cont",)); fsm.apply(("degoct", 2, 0)); fsm.apply(("pos", 2))
    assert [p[1] for p, _ in fsm.options()] == [1]
    fsm.apply(("dur", 1))
    assert fsm.done and fsm.options() == [] and fsm.cum == 3 and not fsm.truncated


def test_rest_or_cont_disallowed_when_ticks_are_exactly_needed_for_syllables(tok):
    lyr = ["가", "나"]
    fr = grammar.Fragments.build(tok, lyr, max_dur=20)
    fsm = grammar.TupleFSM(fr, lyr, target_ticks=2)
    assert kinds(fsm.options()) == ["syl"]


def test_max_tuples_flags_truncation(tok):
    fr = grammar.Fragments.build(tok, ["가"], max_dur=20)
    fsm = grammar.TupleFSM(fr, ["가"], target_ticks=10, max_tuples=3)
    fsm.apply(("syl", 0)); fsm.apply(("degoct", 0, 0)); fsm.apply(("pos", 0)); fsm.apply(("dur", 1))
    for _ in range(2):
        fsm.apply(("cont",)); fsm.apply(("degoct", 0, 0)); fsm.apply(("pos", fsm.cum % 12)); fsm.apply(("dur", 1))
    assert fsm.done and fsm.truncated and fsm.cum == 3


def test_trie_walk_matches_fragment_tokens(tok):
    fr = grammar.Fragments.build(tok, ["가"], max_dur=20)
    fsm = grammar.TupleFSM(fr, ["가"], target_ticks=10)
    trie = grammar.Trie(fsm.options())
    node = trie.root
    for t in fr.open_syl[0]:
        assert t in trie.children(node)
        node = trie.children(node)[t]
    assert trie.payload(node) == ("syl", 0)
    assert trie.payload(trie.root) is None


def test_fsm_counts_ticks_generated_after_the_lyrics_ran_out(tok):
    fr = grammar.Fragments.build(tok, ["가"], max_dur=50)
    fsm = grammar.TupleFSM(fr, ["가"], target_ticks=30)
    fsm.apply(("syl", 0)); fsm.apply(("degoct", 0, 0)); fsm.apply(("pos", 0)); fsm.apply(("dur", 10))
    assert fsm.ticks_after_lyrics == 0
    fsm.apply(("cont",)); fsm.apply(("degoct", 0, 0)); fsm.apply(("pos", 10)); fsm.apply(("dur", 8))
    fsm.apply(("rest",)); fsm.apply(("pos", 6)); fsm.apply(("dur", 12))
    assert fsm.done and fsm.ticks_after_lyrics == 20
