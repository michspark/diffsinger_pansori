"""남은 tick 필드(format.rem_field)와 dur 손실 가중(train.dur_loss_weight)."""
import dataclasses

import torch

from tools.l2m_llm import data, decode, grammar, textfmt, train
from tools.l2m_llm.config import DecodeCfg, FormatCfg
from tools.l2m_llm.tests.stubs import StubModel

TARGET = "(아,10,0,0,4) (-,7,0,4,6) (_,R,R,10,2) (이,0,1,0,8)"


def test_add_rem_counts_down_from_total_and_strip_restores():
    with_rem = textfmt.add_rem(TARGET, 20)
    assert with_rem == "(아,10,0,0,20,4) (-,7,0,4,16,6) (_,R,R,10,10,2) (이,0,1,0,8,8)"
    assert textfmt.strip_rem(with_rem) == TARGET
    assert textfmt.strip_rem(TARGET) == TARGET                       # 5필드는 그대로
    assert textfmt.parse_generation(" " + with_rem, ["아", "이"], 20)["ok"]


def test_split_target_kinds_handles_rem_and_tokens_match(tok):
    with_rem = textfmt.add_rem(TARGET, 20)
    kinds = grammar.Fragments.split_target_kinds(with_rem)
    assert kinds[:5] == [(" (아,", "open"), ("10,0,", "degoct"), ("0,", "pos"), ("20,", "rem"), ("4)", "dur")]
    fr = grammar.Fragments.build(tok, ["아", "이"], max_dur=20)
    assert fr.tokens_of_target(with_rem) == tok.encode(" " + with_rem)


def test_fsm_forces_rem_between_pos_and_dur(tok):
    fr = grammar.Fragments.build(tok, ["아", "이"], max_dur=20)
    fsm = grammar.TupleFSM(fr, ["아", "이"], target_ticks=30, rem_field=True)
    fsm.apply(("syl", 0)); fsm.apply(("degoct", 7, 0)); fsm.apply(("pos", 0))
    assert fsm.field == "REM" and fsm.forced and fsm.options() == [(("rem", 30), fr.rem(30))]
    fsm.apply(("rem", 30)); fsm.apply(("dur", 5))
    fsm.apply(("syl", 1)); fsm.apply(("degoct", 7, 0)); fsm.apply(("pos", 5))
    assert fsm.options()[0][0] == ("rem", 25)
    fsm.apply(("rem", 25))
    assert fsm.text == " (아,7,0,0,30,5) (이,7,0,5,25,"


def test_decoder_with_rem_returns_canonical_text(tok):
    fmt = dataclasses.replace(FormatCfg(), rem_field=True)
    dec = decode.ConstrainedDecoder(StubModel(), tok, fmt, DecodeCfg())
    out = dec.generate("<ticks=40>\n아 이\n", ["아", "이"], target_ticks=40, seed=0)
    assert out["ok"] and out["n_ticks"] == 40
    assert out["text"] == textfmt.strip_rem(out["raw_text"]) and out["raw_text"] != out["text"]
    assert textfmt.add_rem(out["text"].strip(), 40) == out["raw_text"].strip()


def test_encode_with_rem_and_dur_weights(corpus, tok):
    cfg = corpus.write()
    cfg.format.rem_field = True
    row = data.load_split(cfg, "train")[0]
    ex = data.encode_example(tok, row, cfg.format, max_len=4096, dur_weight=3.0)
    comp = textfmt.completion_for(row, cfg.format)
    assert comp == " " + textfmt.add_rem(row["target"], row["meta"]["n_ticks"])
    w, ids = ex["loss_weights"], ex["input_ids"]
    assert len(w) == len(ids) and w[:ex["n_prompt"]] == [0.0] * ex["n_prompt"] and w[-1] == 1.0
    # 글자 토크나이저: dur 조각 "d)"의 글자만 3.0
    body = comp[1:]
    expect = []
    for frag, kind in grammar.Fragments.split_target_kinds(body):
        expect += [3.0 if kind == "dur" else 1.0] * len(frag)
    assert w[ex["n_prompt"]:-1] == expect
    assert data.encode_example(tok, row, cfg.format, max_len=4096)["loss_weights"] is None


def test_collator_pads_loss_weights_with_zero(tok):
    b = data.Collator(0)([{"input_ids": [5, 6], "labels": [-100, 6], "loss_weights": [0.0, 2.0]},
                          {"input_ids": [7], "labels": [7], "loss_weights": [1.0]}])
    assert b["loss_weights"].tolist() == [[0.0, 2.0], [1.0, 0.0]]


def test_weighted_loss_with_unit_weights_equals_hf_causal_loss():
    from transformers.loss.loss_utils import ForCausalLMLoss
    torch.manual_seed(0)
    logits = torch.randn(2, 6, 11)
    labels = torch.tensor([[-100, -100, 3, 4, 5, 6], [-100, 1, 2, -100, -100, -100]])
    ones = torch.ones(2, 6)
    n = torch.tensor(6)
    assert torch.allclose(train.weighted_causal_loss(logits, labels, ones, n), ForCausalLMLoss(logits, labels, 11, num_items_in_batch=n))
    assert torch.allclose(train.weighted_causal_loss(logits, labels, ones), ForCausalLMLoss(logits, labels, 11))
    # 한 토큰만 배수 3 → 그 토큰 항만 3배
    w = ones.clone(); w[0, 3] = 3.0
    import torch.nn.functional as F
    ce = F.cross_entropy(logits[0, 2], labels[0, 3])
    assert torch.allclose(train.weighted_causal_loss(logits, labels, w, n) - train.weighted_causal_loss(logits, labels, ones, n), 2 * ce / 6)


def test_field_loss_token_kinds_cover_completion(corpus, tok):
    from tools.l2m_llm import fieldloss
    cfg = corpus.write()
    for rem in (False, True):
        cfg.format.rem_field = rem
        row = data.load_split(cfg, "train")[0]
        ex = data.encode_example(tok, row, cfg.format, max_len=4096)
        kinds = fieldloss.token_kinds(tok, textfmt.completion_for(row, cfg.format), True, {})
        assert len(kinds) == len(ex["input_ids"]) - ex["n_prompt"] and kinds[-1] == "eos"
        assert ("rem" in kinds) == rem
