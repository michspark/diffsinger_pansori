import pytest

from tools.l2m_llm import decode, textfmt
from tools.l2m_llm.config import DecodeCfg, FormatCfg
from tools.l2m_llm.tests.stubs import StubModel

LYR = ["아", "이", "고"]
PROMPT = "<mode=계면조> <tpb=12> <ticks=60>\n아 이 고\n"


def make(tok, prefer=(), **dkw):
    model = StubModel(prefer=prefer)
    return decode.ConstrainedDecoder(model, tok, FormatCfg(), DecodeCfg(**dkw)), model


def test_uniform_model_still_yields_valid_output(tok):
    dec, model = make(tok)
    out = dec.generate(PROMPT, LYR, target_ticks=60, seed=0)
    assert out["ok"] and out["n_ticks"] == 60 and not out["truncated"]
    assert [e["syl"] for e in out["events"] if e["k"] == "n" and not e["cont"]] == LYR
    assert out["text"].startswith(" (아,") or out["text"].startswith(" (_,R,R,")
    assert out["n_tuples"] >= 3 and model.calls > 0
    chk = textfmt.parse_generation(out["text"], LYR, 60)
    assert chk["ok"]


def test_greedy_is_deterministic_and_seeded_sampling_is_reproducible(tok):
    dec, _ = make(tok)
    a = dec.generate(PROMPT, LYR, 60, greedy=True); b = dec.generate(PROMPT, LYR, 60, greedy=True)
    assert a["text"] == b["text"]
    s1 = dec.generate(PROMPT, LYR, 60, seed=7); s2 = dec.generate(PROMPT, LYR, 60, seed=7)
    assert s1["text"] == s2["text"] and s1["ok"] and s2["ok"]


def test_forced_pos_fragments_are_not_sampled(tok):
    dec, model = make(tok)
    out = dec.generate(PROMPT, LYR, 60, greedy=True)
    assert out["n_forced"] == out["n_tuples"]            # one forced pos fragment per tuple
    assert out["n_steps"] < len(tok.encode(out["text"]))  # forced tokens were fed in blocks


def test_max_tuples_truncation_is_reported(tok):
    ids = set(tok.encode("1)"))                           # prefer dur "1)"
    dec, _ = make(tok, prefer=ids, max_tuples=2)
    out = dec.generate("x\n가\n", ["가"], target_ticks=50, greedy=True)
    assert out["truncated"] and not out["ok"] and out["n_tuples"] == 2 and out["n_ticks"] == 2


def test_free_generate_parses_leniently(tok):
    dec, _ = make(tok)
    class G:
        def generate(self, **kw):
            import torch
            ids = kw["input_ids"]
            tail = tok.encode(" (아,1,0,0,12) (이,2,0,0,12) junk")
            return torch.cat([ids, torch.tensor([tail])], dim=1)
    out = dec.free_generate(PROMPT, LYR, 60, model=G())
    assert out["parse_ok"] and not out["align_ok"] and out["n_tuples"] == 2


def test_generate_reports_padded_ticks(tok):
    dec, _ = make(tok)
    out = dec.generate(PROMPT, LYR, 60, greedy=True)
    assert "padded_ticks" in out and 0 <= out["padded_ticks"] <= 60
    tail = 0
    for e in reversed(out["events"]):
        if e["k"] == "n" and not e["cont"]:
            break
        tail += e["dur"]
    assert out["padded_ticks"] == tail
