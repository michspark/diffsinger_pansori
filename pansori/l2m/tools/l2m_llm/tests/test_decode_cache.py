"""실제 Qwen2 아키텍처(무작위 초기화, 아주 작게)로 증분 KV 캐시 경로가 전체 재계산과 같은 logits를 내는지."""
import pytest
import torch

from tools.l2m_llm import decode
from tools.l2m_llm.config import DecodeCfg, FormatCfg


def tiny_qwen():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(vocab_size=600, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=512, tie_word_embeddings=False)
    torch.manual_seed(0)
    return Qwen2ForCausalLM(cfg).eval()


def test_incremental_cache_matches_full_recompute(tok):
    model = tiny_qwen()
    dec = decode.ConstrainedDecoder(model, tok, FormatCfg(), DecodeCfg())
    prompt = tok.encode("<mode=계면조>\n아 이\n")
    state = {"all": [], "past": None}
    with torch.no_grad():
        l0 = dec._forward(state, prompt)                       # prompt
        l1 = dec._forward(state, tok.encode(" (아,"))           # block (forced-fragment path)
        l2 = dec._forward(state, tok.encode("7"))              # single token
        full = model(input_ids=torch.tensor([state["all"]])).logits[0]
    assert state["past"] is not None
    assert torch.allclose(l0, full[len(prompt) - 1], atol=1e-4)
    assert torch.allclose(l1, full[len(prompt) + len(tok.encode(" (아,")) - 1], atol=1e-4)
    assert torch.allclose(l2, full[-1], atol=1e-4)
