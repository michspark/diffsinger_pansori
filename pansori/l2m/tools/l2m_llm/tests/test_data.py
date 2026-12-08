import pytest

from tools.l2m_llm import data, textfmt


def test_load_split_joins_tuples_with_chunk_meta(corpus):
    cfg = corpus.write()
    rows = data.load_split(cfg, "train")
    assert [r["chunk_id"] for r in rows] == ["p1_a", "p2_b"]
    r = rows[0]
    assert r["meta"]["n_ticks"] == 288 and r["meta"]["mode_binary"] == "계면조" and r["meta"]["qc"]["all_pass"] is True
    assert r["meta"]["events"][0]["syl"] == "아" and r["lyrics_list"] == ["아", "이", "고"]


def test_load_split_filters_by_min_bars_and_qc(corpus):
    cfg = corpus.write()
    cfg.train.qc = "strict"
    assert [r["chunk_id"] for r in data.load_split(cfg, "test", qc=cfg.train.qc)] == []       # p3 fails strict
    assert [r["chunk_id"] for r in data.load_split(cfg, "test", qc="none")] == ["p3_c"]
    assert data.load_split(cfg, "train", min_bars=3) == []


def test_encode_masks_prompt_and_pads_and_keeps_eos(corpus, tok):
    cfg = corpus.write()
    row = data.load_split(cfg, "train")[0]
    ex = data.encode_example(tok, row, cfg.format, max_len=4096)
    prompt = textfmt.build_prompt(row, row["meta"], cfg.format)
    n_prompt = len(tok.encode(prompt))
    assert ex["input_ids"][:n_prompt] == tok.encode(prompt)
    assert all(l == -100 for l in ex["labels"][:n_prompt])
    assert ex["labels"][n_prompt:] == ex["input_ids"][n_prompt:]
    assert ex["input_ids"][-1] == tok.eos_token_id and ex["labels"][-1] == tok.eos_token_id
    assert ex["n_prompt"] == n_prompt and ex["truncated"] is False
    short = data.encode_example(tok, row, cfg.format, max_len=n_prompt + 5)
    assert short["truncated"] is True and len(short["input_ids"]) == n_prompt + 5


def test_collator_right_pads_with_minus_100_labels(tok):
    batch = data.Collator(pad_id=tok.pad_token_id)([{"input_ids": [5, 6, 7], "labels": [-100, 6, 7]}, {"input_ids": [8], "labels": [8]}])
    assert batch["input_ids"].tolist() == [[5, 6, 7], [8, 0, 0]]
    assert batch["labels"].tolist() == [[-100, 6, 7], [8, -100, -100]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]


def test_boundary_check_and_token_stats(corpus, tok):
    cfg = corpus.write()
    rows = data.load_split(cfg, "train")
    stats = data.token_stats(tok, rows, cfg.format, max_len=4096)
    assert stats["n"] == 2 and stats["boundary_ok"] == 2 and stats["truncated"] == 0
    assert stats["total_max"] >= stats["completion_max"] > 0
