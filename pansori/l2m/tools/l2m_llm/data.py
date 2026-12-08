"""tuples/{split}.jsonl ↔ chunks.jsonl 조인, 토큰화(프롬프트 라벨 −100), collator, 토큰 통계."""
from __future__ import annotations

import os
import statistics

from tools.beatgrid import io
from tools.beatgrid.serialize_tuples import select_rows

from . import textfmt
from .grammar import Fragments
from .config import Config, FormatCfg

META_KEYS = ("uuid", "song_stem", "speaker", "mode", "mode_binary", "n_bars", "n_ticks", "tick0_abs", "beat_times", "beat_times_first_index",
             "tonic", "jangdan", "tempo_bpm", "qc", "events", "lyrics", "song_start", "song_end", "ticks_per_beat")


def load_chunk_meta(cfg: Config) -> dict[str, dict]:
    return {r["chunk_id"]: {k: r[k] for k in META_KEYS} for r in io.iter_jsonl(os.path.join(cfg.paths.data_dir, "chunks.jsonl"))}


def load_split(cfg: Config, split: str, min_bars: int | None = None, qc: str | None = None, meta: dict | None = None) -> list[dict]:
    """tuples 행 + meta(chunks.jsonl) + lyrics_list. 필터 기본값은 cfg.train."""
    meta = meta or load_chunk_meta(cfg)
    min_bars = cfg.train.min_bars if min_bars is None else min_bars
    qc = cfg.train.qc if qc is None else qc
    rows = []
    for t in io.iter_jsonl(os.path.join(cfg.paths.data_dir, "tuples", f"{split}.jsonl")):
        m = meta[t["chunk_id"]]
        fake = {"n_bars": t["n_bars"], "qc": m["qc"]}
        if not list(select_rows([fake], min_bars, qc)):
            continue
        rows.append({**t, "meta": m, "lyrics_list": t["lyrics"].split()})
    return rows


def completion_weights(tok, completion: str, completion_ids: list[int], lead_space: bool, dur_weight: float,
                       cache: dict | None = None) -> list[float]:
    """completion 토큰마다 손실 배수: dur 조각 토큰은 dur_weight, 나머지 1. 조각 경계 불변식(check-grammar)에 기댄다."""
    cache = {} if cache is None else cache
    body = completion[1:] if lead_space else completion
    toks, w = [], []
    for frag, kind in Fragments.split_target_kinds(body, lead_space):
        ids = cache.get(frag)
        if ids is None:
            ids = cache[frag] = list(tok.encode(frag, add_special_tokens=False))
        toks.extend(ids)
        w.extend([dur_weight if kind == "dur" else 1.0] * len(ids))
    if toks != list(completion_ids):
        raise ValueError("조각 토큰 연결이 completion 토큰과 다릅니다(경계 불변식 위반)")
    return w


_FRAG_CACHE: dict = {}


def encode_example(tok, row: dict, fmt: FormatCfg, max_len: int, header: str | None = None, dur_weight: float = 1.0) -> dict:
    prompt = textfmt.build_prompt(row, row["meta"], fmt, header=header)
    completion = textfmt.completion_for(row, fmt)
    p_ids = tok.encode(prompt, add_special_tokens=False)
    full = tok.encode(prompt + completion, add_special_tokens=False) + [tok.eos_token_id]
    boundary_ok = full[:len(p_ids)] == p_ids
    truncated = len(full) > max_len
    weights = None
    if dur_weight != 1.0:
        cw = completion_weights(tok, completion, full[len(p_ids):-1], fmt.lead_space, dur_weight, _FRAG_CACHE)
        weights = ([0.0] * len(p_ids) + cw + [1.0])[:max_len]
    full = full[:max_len]
    labels = [-100] * min(len(p_ids), len(full)) + full[len(p_ids):]
    return {"input_ids": full, "labels": labels, "n_prompt": len(p_ids), "n_total": len(full), "loss_weights": weights,
            "truncated": truncated, "boundary_ok": boundary_ok, "chunk_id": row["chunk_id"]}


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        weighted = batch[0].get("loss_weights") is not None
        wts = torch.zeros((len(batch), n), dtype=torch.float32) if weighted else None
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"]); lab[i, :L] = torch.tensor(b["labels"]); att[i, :L] = 1
            if weighted:
                wts[i, :L] = torch.tensor(b["loss_weights"], dtype=torch.float32)
        out = {"input_ids": ids, "labels": lab, "attention_mask": att}
        if weighted:
            out["loss_weights"] = wts
        return out


def token_stats(tok, rows: list[dict], fmt: FormatCfg, max_len: int) -> dict:
    exs = [encode_example(tok, r, fmt, max_len=10 ** 9) for r in rows]
    tot = [e["n_total"] for e in exs]; comp = [e["n_total"] - e["n_prompt"] for e in exs]; pr = [e["n_prompt"] for e in exs]
    q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else 0
    return {"n": len(exs), "boundary_ok": sum(e["boundary_ok"] for e in exs), "truncated": sum(1 for e in exs if e["n_total"] > max_len),
            "max_len": max_len, "total_median": statistics.median(tot) if tot else 0, "total_p95": q(tot, 0.95), "total_max": max(tot) if tot else 0,
            "prompt_median": statistics.median(pr) if pr else 0, "prompt_max": max(pr) if pr else 0,
            "completion_median": statistics.median(comp) if comp else 0, "completion_max": max(comp) if comp else 0,
            "completion_tokens_total": sum(comp)}


def load_tokenizer(model_name: str):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok
