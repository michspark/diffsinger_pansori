"""필드별 손실 진단: 학습된 run마다 split(기본 val)의 completion 토큰 손실을 조각 종류(open·degoct·pos·rem·dur·eos)별로 나눈다.

평균 eval loss는 쉬운 토큰(괄호·쉼표·강제 pos/rem)에 묻히므로, 형식이 다른 run(rem 필드 유무)이나 dur 가중의 효과는 이 표로 비교한다.
open = 음절/이음/쉼 선택, degoct = 음높이, dur = 길이, eos = 끝.
"""
from __future__ import annotations

import collections
import dataclasses
import json
import os

from . import data as datamod
from . import textfmt
from .config import Config
from .grammar import Fragments

KINDS = ("open", "degoct", "pos", "rem", "dur", "eos")


def token_kinds(tok, completion: str, lead_space: bool, cache: dict) -> list[str]:
    body = completion[1:] if lead_space else completion
    out = []
    for frag, kind in Fragments.split_target_kinds(body, lead_space):
        ids = cache.get(frag)
        if ids is None:
            ids = cache[frag] = list(tok.encode(frag, add_special_tokens=False))
        out.extend([kind] * len(ids))
    return out + ["eos"]


def run(cfg: Config, runs: list[str], split: str = "val") -> dict:
    import torch
    import torch.nn.functional as F

    from .train import load_model
    res = {}
    for name in runs:
        best = os.path.join(cfg.paths.out_dir, "runs", name, "best")
        model, tok, fmtd = load_model(best)
        fmt = dataclasses.replace(cfg.format, **{k: fmtd[k] for k in ("header_fields", "add_ticks", "lead_space", "rem_field") if k in fmtd})
        rows = datamod.load_split(cfg, split, min_bars=cfg.eval.min_bars, qc=cfg.eval.qc)
        tot = collections.defaultdict(float); cnt = collections.Counter(); cache: dict = {}
        for row in rows:
            ex = datamod.encode_example(tok, row, fmt, max_len=10 ** 9)
            ids = ex["input_ids"]; n_p = ex["n_prompt"]
            kinds = token_kinds(tok, textfmt.completion_for(row, fmt), fmt.lead_space, cache)
            assert len(kinds) == len(ids) - n_p, (row["chunk_id"], len(kinds), len(ids) - n_p)
            with torch.no_grad():
                logits = model(input_ids=torch.tensor([ids], device=model.device)).logits[0].float()
            ce = F.cross_entropy(logits[n_p - 1:-1], torch.tensor(ids[n_p:], device=logits.device), reduction="none").tolist()
            for k, c in zip(kinds, ce):
                tot[k] += c; cnt[k] += 1
        all_n = sum(cnt.values())
        res[name] = {"rem_field": fmt.rem_field, "n_chunks": len(rows),
                     "token_mean": sum(tot.values()) / all_n,
                     "per_kind_mean": {k: tot[k] / cnt[k] for k in KINDS if cnt[k]},
                     "per_kind_sum_per_chunk": {k: tot[k] / len(rows) for k in KINDS if cnt[k]},
                     "content_sum_per_chunk": sum(tot[k] for k in ("open", "degoct", "dur", "eos")) / len(rows),
                     "n_tokens": dict(cnt)}
        del model
        torch.cuda.empty_cache()
    out = os.path.join(cfg.paths.out_dir, "results", f"field_loss_{split}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fp:
        json.dump(res, fp, ensure_ascii=False, indent=1)
    return {"path": out, "runs": res}


def table(res: dict) -> str:
    lines = ["| run | token 평균 | open | degoct | dur | eos | 청크당 내용 손실 합(open+degoct+dur+eos) |", "|---|---|---|---|---|---|---|"]
    for name, r in res.items():
        k = r["per_kind_mean"]
        lines.append(f"| {name} | {r['token_mean']:.4f} | {k.get('open', 0):.3f} | {k.get('degoct', 0):.3f} | {k.get('dur', 0):.3f} | "
                     f"{k.get('eos', 0):.3f} | {r['content_sum_per_chunk']:.1f} |")
    return "\n".join(lines)
