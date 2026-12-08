"""04_generate: 평가용 가사마다 n_samples개 생성(nucleus, 문법 강제). 제어 실험(Div·Tempo 바꿔 주기)도 여기서."""
from __future__ import annotations

import collections
import os

import numpy as np
import torch

from . import data as D
from .config import out
from .grammar import Grammar, GrammarSpec
from .tokens import Vocab, decode, jamo
from .train import exp_cfg, load_model, load_rows, make_example, music_start


def prefix_of(row):
    return row["tok"][:music_start(row["tok"])]


def sample_from(probs: np.ndarray, top_p: float, rng) -> int:
    order = np.argsort(-probs)
    p = probs[order]
    c = np.cumsum(p)
    cut = int(np.searchsorted(c, top_p * c[-1])) + 1
    p = p[:cut] / p[:cut].sum()
    return int(order[rng.choice(cut, p=p)])


@torch.no_grad()
def generate_rows(model, rows, e, V, gcfg, seed, prefix_override=None):
    """rows 각각 n_samples개 → [{item, sample, tok}]. 같은 접두 길이끼리 묶어 한꺼번에 샘플링."""
    spec = GrammarSpec(V, e["tok"], gcfg.max_notes_per_syl)
    rng = np.random.default_rng(seed)
    jobs = []
    for r in rows:
        pre = list(prefix_override(r) if prefix_override else prefix_of(r))
        for s in range(gcfg.n_samples):
            jobs.append((r, s, pre))
    by_len = collections.defaultdict(list)
    for j in jobs:
        by_len[len(j[2])].append(j)
    results = []
    max_len = V.t.max_len
    for L, js in sorted(by_len.items()):
        for b0 in range(0, len(js), gcfg.batch):
            chunk = js[b0:b0 + gcfg.batch]
            B = len(chunk)
            ids = torch.zeros(B, max_len, dtype=torch.long, device="cuda")
            jm = torch.zeros(B, max_len, 3, dtype=torch.long, device="cuda")
            grams = []
            for b, (r, s, pre) in enumerate(chunk):
                fake = dict(r, tok=pre + ["EOS"], ids=[V[t] for t in pre] + [V["EOS"]], sidx=r["sidx"][:len(pre)] + [-1])
                i_, j_, _ = make_example(fake, e, V)
                ids[b, :L] = torch.tensor(i_[:L]); jm[b, :L] = torch.tensor(j_[:L])
                per = 0
                if e["tok"] == "v1":
                    div = int(pre[pre.index("SEP") + 1][3:])
                    per = div * V.t.ticks_per_sub
                grams.append(Grammar(spec, len(r["syls"]), per))
            seqs = [[] for _ in range(B)]
            syl_k = [0] * B
            T = L
            while T < max_len and not all(g.done for g in grams):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(ids[:, :T], jm[:, :T])[:, -1].float()
                probs = torch.softmax(logits / gcfg.temperature, -1).cpu().numpy()
                nxt = [0] * B
                jnext = [(0, 0, 0)] * B
                for b, g in enumerate(grams):
                    if g.done:
                        continue
                    m = g.allowed()
                    p = probs[b] * m
                    if p.sum() <= 0:
                        p = m.astype(float)
                    t = sample_from(p, gcfg.top_p, rng)
                    g.step(t)
                    seqs[b].append(t)
                    nxt[b] = t
                    if V.itos[t] == "SYL":
                        # [Syl] 칸의 자모: 실험이 syl_content면 그 음절
                        r = chunk[b][0]
                        if e.get("syl_content") and e["lyrics"] != "masked" and syl_k[b] < len(r["syls"]):
                            jnext[b] = jamo(r["syls"][syl_k[b]])
                        syl_k[b] += 1
                ids[:, T] = torch.tensor(nxt, device="cuda")
                jm[:, T] = torch.tensor(jnext, device="cuda")
                T += 1
            for b, (r, s, pre) in enumerate(chunk):
                tok = pre + [V.itos[t] for t in seqs[b]]
                if tok[-1] != "EOS":
                    tok.append("EOS")
                results.append({"item": r["item"], "sample": s, "tok": tok, "complete": grams[b].done})
    return results


def check_and_events(res, rows_by_item, V):
    """문법 결과 검증(음절 수 일치) + 초 단위 이벤트."""
    bad = 0
    for x in res:
        r = rows_by_item[x["item"]]
        x["n_syl_ok"] = x["tok"].count("SYL") - prefix_of(r).count("SYL") == len(r["syls"])
        bad += not (x["n_syl_ok"] and x["complete"])
        x["ev"] = decode(x["tok"], V, V.t.ticks_per_sub)
    return bad


def run(cfg, exp, top_p=None, tag=""):
    """top_p/tag: 디코딩만 바꾼 진단 생성(04_gen/{exp}{tag}.jsonl). 학습은 그대로."""
    e = exp_cfg(cfg, exp)
    if top_p is not None:
        from .config import Cfg
        cfg = Cfg({**cfg, "generate": Cfg({**dict(cfg.generate), "top_p": top_p})})
    model, V = load_model(cfg, exp)
    rows = load_rows(cfg, exp, "test")
    torch.manual_seed(cfg.generate.seed)
    res = generate_rows(model, rows, e, V, cfg.generate, cfg.generate.seed)
    by = {r["item"]: r for r in rows}
    bad = check_and_events(res, by, V)
    D.write_jsonl(out(cfg, "04_gen", f"{exp}{tag}.jsonl"), res)
    print(f"[{exp}{tag}] top_p {cfg.generate.top_p} generated {len(res)} ({len(rows)} lyrics × {cfg.generate.n_samples}); grammar failures {bad}")
    if e["tok"] == "v1" and not tag:
        run_control(cfg, exp, model, V, rows, e)
    # E1/E2/E3 같은 v0 모델은 비트 부분집합 test에서도 따로 평가할 수 있게 그 결과도 남긴다(같은 생성물을 걸러 쓰면 됨)
    return bad


def run_control(cfg, exp, model, V, rows, e):
    """같은 가사에 Div·Tempo를 바꿔 준다 → Sub 분포·박당 음절 수가 따라 바뀌는가(지표 E)."""
    rng = np.random.default_rng(cfg.generate.seed)
    pick = [rows[i] for i in sorted(rng.choice(len(rows), min(cfg.eval.n_control, len(rows)), replace=False))]
    gcfg = dict(cfg.generate)
    gcfg["n_samples"] = 1
    from .config import Cfg
    gcfg = Cfg(gcfg)
    allres = []
    for div in (2, 3):
        for tempo in cfg.eval.control_tempos:
            def pre(r, div=div, tempo=tempo):
                p = prefix_of(r)
                i = p.index("SEP")
                return p[:i + 1] + [f"DIV{div}", f"T{tempo}"]
            res = generate_rows(model, pick, e, V, gcfg, cfg.generate.seed + div * 100 + tempo, prefix_override=pre)
            for x in res:
                x["ctrl_div"], x["ctrl_tempo"] = div, tempo
            allres += res
    by = {r["item"]: r for r in pick}
    bad = check_and_events(allres, by, V)
    D.write_jsonl(out(cfg, "04_gen", f"{exp}_control.jsonl"), allres)
    print(f"[{exp}] control generated {len(allres)}; grammar failures {bad}")
