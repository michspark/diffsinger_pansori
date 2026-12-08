"""03_train: 실험별 학습(wandb 기록), smoke(작은 배치 암기), 그리고 teacher-forcing NLL(지표 A)."""
from __future__ import annotations

import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import data as D
from .config import out
from .model import L2MTx
from .tokens import Vocab, jamo

LOG2 = math.log(2)


# ------------------------------------------------------------------ 데이터

def exp_cfg(cfg, exp):
    e = dict(cfg.experiments[exp])
    e.setdefault("syl_content", False)
    return e


def load_rows(cfg, exp, split):
    e = exp_cfg(cfg, exp)
    rows = [r for r in D.iter_jsonl(out(cfg, "01_tokens", f"{e['tok']}.jsonl")) if r["split"] == split]
    if e["subset"] == "beat":
        rows = [r for r in rows if r["div"]]
    if split == "train" and e["frac"] < 1.0:
        songs = sorted({r["uuid"] for r in rows})
        random.Random(cfg.train.seed).shuffle(songs)
        total = sum(len(r["tok"]) for r in rows)
        per = {}
        for r in rows:
            per[r["uuid"]] = per.get(r["uuid"], 0) + len(r["tok"])
        keep, acc = set(), 0
        for s in songs:
            if acc >= e["frac"] * total:
                break
            keep.add(s); acc += per[s]
        rows = [r for r in rows if r["uuid"] in keep]
    return rows


def music_start(tok):
    """학습 손실이 시작되는 첫 음악 토큰 자리(SEP 뒤 Div·Tempo 다음)."""
    i = tok.index("SEP") + 1
    while tok[i].startswith("DIV") or (tok[i].startswith("T") and tok[i][1:].isdigit()):
        i += 1
    return i


def make_example(row, e, V, shift=0, syls=None):
    """row → (ids, jamo[T,3], loss_from). syls를 주면 그 가사로 바꿔 넣는다(가사 섞기 검사용)."""
    syls = syls or row["syls"]
    ids = list(row["ids"])
    if shift:
        p0 = V["P" + str(V.t.pitch_min)]
        for k, t in enumerate(row["tok"]):
            if t[0] == "P":
                ids[k] = p0 + (int(t[1:]) + shift - V.t.pitch_min)
    jm = []
    for t, s in zip(row["tok"], row["sidx"]):
        if s < 0:
            jm.append((0, 0, 0))
        elif t == "LYR":
            jm.append((0, 0, 0) if e["lyrics"] == "masked" else jamo(syls[s]))
        else:                                          # SYL
            jm.append(jamo(syls[s]) if (e["syl_content"] and e["lyrics"] != "masked") else (0, 0, 0))
    return ids, jm, music_start(row["tok"])


def shift_range(row, V):
    ps = [int(t[1:]) for t in row["tok"] if t[0] == "P"]
    return V.t.pitch_min - min(ps), V.t.pitch_max - max(ps)


def batches(rows, batch_tokens, shuffle, seed=0):
    idx = sorted(range(len(rows)), key=lambda i: len(rows[i]["tok"]))
    out_, cur, mx = [], [], 0
    for i in idx:
        L = len(rows[i]["tok"])
        if cur and max(mx, L) * (len(cur) + 1) > batch_tokens:
            out_.append(cur); cur, mx = [], 0
        cur.append(i); mx = max(mx, L)
    if cur:
        out_.append(cur)
    if shuffle:
        random.Random(seed).shuffle(out_)
    return out_


def collate(exs, device):
    T = max(len(x[0]) for x in exs)
    B = len(exs)
    ids = torch.zeros(B, T, dtype=torch.long)
    jm = torch.zeros(B, T, 3, dtype=torch.long)
    lm = torch.zeros(B, T, dtype=torch.bool)       # 타깃(다음 토큰)이 학습 대상인 자리
    for b, (i, j, st) in enumerate(exs):
        ids[b, :len(i)] = torch.tensor(i)
        jm[b, :len(j)] = torch.tensor(j)
        lm[b, st - 1:len(i) - 1] = True
    return ids.to(device), jm.to(device), lm.to(device)


def nll_rows(model, rows, e, V, device, batch_tokens=16000, syl_override=None):
    """teacher-forcing NLL 합(nats)을 발화별로. syl_override: {item: syls}."""
    model.eval()
    res = {}
    with torch.no_grad():
        for bi in batches(rows, batch_tokens, False):
            exs = [make_example(rows[i], e, V, 0, (syl_override or {}).get(rows[i]["item"])) for i in bi]
            ids, jm, lm = collate(exs, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(ids, jm)
            lp = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), ids[:, 1:], reduction="none")
            lp = (lp * lm[:, :-1]).sum(1).cpu().numpy()
            for k, i in enumerate(bi):
                res[rows[i]["item"]] = float(lp[k])
    return res


def summarize_nll(rows, nll):
    tot = sum(nll[r["item"]] for r in rows)
    nsyl = sum(len(r["syls"]) for r in rows)
    ntok = sum(len(r["tok"]) - music_start(r["tok"]) for r in rows)
    return {"bits_per_syl": tot / LOG2 / nsyl, "nats_per_tok": tot / ntok}


# ------------------------------------------------------------------ 학습

def build_model(cfg, V, device):
    torch.manual_seed(cfg.train.seed)
    return L2MTx(len(V), cfg.model, cfg.tokens.max_len).to(device)


def _lr(step, tcfg, total):
    if step < tcfg.warmup_steps:
        return tcfg.lr * (step + 1) / tcfg.warmup_steps
    prog = min(1.0, (step - tcfg.warmup_steps) / max(1, total - tcfg.warmup_steps))
    return tcfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))


def train(cfg, exp, use_wandb=True, rows_override=None, max_steps=None, run_dir=None, quiet=False):
    e = exp_cfg(cfg, exp)
    V = Vocab(cfg.tokens)
    dev = "cuda"
    T = cfg.train
    random.seed(T.seed); np.random.seed(T.seed)
    tr = rows_override or load_rows(cfg, exp, "train")
    va = rows_override or load_rows(cfg, exp, "val")
    tr = [r for r in tr if len(r["tok"]) <= cfg.tokens.max_len]
    run_dir = run_dir or out(cfg, "03_runs", exp)
    os.makedirs(run_dir, exist_ok=True)
    model = build_model(cfg, V, dev)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    nodecay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": T.weight_decay}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=T.lr, betas=(0.9, 0.98))
    steps_per_epoch = len(batches(tr, T.batch_tokens, False))
    total = max_steps or steps_per_epoch * T.max_epochs
    info = {"exp": exp, **e, "train_utts": len(tr), "val_utts": len(va),
            "train_tokens": sum(len(r["tok"]) for r in tr), "train_hours": None,
            "params": model.n_params(), "steps_per_epoch": steps_per_epoch,
            "model": dict(cfg.model), "train": dict(T), "tokens": dict(cfg.tokens)}
    wb = None
    if use_wandb:
        import wandb
        wb = wandb.init(project=T.wandb_project, name=exp, config=info, dir=run_dir, reinit=True,
                        tags=[e["tok"], e["subset"], e["lyrics"], f"frac{e['frac']}"])
        with open(os.path.join(run_dir, "wandb.json"), "w") as fp:
            json.dump({"url": wb.url, "id": wb.id, "project": T.wandb_project, "entity": wb.entity}, fp)
    log = open(os.path.join(run_dir, "train_log.jsonl"), "w")
    best, bad, step, t0 = float("inf"), 0, 0, time.time()
    epoch = 0
    while step < total:
        model.train()
        for bi in batches(tr, T.batch_tokens, True, seed=T.seed * 1000 + epoch):
            exs = []
            for i in bi:
                lo, hi = shift_range(tr[i], V)
                s = random.randint(max(-T.transpose, lo), min(T.transpose, hi)) if T.transpose else 0
                exs.append(make_example(tr[i], e, V, s))
            ids, jm, lm = collate(exs, dev)
            for g in opt.param_groups:
                g["lr"] = _lr(step, T, total)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(ids, jm)
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, len(V))[lm[:, :-1].reshape(-1)],
                                   ids[:, 1:].reshape(-1)[lm[:, :-1].reshape(-1)])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), T.grad_clip)
            opt.step()
            step += 1
            if step % 20 == 0 or step == 1:
                row = {"step": step, "epoch": epoch, "train/loss": loss.item(), "train/lr": opt.param_groups[0]["lr"],
                       "train/grad_norm": float(gn)}
                log.write(json.dumps(row) + "\n"); log.flush()
                if wb:
                    wb.log(row, step=step)
            if step >= total:
                break
        epoch += 1
        if max_steps:
            continue
        nll = nll_rows(model, va, e, V, dev)
        sm = summarize_nll(va, nll)
        row = {"step": step, "epoch": epoch, "val/nats_per_tok": sm["nats_per_tok"], "val/bits_per_syl": sm["bits_per_syl"],
               "time_min": (time.time() - t0) / 60}
        log.write(json.dumps(row) + "\n"); log.flush()
        if wb:
            wb.log(row, step=step)
        if not quiet:
            print(f"[{exp}] epoch {epoch} step {step} val {sm['nats_per_tok']:.4f} nats/tok  {sm['bits_per_syl']:.2f} bits/syl", flush=True)
        if sm["nats_per_tok"] < best - 1e-4:
            best, bad = sm["nats_per_tok"], 0
            torch.save({"model": model.state_dict(), "exp": exp, "epoch": epoch, "step": step, "val": sm},
                       os.path.join(run_dir, "best.pt"))
        else:
            bad += 1
            if bad >= T.patience:
                break
    if max_steps:
        torch.save({"model": model.state_dict(), "exp": exp, "epoch": epoch, "step": step}, os.path.join(run_dir, "best.pt"))
    summ = {**info, "best_val_nats_per_tok": best, "epochs": epoch, "steps": step, "minutes": (time.time() - t0) / 60}
    with open(os.path.join(run_dir, "summary.json"), "w") as fp:
        json.dump(summ, fp, ensure_ascii=False, indent=1)
    if wb:
        wb.summary.update({"best_val_nats_per_tok": best, "epochs": epoch})
        wb.finish()
    log.close()
    return summ


def load_model(cfg, exp, device="cuda"):
    V = Vocab(cfg.tokens)
    m = L2MTx(len(V), cfg.model, cfg.tokens.max_len).to(device)
    ck = torch.load(os.path.join(out(cfg, "03_runs", exp), "best.pt"), map_location=device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, V


def smoke(cfg, exp, steps):
    """구간 10개로 암기: loss가 0 가까이 떨어져야 학습 코드가 맞다. 모양도 찍는다."""
    from .config import Cfg
    rows = load_rows(cfg, exp, "train")[:10]
    c = Cfg(dict(cfg))
    c["train"] = Cfg({**dict(cfg.train), "transpose": 0, "warmup_steps": 20, "batch_tokens": 100000, "lr": 1e-3})
    c["model"] = Cfg({**dict(cfg.model), "dropout": 0.0})
    V = Vocab(cfg.tokens)
    e = exp_cfg(cfg, exp)
    ids, jm, lm = collate([make_example(r, e, V) for r in rows], "cuda")
    print(f"batch ids {tuple(ids.shape)} jamo {tuple(jm.shape)} loss-mask {int(lm.sum())} tokens, vocab {len(V)}")
    d = out(cfg, "03_runs", f"_smoke_{exp}")
    train(c, exp, use_wandb=False, rows_override=rows, max_steps=steps, run_dir=d, quiet=True)
    losses = [json.loads(l) for l in open(os.path.join(d, "train_log.jsonl"))]
    print("loss:", " → ".join(f"{x['train/loss']:.3f}" for x in losses[::max(1, len(losses) // 6)] + [losses[-1]]))
    final = losses[-1]["train/loss"]
    print("SMOKE", "PASS" if final < 0.05 else "FAIL", f"final loss {final:.4f}")
    return final
