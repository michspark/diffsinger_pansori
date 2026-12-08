"""07_compose: 처음 보는 가사 → 선율(l2mtx) → 판소리 목소리(DiffSinger). 평가가 아니라 실제로 쓰는 생성 입구.

    python -m tools.l2mtx compose --lyrics "춘향이가 그네를 뛰는디" --spk 김소희
    python -m tools.l2mtx compose --lyrics-file 사설.txt --spk 박동진 --n 3 --exp E4 --div 3 --bpm 70

순서: 가사를 음절로 → 사전·창자 확인 → 접두([BOS] 가사… [SEP] (v1: [Div][Tempo])) → 문법 강제 샘플링 →
초 단위 이벤트 → 창자 음역으로 옮김(모델엔 조성 조건이 없다) → 악보 txt → synth._chain(make_ds → variance → acoustic).
"""
from __future__ import annotations

import json
import os
import re
import statistics

import torch

from . import data as D
from . import synth as S
from .config import Cfg, out
from .generate import check_and_events, generate_rows
from .tokens import Vocab
from .train import exp_cfg, load_model

HANGUL = re.compile(r"[가-힣]")


def syllables(text: str) -> list[str]:
    """한글 음절만 남긴다(띄어쓰기·문장부호·한자는 버림)."""
    return HANGUL.findall(D.nfc(text))


def dictionary(cfg) -> set:
    dic = set()
    with open(os.path.join(cfg.paths.diffsinger_repo, cfg.synth.dictionary), encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                dic.add(line.split("\t", 1)[0])
    return dic


def speakers(cfg) -> list[str]:
    p = os.path.join(cfg.paths.diffsinger_repo, "checkpoints", cfg.synth.ac_exp, "spk_map.json")
    with open(p, encoding="utf-8") as fp:
        return [s for s in json.load(fp) if s != "unknown"]


def speaker_register(cfg) -> dict:
    """창자별 중앙 음높이(MIDI). 작은 spk_register.json이 있으면 그것, 없으면 00_check/utts.jsonl에서 재서 남긴다."""
    p = os.path.join(cfg.paths.out_dir, "spk_register.json")
    if os.path.exists(p):
        return D.read_json(p)
    src = os.path.join(cfg.paths.out_dir, "00_check", "utts.jsonl")
    if not os.path.exists(src):
        return {}
    by = {}
    for u in D.iter_jsonl(src):
        by.setdefault(u["spk"], []).extend(e[1] for e in u["ev"] if e[0] == "n")
    reg = {k: float(statistics.median(v)) for k, v in by.items() if v}
    D.write_json(p, reg)
    return reg


def prefix(syls, e, V, div, bpm):
    toks = ["BOS"] + ["LYR"] * len(syls) + ["SEP"]
    if e["tok"] == "v1":
        toks += [f"DIV{div}", V.tempo_tok(bpm)]
    sidx = [-1] + list(range(len(syls))) + [-1] * (len(toks) - len(syls) - 1)
    return toks, sidx


def run(cfg, lyrics: str, spk: str, n: int | None = None, exp: str | None = None, top_p: float | None = None,
        seed: int | None = None, center: float | None = None, div: int | None = None, bpm: float | None = None,
        name: str = "compose", synth: bool = True) -> dict:
    c = cfg.compose
    exp = exp or c.exp
    n = n or c.n_samples
    seed = c.seed if seed is None else seed
    div = div or c.div
    bpm = bpm or c.bpm
    e = exp_cfg(cfg, exp)

    syls = syllables(lyrics)
    if not syls:
        raise ValueError("가사에 한글 음절이 없습니다")
    if len(syls) > cfg.data.max_syllables:
        raise ValueError(f"음절 {len(syls)}개 — 한 번에 {cfg.data.max_syllables}개까지. 가사를 나눠 주세요")
    if synth:
        unknown = sorted({s for s in syls if s not in dictionary(cfg)})
        if unknown:
            raise ValueError(f"DiffSinger 사전에 없는 음절: {' '.join(unknown)} — 다른 표기로 바꿔 주세요")
        spks = speakers(cfg)
        if spk not in spks:
            raise ValueError(f"모르는 창자 '{spk}'. 가능한 창자: {' '.join(spks)}")

    gcfg = Cfg({**dict(cfg.generate), "n_samples": n, "top_p": c.top_p if top_p is None else top_p})
    model, V = load_model(cfg, exp)
    toks, sidx = prefix(syls, e, V, div, bpm)
    row = {"item": name, "syls": syls, "tok": toks + ["EOS"], "ids": [V[t] for t in toks] + [V["EOS"]],
           "sidx": sidx + [-1]}
    torch.manual_seed(seed)
    res = generate_rows(model, [row], e, V, gcfg, seed)
    bad = check_and_events(res, {name: row}, V)

    reg = speaker_register(cfg)
    target = center if center is not None else reg.get(spk)
    work = os.path.join(out(cfg, "07_compose"), name)
    os.makedirs(work, exist_ok=True)
    samples = []
    for x in res:
        ev = x["ev"]
        shift = int(round(target - S.median_pitch(ev))) if target is not None else 0
        lines = S.score_lines(ev, syls, shift)
        tag = f"{name}_{x['sample']}"
        with open(os.path.join(work, f"{tag}.txt"), "w", encoding="utf-8") as fp:
            fp.write("\n".join(lines) + "\n")
        samples.append({"sample": x["sample"], "ok_grammar": bool(x["n_syl_ok"] and x["complete"]), "shift": shift,
                        "n_notes": sum(1 for k in ev if k[0] == "n"), "dur_s": round(sum(k[3] for k in ev), 2),
                        "score": f"{tag}.txt", "tokens": x["tok"]})
    if synth:
        S._ensure_ckpts(cfg)
        for smp in samples:
            tag = smp["score"][:-4]
            ok = S._chain(cfg, work, tag, spk)
            smp["wav"] = f"{tag}.wav" if ok else None
            smp["log"] = f"{tag}.log"
    man = {"lyrics": lyrics, "syls": syls, "spk": spk, "exp": exp, "top_p": gcfg.top_p, "seed": seed,
           "center": target, "div": div if e["tok"] == "v1" else None, "bpm": bpm if e["tok"] == "v1" else None,
           "grammar_failures": bad, "samples": samples}
    D.write_json(os.path.join(work, "compose.json"), man)
    for smp in samples:
        state = "" if not synth else (f" → {os.path.join(work, smp['wav'])}" if smp.get("wav")
                                       else f" → 합성 실패, {os.path.join(work, smp['log'])} 확인")
        print(f"[{name} #{smp['sample']}] 음절 {len(syls)} · 음표 {smp['n_notes']} · {smp['dur_s']}s · "
              f"조옮김 {smp['shift']:+d}{state}")
    return man


def list_speakers(cfg) -> None:
    reg = speaker_register(cfg)
    for s in speakers(cfg):
        m = reg.get(s)
        print(f"{s}\t중앙 음높이 {S.midi_name(int(round(m)))}" if m else s)
