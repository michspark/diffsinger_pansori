"""06_synth: 같은 가사·같은 창자 음색으로 실제 MIDI / E1 / E4 / n-gram 을 DiffSinger로 합성.

실제 MIDI도 DiffSinger를 거친다(합성기 음질 차이가 비교에 섞이지 않게). 음소 길이는 variance 모델이 음표 길이에서
예측한다(pansori_var_sofar: predict_dur true). 체인: make_ds from-score → variance dur → variance pitch → acoustic.
"""
from __future__ import annotations

import concurrent.futures as cf
import os
import random
import shutil
import subprocess

import numpy as np

from . import data as D
from .config import out

NOTE = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi_name(p):
    return f"{NOTE[p % 12]}{p // 12 - 1}"


def score_lines(ev, syls, shift=0):
    lines, cur = [], -1
    for k, p, on, d, si in ev:
        d = max(float(d), 0.03)
        if k == "n":
            s = syls[si] if si != cur else "-"
            cur = si
            lines.append(f"{s} {midi_name(int(p) + shift)} {d:.4f}")
        else:
            lines.append(f"_ rest {d:.4f}")
    while lines and lines[-1].startswith("_"):
        lines.pop()                                 # 끝 쉼은 소리가 없으니 뺀다(숨은 합성 대상 아님)
    return lines


def median_pitch(ev):
    ps = [e[1] for e in ev if e[0] == "n"]
    return float(np.median(ps)) if ps else 0.0


def _chain(cfg, work, name, spk):
    S = cfg
    repo = S.paths.diffsinger_repo
    env = dict(os.environ, PYTHONPATH=repo, PYTHONNOUSERSITE="1")
    py = S.paths.python
    sy = S.synth
    step = lambda p: int(os.path.basename(p).split("_step")[1].split(".")[0])   # noqa: E731
    cmds = [
        [py, "pansori/make_ds.py", "from-score", f"{work}/{name}.txt", "--spk", spk, "--out", f"{work}/{name}.ds",
         "--dictionary", sy.dictionary],
        [py, "scripts/infer.py", "variance", f"{work}/{name}.ds", "--exp", sy.var_exp, "--ckpt", str(step(sy.dur_ckpt)),
         "--predict", "dur", "--seed", str(sy.seed), "--out", work, "--title", f"{name}_dur"],
        [py, "scripts/infer.py", "variance", f"{work}/{name}_dur.ds", "--exp", sy.var_exp, "--ckpt", str(step(sy.pitch_ckpt)),
         "--predict", "pitch", "--seed", str(sy.seed), "--out", work, "--title", f"{name}_var"],
        [py, "scripts/infer.py", "acoustic", f"{work}/{name}_var.ds", "--exp", sy.ac_exp, "--ckpt", str(step(sy.ac_ckpt)),
         "--seed", str(sy.seed), "--out", work, "--title", name],
    ]
    with open(f"{work}/{name}.log", "w") as log:
        for c in cmds:
            r = subprocess.run(c, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT)
            if r.returncode != 0:
                return False
    wav = f"{work}/{name}.wav"
    if not os.path.exists(wav):
        return False
    if shutil.which("ffmpeg"):                      # mp3는 듣기 편하라고 만드는 덤. ffmpeg 없으면 wav만
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-b:a", "96k", f"{work}/{name}.mp3"])
    return True



def _ensure_ckpts(cfg):
    """checkpoints/best 에 보관된 ckpt를 실험 디렉터리에 되돌려 놓는다(run_examples.sh와 같은 규칙)."""
    repo = cfg.paths.diffsinger_repo
    for key, exp in (("ac_ckpt", cfg.synth.ac_exp), ("dur_ckpt", cfg.synth.var_exp), ("pitch_ckpt", cfg.synth.var_exp)):
        src = os.path.join(repo, cfg.synth[key])
        stepn = os.path.basename(src).split("_step")[1].split(".")[0]
        dst = os.path.join(repo, "checkpoints", exp, f"model_ckpt_steps_{stepn}.ckpt")
        if not os.path.exists(dst):
            try:
                os.link(src, dst)                   # 같은 디스크면 복사 없이(ckpt 수백 MB)
            except OSError:
                shutil.copy(src, dst)


def pick_items(cfg, utt):
    import json
    with open(os.path.join(cfg.paths.diffsinger_repo, "checkpoints", cfg.synth.ac_exp, "spk_map.json")) as fp:
        spks = set(json.load(fp))
    dic = set()
    with open(os.path.join(cfg.paths.diffsinger_repo, cfg.synth.dictionary), encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                dic.add(line.split("\t", 1)[0])
    cand = [u for u in utt.values() if u["split"] == "test" and u.get("div") and u["spk"] in spks and u["spk"] != "unknown"
            and 5 <= len(u["syls"]) <= 16 and all(s in dic for s in u["syls"]) and 2.0 <= u["dur"] <= 9.0]
    # 곡이 고루 섞이게: 곡마다 하나씩 돌아가며
    by = {}
    for u in sorted(cand, key=lambda u: u["item"]):
        by.setdefault(u["uuid"], []).append(u)
    rng = random.Random(cfg.synth.seed)
    keys = sorted(by)
    rng.shuffle(keys)
    pick, r = [], 0
    while len(pick) < cfg.synth.n_sets and any(len(by[k]) > r for k in keys):
        for k in keys:
            if len(by[k]) > r and len(pick) < cfg.synth.n_sets:
                pick.append(by[k][r])
        r += 1
    return pick


def run(cfg, only_check=False):
    _ensure_ckpts(cfg)
    utt = {u["item"]: u for u in D.iter_jsonl(out(cfg, "00_check", "utts.jsonl"))}
    gens = {}
    for s in cfg.synth.systems:
        if s == "real":
            continue
        p = out(cfg, "04_gen", f"{s}.jsonl")
        gens[s] = {(g["item"], g["sample"]): g for g in D.iter_jsonl(p)} if os.path.exists(p) else {}
    pick = pick_items(cfg, utt)
    if only_check:
        pick = pick[:1]
    jobs, manifest = [], []
    for i, u in enumerate(pick):
        work = out(cfg, "06_synth", f"{i:02d}_{u['item']}")
        os.makedirs(work, exist_ok=True)
        real_ev = u["ev"]
        t0 = real_ev[0][2]
        real_ev = [[k, p, on - t0, d, si] for k, p, on, d, si in real_ev]
        entry = {"idx": i, "item": u["item"], "spk": u["spk"], "song": u["song_stem"], "lyrics": "".join(u["syls"]),
                 "div": u["div"], "bpm": u["beat"]["bpm"], "systems": {}}
        for s in cfg.synth.systems:
            if only_check and s not in ("real", "E1"):
                continue
            if s == "real":
                ev, shift = real_ev, 0
            else:
                g = gens.get(s, {}).get((u["item"], 0))
                if g is None:
                    continue
                ev = g["ev"]
                shift = int(round(median_pitch(real_ev) - median_pitch(ev))) if cfg.synth.match_register else 0
            lines = score_lines(ev, u["syls"], shift)
            with open(f"{work}/{s}.txt", "w", encoding="utf-8") as fp:
                fp.write("\n".join(lines) + "\n")
            entry["systems"][s] = {"shift": shift, "n_notes": sum(1 for e in ev if e[0] == "n"),
                                   "dur_s": round(sum(e[3] for e in ev), 2), "score": lines}
            jobs.append((work, s, u["spk"], entry))
        manifest.append(entry)
    with cf.ThreadPoolExecutor(4) as ex:
        futs = {ex.submit(_chain, cfg, w, s, spk): (w, s, en) for w, s, spk, en in jobs}
        for f in cf.as_completed(futs):
            w, s, en = futs[f]
            ok = f.result()
            en["systems"][s]["ok"] = ok
            if ok:
                en["systems"][s]["wav"] = os.path.relpath(f"{w}/{s}.wav", out(cfg, "06_synth"))
                en["systems"][s]["mp3"] = os.path.relpath(f"{w}/{s}.mp3", out(cfg, "06_synth"))
    # 소리가 실제로 났는지(무음·NaN 아님) 확인
    import soundfile as sf
    for en in manifest:
        for s, v in en["systems"].items():
            if v.get("ok"):
                y, sr = sf.read(os.path.join(out(cfg, "06_synth"), v["wav"]))
                v["audio_s"] = round(len(y) / sr, 2)
                v["rms"] = round(float(np.sqrt(np.mean(np.square(y)))), 4)
    D.write_json(out(cfg, "06_synth", "manifest.json" if not only_check else "check.json"), manifest)
    n_ok = sum(v.get("ok", False) for en in manifest for v in en["systems"].values())
    n_all = sum(len(en["systems"]) for en in manifest)
    print(f"synth: {n_ok}/{n_all} ok")
    return manifest
