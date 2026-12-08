"""결과 페이지(artifact) 만들기: 결과 json들을 모아 page_template.html의 __DATA__ 자리에 넣고, 합성 mp3를 page/audio/로 복사.

  python -m tools.l2mtx.page  →  {out_dir}/page/index.html + audio/*.mp3
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np

from . import config as C
from . import data as D
from .config import out
from .report import verdicts

HERE = os.path.dirname(__file__)


def build(cfg):
    R = D.read_json(out(cfg, "05_eval", "results.json"))
    chk = D.read_json(out(cfg, "00_check", "report.json"))
    tk = D.read_json(out(cfg, "01_tokens", "report.json"))
    songs = D.read_json(out(cfg, "00_check", "songs.json"))
    H = {s: D.read_json(out(cfg, "05_eval", f"hists_{s}.json")) for s in ("all", "beat")}
    runs = {}
    for e in cfg.experiments:
        s = D.read_json(out(cfg, "03_runs", e, "summary.json"))
        w = D.read_json(out(cfg, "03_runs", e, "wandb.json"))
        L = [json.loads(l) for l in open(out(cfg, "03_runs", e, "train_log.jsonl"))]
        runs[e] = {"tok": s["tok"], "subset": s["subset"], "frac": s["frac"], "lyrics": s["lyrics"],
                   "syl": bool(s.get("syl_content")), "train_utts": s["train_utts"], "train_tokens": s["train_tokens"],
                   "params": s["params"], "epochs": s["epochs"], "best": s["best_val_nats_per_tok"],
                   "minutes": round(s["minutes"], 1), "wandb": w["url"],
                   "val_curve": [[x["epoch"], round(x["val/nats_per_tok"], 4)] for x in L if "val/nats_per_tok" in x]}
    # 비트 위상 히스토그램(곡별 위상 보정 후 평균)
    beat = {}
    for label, pick in (("2", lambda r: r["div"] == 2), ("3", lambda r: r["div"] == 3), ("x", lambda r: not r["div"])):
        hs = [np.asarray(r["hist24_shifted"], float) / max(1, sum(r["hist24_shifted"]))
              for r in songs.values() if r["n_onsets"] >= 60 and pick(r)]
        raw = [np.asarray(r["hist24"], float) / max(1, sum(r["hist24"])) for r in songs.values() if r["n_onsets"] >= 60 and pick(r)]
        beat[label] = {"n": len(hs), "shifted": np.mean(hs, 0).round(4).tolist() if hs else [],
                       "raw": np.mean(raw, 0).round(4).tolist() if raw else []}
    # 합성
    man = D.read_json(out(cfg, "06_synth", "manifest.json"))
    pdir = out(cfg, "page")
    os.makedirs(os.path.join(pdir, "audio"), exist_ok=True)
    sets = []
    for m in man:
        sy = {}
        for s, v in m["systems"].items():
            if not v.get("ok"):
                continue
            name = f"audio/{m['idx']:02d}_{s}.mp3"
            shutil.copy(os.path.join(out(cfg, "06_synth"), v["mp3"]), os.path.join(pdir, name))
            sy[s] = {"src": name, "shift": v["shift"], "notes": v["n_notes"], "sec": v.get("audio_s")}
        sets.append({"idx": m["idx"], "spk": m["spk"], "lyrics": m["lyrics"], "div": m["div"], "bpm": m["bpm"],
                     "song": m["song"].split("-", 1)[1] if "-" in m["song"] else m["song"], "sys": sy})
    data = {
        "verdicts": verdicts(R, runs), "A": R["A"], "B": R["B"], "D": R["D"], "E": R["E"],
        "hists": {"all": H["all"]["hists"], "beat": H["beat"]["hists"], "bins": H["all"]["bins"]},
        "runs": runs, "beat": beat,
        "check": {k: chk[k] for k in ("funnel", "hours", "hours_qc_pass", "utts", "songs", "syllables", "notes",
                                      "notes_per_syl", "rests", "aps", "split_utts", "leak")},
        "split": {k: chk["split"][k] for k in ("n_songs", "n_groups", "largest_groups", "largest_group_hours", "merges", "hours")},
        "beatrep": chk["beat"], "tok": {"v0": tk["v0"], "v1": tk["v1"], "scan": tk["v1_tps_scan"],
                                        "ex0": tk.get("example_v0", ""), "ex1": tk.get("example_v1", "")},
        "sets": sets,
    }
    with open(os.path.join(HERE, "page_template.html"), encoding="utf-8") as fp:
        tpl = fp.read()
    js = json.dumps(data, ensure_ascii=False, default=float).replace("</", "<\\/")
    with open(os.path.join(pdir, "index.html"), "w", encoding="utf-8") as fp:
        fp.write(tpl.replace("__DATA__", js))
    print(os.path.join(pdir, "index.html"))


if __name__ == "__main__":
    build(C.load())
