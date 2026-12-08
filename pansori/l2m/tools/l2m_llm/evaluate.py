"""gen/{system}/{split}.jsonl 전부를 GT와 비교해 results/results.{json,md}, results/per_chunk/{system}.jsonl (계획 §6)."""
from __future__ import annotations

import json
import os

import numpy as np

from tools.beatgrid import io

from . import data as datamod
from . import metrics as M
from . import probe as P
from .config import Config

TABLE_COLS = ["PD", "PD12", "DD", "IOI", "MD", "DA", "POS", "align_acc", "len_exact", "rest_frac", "tail_frac", "rest_at_beat",
              "melisma_rate", "prof_oa", "prof_margin", "probe_acc", "ok"]
LOWER_BETTER = {"MD", "tail_frac"}


def bootstrap_ci(values: np.ndarray, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def load_profiles(cfg: Config) -> dict:
    rep = io.read_json(os.path.join(cfg.paths.data_dir, "report", "report.json"))
    return {k: [float(x) for x in v] for k, v in rep["degree_profile_pct"].items()}


def fit_probe(cfg: Config, meta: dict) -> dict:
    train = datamod.load_split(cfg, "train", min_bars=cfg.eval.min_bars, qc=cfg.eval.qc, meta=meta)
    X = np.array([M.degree_hist12(r["meta"]["events"]) for r in train])
    y = [r["meta"]["mode_binary"] for r in train]
    p = P.fit(X, y)
    rdir = os.path.join(cfg.paths.out_dir, "results"); os.makedirs(rdir, exist_ok=True)
    P.save(p, os.path.join(rdir, "probe.json"))
    p["train_acc"] = P.accuracy(p, X, y)
    return p


def _agg(per_rows: list[dict], cfg: Config) -> dict:
    out = {"n": len(per_rows)}
    if not per_rows:
        return out
    keys = [k for k in per_rows[0] if isinstance(per_rows[0][k], (int, float, bool)) and k not in ("n_bars",)]
    for k in keys:
        v = np.array([float(r[k]) for r in per_rows], dtype=float)
        out[k] = {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v)), "ci95": list(bootstrap_ci(v, cfg.eval.bootstrap, cfg.eval.seed))}
    return out


def score_system(system: str, gen_rows: list[dict], gt: dict, profiles: dict, probe: dict) -> list[dict]:
    per = []
    for g in gen_rows:
        r = gt.get(g["chunk_id"])
        if r is None:
            continue
        m = r["meta"]
        req = g.get("requested_mode", m["mode_binary"])
        s = M.score_pair(g["events"], m["events"], r["lyrics_list"], m["n_ticks"], req, profiles)
        hist = M.degree_hist12(g["events"])
        pred = P.predict(probe, hist[None, :])[0] if hist.sum() > 0 else None
        s.update({"chunk_id": g["chunk_id"], "system": system, "requested_mode": req, "orig_mode": m["mode_binary"],
                  "probe_pred": pred, "probe_acc": int(pred == req), "ok": int(bool(g.get("ok", True))),
                  "strict": bool(m["qc"]["all_pass"]), "n_bars": r["n_bars"]})
        per.append(s)
    return per


def run(cfg: Config, split: str = "test", systems=None) -> dict:
    meta = datamod.load_chunk_meta(cfg)
    rows = datamod.load_split(cfg, split, min_bars=cfg.eval.min_bars, qc=cfg.eval.qc, meta=meta)
    gt = {r["chunk_id"]: r for r in rows}
    profiles = load_profiles(cfg)
    probe = fit_probe(cfg, meta)
    gen_dir = os.path.join(cfg.paths.out_dir, "gen")
    found = sorted(d for d in (os.listdir(gen_dir) if os.path.isdir(gen_dir) else []) if os.path.exists(os.path.join(gen_dir, d, f"{split}.jsonl")))
    if systems:
        found = [s for s in found if s in set(systems)]
    sys_rows = {"GT": [{"chunk_id": cid, "events": r["meta"]["events"], "requested_mode": r["meta"]["mode_binary"], "ok": True} for cid, r in gt.items()]}
    for s in found:
        sys_rows[s] = io.read_jsonl(os.path.join(gen_dir, s, f"{split}.jsonl"))
    rdir = os.path.join(cfg.paths.out_dir, "results"); os.makedirs(os.path.join(rdir, "per_chunk"), exist_ok=True)
    result = {"split": split, "n_test": len(gt), "min_bars": cfg.eval.min_bars, "qc": cfg.eval.qc, "systems": {},
              "probe": {"train_acc": probe["train_acc"], "gt_test_acc": None}, "paths": {"per_chunk": {}}}
    for s, grows in sys_rows.items():
        per = score_system(s, grows, gt, profiles, probe)
        p = os.path.join(rdir, "per_chunk", f"{s}.jsonl"); io.write_jsonl(p, per)
        result["paths"]["per_chunk"][s] = p
        result["systems"][s] = {"all": _agg(per, cfg), "strict": _agg([x for x in per if x["strict"]], cfg)}
        if s == "GT":
            result["probe"]["gt_test_acc"] = result["systems"][s]["all"].get("probe_acc", {}).get("mean")
    result["paths"]["json"] = os.path.join(rdir, "results.json"); result["paths"]["md"] = os.path.join(rdir, "results.md")
    io.write_json(result["paths"]["json"], result)
    with open(result["paths"]["md"], "w", encoding="utf-8") as fp:
        fp.write(to_markdown(result))
    return result


def to_markdown(res: dict) -> str:
    out = [f"# L2M 평가 — {res['split']} {res['n_test']}청크 (min_bars {res['min_bars']}, qc {res['qc']})", "",
           f"조 probe: train acc {res['probe']['train_acc']:.3f}, GT test acc {res['probe']['gt_test_acc'] if res['probe']['gt_test_acc'] is None else round(res['probe']['gt_test_acc'], 3)} (상한)", ""]
    for block, title in (("all", "전체"), ("strict", "QC 엄격 부분집합")):
        out += [f"## {title}", "| system | n | " + " | ".join(c + (" ↓" if c in LOWER_BETTER else " ↑") for c in TABLE_COLS) + " |",
                "|---|---|" + "---|" * len(TABLE_COLS)]
        for s, d in res["systems"].items():
            a = d[block]
            cells = []
            for c in TABLE_COLS:
                v = a.get(c)
                cells.append("" if v is None else (f"{v['mean']:.3f}" if c != "MD" else f"{v['mean']:.2f}"))
            cells = [("" if c in ("rest_frac", "tail_frac") and x == "" else x) for c, x in zip(TABLE_COLS, cells)]
            out.append(f"| {s} | {a.get('n', 0)} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)
