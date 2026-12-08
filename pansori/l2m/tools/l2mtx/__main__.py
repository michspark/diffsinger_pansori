"""python -m tools.l2mtx <check|tokenize|baseline|smoke|train|generate|eval|synth|report> [--config yaml]"""
from __future__ import annotations

import argparse
import json
import sys

from . import config as C


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tools.l2mtx")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check"); p.add_argument("--limit", type=int)
    sub.add_parser("tokenize")
    p = sub.add_parser("baseline"); p.add_argument("--top-p", type=float); p.add_argument("--tag", default="")
    p = sub.add_parser("smoke"); p.add_argument("--exp", default="E1"); p.add_argument("--steps", type=int, default=300)
    p = sub.add_parser("train"); p.add_argument("--exp", required=True); p.add_argument("--no-wandb", action="store_true")
    p = sub.add_parser("generate"); p.add_argument("--exp", required=True); p.add_argument("--top-p", type=float); p.add_argument("--tag", default="")
    sub.add_parser("eval")
    p = sub.add_parser("synth"); p.add_argument("--only-check", action="store_true")
    sub.add_parser("report")
    a = ap.parse_args(argv)
    cfg = C.load(a.config)
    if a.cmd == "check":
        from . import data
        rep = data.run(cfg, a.limit)
        print(json.dumps({k: rep[k] for k in ("funnel", "hours", "hours_qc_pass", "utts", "songs", "notes_per_syl",
                                               "split_utts", "leak", "beat")}, ensure_ascii=False, indent=1, default=str))
    elif a.cmd == "tokenize":
        from . import tokens
        print(json.dumps(tokens.run(cfg), ensure_ascii=False, indent=1))
    elif a.cmd == "baseline":
        from . import ngram
        print(json.dumps(ngram.run(cfg, a.top_p, a.tag), ensure_ascii=False, indent=1))
    elif a.cmd == "smoke":
        from . import train
        train.smoke(cfg, a.exp, a.steps)
    elif a.cmd == "train":
        from . import train
        train.train(cfg, a.exp, use_wandb=cfg.train.wandb and not a.no_wandb)
    elif a.cmd == "generate":
        from . import generate
        generate.run(cfg, a.exp, a.top_p, a.tag)
    elif a.cmd == "eval":
        from . import evaluate
        evaluate.run(cfg)
    elif a.cmd == "synth":
        from . import synth
        synth.run(cfg, only_check=a.only_check)
    elif a.cmd == "report":
        from . import report
        report.run(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
