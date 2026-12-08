"""python -m tools.l2mtx <check|tokenize|baseline|smoke|train|generate|eval|synth|report|compose|speakers|bundle|unbundle> [--config yaml]"""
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
    p = sub.add_parser("compose", help="가사 → 선율 → 판소리 목소리")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--lyrics", help="한글 가사(띄어쓰기·문장부호는 무시)")
    g.add_argument("--lyrics-file", help="가사 텍스트 파일(UTF-8)")
    p.add_argument("--spk", required=True, help="창자 이름 (목록: speakers)")
    p.add_argument("--name", default="compose", help="결과 폴더 이름 (07_compose/<name>/)")
    p.add_argument("--n", type=int, help="선율 몇 개 뽑을지")
    p.add_argument("--exp"); p.add_argument("--top-p", type=float); p.add_argument("--seed", type=int)
    p.add_argument("--center", type=float, help="선율 중앙 음높이(MIDI). 안 주면 창자의 평소 음역")
    p.add_argument("--div", type=int, choices=(2, 3)); p.add_argument("--bpm", type=float)
    p.add_argument("--no-synth", action="store_true", help="악보(txt)까지만")
    sub.add_parser("speakers", help="합성 가능한 창자 목록")
    p = sub.add_parser("bundle", help="생성에 필요한 학습 결과물을 tar로 묶기")
    p.add_argument("--out", required=True); p.add_argument("--exps", nargs="+")
    p = sub.add_parser("unbundle", help="bundle tar를 제자리에 풀기")
    p.add_argument("tar")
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
    elif a.cmd == "compose":
        from . import compose
        text = a.lyrics if a.lyrics is not None else open(a.lyrics_file, encoding="utf-8").read()
        compose.run(cfg, text, a.spk, n=a.n, exp=a.exp, top_p=a.top_p, seed=a.seed, center=a.center,
                    div=a.div, bpm=a.bpm, name=a.name, synth=not a.no_synth)
    elif a.cmd == "speakers":
        from . import compose
        compose.list_speakers(cfg)
    elif a.cmd == "bundle":
        from . import bundle
        bundle.bundle(cfg, a.out, a.exps or sorted({cfg.compose.exp, "E1", "E4"}))
    elif a.cmd == "unbundle":
        from . import bundle
        bundle.unbundle(cfg, a.tar)
    return 0


if __name__ == "__main__":
    sys.exit(main())
