"""python -m tools.l2m_llm <subcommand> --config tools/l2m_llm/config.yaml"""
from __future__ import annotations

import argparse
import os
import sys

import json

from . import config as cfgmod
from . import data as datamod
from . import grammar
from . import train as trainmod
from . import baselines, evaluate, export, textfmt


def smoke_generate(cfg: cfgmod.Config, best_dir: str, n: int) -> int:
    """smoke 뒤: 같은 n개 청크에 제약 생성 → parse/align/len 100%여야 한다."""
    from . import decode, generate
    model, tok, fmt = trainmod.load_model(best_dir)
    rows = datamod.load_split(cfg, "train")[:n]
    dec = decode.ConstrainedDecoder(model, tok, cfg.format, cfg.decode)
    path = generate.run_split(cfg, dec, rows, system="smoke", split="train", greedy=True, seed=0, log_every=5)
    import json as _json
    gen = [_json.loads(l) for l in open(path, encoding="utf-8")]
    ok = sum(r["ok"] for r in gen); par = sum(r["parse_ok"] for r in gen); al = sum(r["align_ok"] for r in gen); ln = sum(r["len_ok"] for r in gen)
    el = sum(r["elapsed_s"] for r in gen) / max(len(gen), 1)
    print(f"smoke generation: ok {ok}/{len(gen)}  parse {par}  align {al}  len {ln}  mean {el:.1f}s/chunk")
    print("sample:", gen[0]["text"][:300])
    return 0 if ok == len(gen) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.l2m_llm", description=__doc__)
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "config.yaml"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("show-config", help="설정 출력")
    sub.add_parser("prepare", help="실제 토크나이저로 토큰 통계·경계 검사(잘림 0이어야 함)")
    sub.add_parser("check-grammar", help="조각 토큰화 불변식: tok(' '+target) == 조각 토큰 연결 (train 전 행)")
    tr = sub.add_parser("train", help="전체 미세조정 → runs/{run}/best")
    tr.add_argument("--run", required=True); tr.add_argument("--resume", action="store_true"); tr.add_argument("--subset", type=int)
    tr.add_argument("--drop", nargs="*", default=[], help="프롬프트 헤더에서 뺄 필드(예: mode mode2)")
    g = sub.add_parser("generate", help="학습된 모델로 split 생성 → gen/{system}/{split}.jsonl")
    g.add_argument("--run", required=True); g.add_argument("--system", required=True); g.add_argument("--split", default="test")
    g.add_argument("--greedy", action="store_true"); g.add_argument("--seed", type=int, default=0); g.add_argument("--limit", type=int)
    g.add_argument("--swap-mode", action="store_true"); g.add_argument("--free", action="store_true", help="무제약 HF generate")
    g.add_argument("--drop", nargs="*", default=[], help="프롬프트 헤더에서 뺄 필드(학습과 같게)")
    b = sub.add_parser("baselines", help="random_same_mode · retrieval 기준선 생성"); b.add_argument("--split", default="test"); b.add_argument("--seed", type=int, default=0)
    ev = sub.add_parser("evaluate", help="gen/* 전 시스템 채점 → results/"); ev.add_argument("--split", default="test"); ev.add_argument("--systems", nargs="*")
    ins = sub.add_parser("inspect", help="GT와 생성을 음절별로 나란히"); ins.add_argument("--system", required=True); ins.add_argument("--chunk", required=True); ins.add_argument("--split", default="test")
    ex = sub.add_parser("export-ds", help="gen/{system}/scores/{split}/*.txt"); ex.add_argument("--system", required=True); ex.add_argument("--split", default="test")
    fl = sub.add_parser("field-loss", help="run별 completion 손실을 필드 종류별로(val) → results/field_loss_{split}.json")
    fl.add_argument("--runs", nargs="+", required=True); fl.add_argument("--split", default="val")
    sm = sub.add_parser("smoke", help="train 20청크 × 40 step 암기 테스트 + 제약 생성 확인")
    sm.add_argument("--run", default="smoke"); sm.add_argument("--n", type=int, default=20)
    args = ap.parse_args(argv)
    cfg = cfgmod.load_config(args.config)
    if args.cmd == "show-config":
        print(cfg)
        return 0
    if args.cmd in ("train", "smoke"):
        if getattr(args, "drop", None):
            cfg.format.header_fields = [f for f in cfg.format.header_fields if f not in set(args.drop)]
        if args.cmd == "train":
            trainmod.run(cfg, args.run, resume=args.resume, subset=args.subset)
            return 0
        summary = trainmod.run(cfg, args.run, subset=args.n, smoke=True)
        return smoke_generate(cfg, summary["best_dir"], args.n)
    if args.cmd == "generate":
        from . import decode, generate as genmod
        best = os.path.join(cfg.paths.out_dir, "runs", args.run, "best")
        model, tok, fmt = trainmod.load_model(best)
        if fmt.get("header_fields"):
            cfg.format.header_fields = list(fmt["header_fields"])
        for k in ("add_ticks", "lead_space", "rem_field"):          # 학습 때 형식을 그대로(없으면 config 값)
            if k in fmt:
                setattr(cfg.format, k, fmt[k])
        rows = datamod.load_split(cfg, args.split, min_bars=cfg.eval.min_bars, qc=cfg.eval.qc)
        dec = decode.ConstrainedDecoder(model, tok, cfg.format, cfg.decode)
        path = genmod.run_split(cfg, dec, rows, system=args.system, split=args.split, mode_variant="swap" if args.swap_mode else None,
                                greedy=args.greedy, seed=args.seed, system_fmt_drop=tuple(args.drop), limit=args.limit, free=args.free)
        gen = [json.loads(l) for l in open(path, encoding="utf-8")]
        print(json.dumps({"system": args.system, "n": len(gen), "ok": sum(r["ok"] for r in gen), "parse": sum(r["parse_ok"] for r in gen),
                          "align": sum(r["align_ok"] for r in gen), "len": sum(r["len_ok"] for r in gen),
                          "mean_s": round(sum(r["elapsed_s"] for r in gen) / max(len(gen), 1), 1), "path": path}, ensure_ascii=False))
        return 0
    if args.cmd == "baselines":
        meta = datamod.load_chunk_meta(cfg)
        train_rows = datamod.load_split(cfg, "train", min_bars=cfg.eval.min_bars, qc=cfg.eval.qc, meta=meta)
        test_rows = datamod.load_split(cfg, args.split, min_bars=cfg.eval.min_bars, qc=cfg.eval.qc, meta=meta)
        print(json.dumps(baselines.run_baselines(cfg, train_rows, test_rows, args.split, args.seed), ensure_ascii=False))
        return 0
    if args.cmd == "evaluate":
        res = evaluate.run(cfg, args.split, args.systems)
        print(open(res["paths"]["md"], encoding="utf-8").read())
        return 0
    if args.cmd == "field-loss":
        from . import fieldloss
        res = fieldloss.run(cfg, args.runs, args.split)
        print(fieldloss.table(res["runs"]))
        return 0
    if args.cmd == "inspect":
        rows = {r["chunk_id"]: r for r in datamod.load_split(cfg, args.split, min_bars=1, qc="none")}
        gens = {}
        with open(os.path.join(cfg.paths.out_dir, "gen", args.system, f"{args.split}.jsonl"), encoding="utf-8") as fp:
            for l in fp:
                g = json.loads(l); gens[g["chunk_id"]] = g
        print(export.inspect_text(rows[args.chunk], gens[args.chunk]))
        return 0
    if args.cmd == "export-ds":
        print(f"wrote {export.write_scores(cfg, args.system, args.split)} scores")
        return 0
    if args.cmd == "check-grammar":
        tok = datamod.load_tokenizer(cfg.paths.model_name)
        meta = datamod.load_chunk_meta(cfg)
        bad = []
        n = 0
        for split in ("train", "val", "test"):
            for row in datamod.load_split(cfg, split, meta=meta):
                fr = grammar.Fragments.build(tok, row["lyrics_list"], cfg.decode.max_dur, cfg.format.lead_space)
                n += 1
                comp = textfmt.completion_for(row, cfg.format)
                body = comp[1:] if cfg.format.lead_space else comp
                if fr.tokens_of_target(body) != tok.encode(comp, add_special_tokens=False):
                    bad.append(row["chunk_id"])
        print(f"fragment invariant holds on {n - len(bad)}/{n} rows" + (f"; violations: {bad[:10]}" if bad else ""))
        return 0 if not bad else 1
    if args.cmd == "prepare":
        tok = datamod.load_tokenizer(cfg.paths.model_name)
        meta = datamod.load_chunk_meta(cfg)
        ok = True
        for split in ("train", "val", "test"):
            rows = datamod.load_split(cfg, split, meta=meta)
            st = datamod.token_stats(tok, rows, cfg.format, cfg.train.max_len)
            print(split, json.dumps(st, ensure_ascii=False))
            ok &= st["boundary_ok"] == st["n"] and st["truncated"] == 0
        print("OK" if ok else "FAIL: boundary mismatch or truncation")
        return 0 if ok else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
