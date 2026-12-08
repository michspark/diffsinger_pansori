"""python -m tools.beatgrid <subcommand> --config tools/beatgrid/config.yaml"""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import config as cfgmod
from . import io
from . import index as indexmod
from . import build as buildmod
from . import export_ds, serialize_cp, serialize_tuples, stats


def cmd_validate_inputs(cfg: cfgmod.Config) -> int:
    p = cfg.paths
    n_melody = sum(1 for _ in io.iter_jsonl(p.melody_data))
    n_segments = sum(1 for _ in io.iter_jsonl(p.segments))
    n_snapped = sum(1 for _ in io.iter_jsonl(p.lyrics_snapped))
    files = io.load_beat_label_files(p.beat_labels_dir)
    done = io.done_segments(files)
    hours = sum(s["end"] - s["start"] for _, _, s in done) / 3600
    tonic = io.read_json(p.tonic)
    spk = io.read_json(p.spk_map)
    corpus = io.read_jsonl(p.corpus)
    n_audio = len([f for f in os.listdir(p.audio_dir) if f.lower().endswith(".wav")])
    jl = p.jangdan_labels_dir
    n_jangdan = len([f for f in os.listdir(jl) if f.endswith(".json")]) if jl and os.path.isdir(jl) else None
    print(f"melody_data rows      {n_melody}")
    print(f"segments rows         {n_segments}")
    print(f"lyrics_snapped rows   {n_snapped}")
    print(f"beat label files      {len(files)}  done segments {len(done)}  ({hours:.2f} h, "
          f"{len({k for k, _, _ in done})} tracks)")
    print(f"tonic pieces          {len(tonic.get('pieces', {}))}")
    print(f"speakers              {len(spk.get('speakers', []))}")
    print(f"corpus blocks         {len(corpus)}")
    print(f"audio wavs            {n_audio}")
    if n_jangdan is None:
        print("jangdan_labels        (dir missing — warning, metadata only)")
    else:
        print(f"jangdan_labels files  {n_jangdan}" + ("  (empty — warning, metadata only)" if n_jangdan == 0 else ""))
    for k in cfg.missing_optional:
        print(f"warning: optional path missing: {k}")
    return 0


def cmd_index(cfg: cfgmod.Config) -> int:
    utts = indexmod.load_utterances(cfg)
    clocks = indexmod.load_clocks(cfg)
    groups = indexmod.assign_to_segments(utts, clocks, cfg.containment_tol_s)
    f = indexmod.funnel(groups)
    print(f"pieces {len(utts)}  utterances {sum(len(v) for v in utts.values())}  done segments {len(clocks)}")
    for k in ("contained", "usable_strict", "usable_relaxed", "usable_none"):
        print(f"{k:16s} {f['counts'].get(k, 0):7d}  {f['hours'].get(k, 0):6.2f} h")
    for k, v in sorted(f["counts"].items()):
        if k.startswith("reason_") or k == "opaque_overlap":
            print(f"{k:24s} {v:7d}")
    print(json.dumps({"n_merged_beats": sum(e["clock"].n_merged for e in clocks.values()),
                      "irregular_segments": sum(1 for e in clocks.values() if e["clock"].irregular)}))
    return 0


def cmd_inspect(cfg: cfgmod.Config, chunk_id: str) -> int:
    rows = [r for r in io.iter_jsonl(os.path.join(cfg.paths.out_dir, "chunks.jsonl")) if r["chunk_id"] == chunk_id]
    if not rows:
        print(f"no chunk {chunk_id}", file=sys.stderr)
        return 1
    r = rows[0]
    print(f"{r['chunk_id']}  {r['song_stem']}  {r['speaker']}  {r['mode']}  tonic {r['tonic']['name']} ({r['tonic']['level']})  "
          f"tempo {r['tempo_bpm']:.1f} bpm  jangdan {r['jangdan']['name']} ({r['jangdan']['source']})  split {r['split']}")
    print(f"bars {r['bar_start']}-{r['bar_end']}  ticks {r['tick0_abs']}+{r['n_ticks']}  {r['song_start']:.3f}-{r['song_end']:.3f} s  "
          f"qc all_pass={r['qc']['all_pass']}  utterances {[u['item_name'] for u in r['utterances']]}")
    print(f"{'on':>5} {'dur':>4} {'sec':>8} {'len':>6} {'bar':>3} {'beat':>4} {'pos':>3}  syl  midi  rel")
    t0 = r["tick0_abs"]
    for e in r["events"]:
        a, b = export_ds.tick_to_sec(r, t0 + e["on"]), export_ds.tick_to_sec(r, t0 + e["on"] + e["dur"])
        syl = "_" if e["k"] == "r" else ("-" if e["cont"] else e["syl"])
        midi = "" if e["k"] == "r" else f"{e['midi']} {pitch_name(e['midi'])}"
        rel = "" if e["k"] == "r" else f"{e['rel']:+d}"
        print(f"{e['on']:>5} {e['dur']:>4} {a:>8.3f} {b - a:>6.3f} {str(e['bar']):>3} {str(e['beat']):>4} {e['pos']:>3}  {syl:<3} {midi:<7} {rel}")
    t = serialize_tuples.serialize_chunk(r)
    print("\n[tuples]\n" + t["header"] + "\n" + t["lyrics"] + "\n" + t["target"])
    print("\n[score]\n" + export_ds.score_text(r))
    return 0


def pitch_name(midi: int) -> str:
    from .pitch import note_name
    return note_name(midi)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.beatgrid", description=__doc__)
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "config.yaml"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate-inputs", help="입력 파일 존재·건수 확인")
    sub.add_parser("index", help="발화 ↔ 박 세그먼트 조인 funnel 출력")
    b = sub.add_parser("build", help="chunks.jsonl + build_report.json 생성")
    b.add_argument("--qc-mode", choices=("strict", "relaxed", "none"), help="config의 qc_mode 덮어쓰기")
    sub.add_parser("validate", help="out_dir/chunks.jsonl 불변식 검사")
    for name, help_ in (("serialize", "LLM 튜플 텍스트 tuples/{split}.jsonl"), ("export-ds", "make_ds from-score 악보 scores/{split}/"),
                        ("serialize-cp", "compound 토큰 cp/{split}.jsonl + cp_vocab.json")):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--min-bars", type=int, help="기본 config.min_bars")
        sp.add_argument("--qc", choices=("strict", "relaxed", "none"), default="none", help="청크 QC 필터(기본 none)")
        if name == "serialize":
            sp.add_argument("--no-pos", action="store_true", help="박 내 위치 필드 생략")
    sub.add_parser("stats", help="report/report.md + json + 그림")
    ins = sub.add_parser("inspect", help="청크 하나를 초/tick/튜플/악보로 나란히 출력")
    ins.add_argument("--chunk", required=True, help="chunk_id")
    rs = sub.add_parser("resplit", help="split만 다시 계산")
    rs.add_argument("--seed", type=int)
    rs.add_argument("--singer-disjoint", action="store_true", default=None)
    args = ap.parse_args(argv)
    cfg = cfgmod.load_config(args.config)
    if args.cmd == "validate-inputs":
        return cmd_validate_inputs(cfg)
    if args.cmd == "index":
        return cmd_index(cfg)
    if args.cmd == "build":
        report = buildmod.build(cfg, args.qc_mode)
        print(json.dumps({k: report[k] for k in ("qc_mode", "chunks", "splits", "jangdan")}, ensure_ascii=False, indent=1))
        print(json.dumps(report["counters"], ensure_ascii=False))
        return 0
    if args.cmd == "inspect":
        return cmd_inspect(cfg, args.chunk)
    if args.cmd == "stats":
        rep = stats.run(cfg.paths.out_dir, cfg.max_bars)
        print(json.dumps({"n_chunks": rep["n_chunks"], "yield": rep["yield"]}, ensure_ascii=False))
        print(f"wrote {os.path.join(cfg.paths.out_dir, 'report', 'report.md')}")
        return 0
    if args.cmd == "resplit":
        print(json.dumps(buildmod.resplit(cfg, args.seed, args.singer_disjoint), ensure_ascii=False, indent=1))
        return 0
    if args.cmd in ("serialize", "export-ds", "serialize-cp"):
        rows = io.read_jsonl(os.path.join(cfg.paths.out_dir, "chunks.jsonl"))
        min_bars = args.min_bars if args.min_bars is not None else cfg.min_bars
        if args.cmd == "serialize":
            counts = serialize_tuples.write_split_files(rows, os.path.join(cfg.paths.out_dir, "tuples"), min_bars, args.qc,
                                                        emit_pos=not args.no_pos)
            print(json.dumps({"min_bars": min_bars, "qc": args.qc, "chunks": counts}, ensure_ascii=False))
        elif args.cmd == "serialize-cp":
            counts = serialize_cp.write_split_files(rows, os.path.join(cfg.paths.out_dir, "cp"), min_bars, args.qc)
            print(json.dumps({"min_bars": min_bars, "qc": args.qc, "chunks": counts}, ensure_ascii=False))
        else:
            n = export_ds.write_scores(rows, os.path.join(cfg.paths.out_dir, "scores"), min_bars, args.qc)
            print(json.dumps({"min_bars": min_bars, "qc": args.qc, "scores": n}, ensure_ascii=False))
        return 0
    if args.cmd == "validate":
        n = buildmod.validate_file(os.path.join(cfg.paths.out_dir, "chunks.jsonl"))
        print(f"validated {n} chunks")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
