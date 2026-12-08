"""split 순회 생성 → gen/{system}/{split}.jsonl (계획 §5 출력 행)."""
from __future__ import annotations

import dataclasses
import os
import time

from tools.beatgrid import io

from . import textfmt
from .config import Config


def other_mode(mode_binary: str) -> str:
    return "우조" if mode_binary == "계면조" else "계면조"


def run_split(cfg: Config, decoder, rows: list[dict], system: str, split: str, mode_variant: str | None = None,
              greedy: bool = False, seed: int = 0, system_fmt_drop=(), limit: int | None = None, free: bool = False,
              out_dir: str | None = None, log_every: int = 10) -> str:
    fmt = dataclasses.replace(cfg.format, header_fields=[f for f in cfg.format.header_fields if f not in set(system_fmt_drop)])
    out_rows = []
    for i, row in enumerate(rows[:limit] if limit else rows):
        meta = row["meta"]
        header = row["header"]
        requested = meta["mode_binary"]
        if mode_variant == "swap":
            requested = other_mode(meta["mode_binary"])
            header = textfmt.swap_mode_header(header, requested)
        prompt = textfmt.build_prompt(row, meta, fmt, header=header)
        t0 = time.time()
        if free:
            res = decoder.free_generate(prompt, row["lyrics_list"], meta["n_ticks"], seed=seed)
        else:
            res = decoder.generate(prompt, row["lyrics_list"], meta["n_ticks"], greedy=greedy, seed=seed)
        out_rows.append({"chunk_id": row["chunk_id"], "system": system, "split": split, "header_used": prompt.split("\n", 1)[0],
                         "lyrics": row["lyrics"], "target_ticks": meta["n_ticks"], "requested_mode": requested,
                         "orig_mode": meta["mode_binary"], "n_bars": row["n_bars"], "text": res["text"], "events": res["events"],
                         "n_ticks": res["n_ticks"], "n_tuples": res["n_tuples"], "ok": res["ok"], "parse_ok": res["parse_ok"],
                         "align_ok": res["align_ok"], "len_ok": res["len_ok"], "truncated": res["truncated"],
                         **({"raw_text": res["raw_text"]} if res.get("raw_text") not in (None, res["text"]) else {}), "n_steps": res.get("n_steps"), "padded_ticks": res.get("padded_ticks", 0), "seed": seed, "greedy": greedy, "elapsed_s": round(time.time() - t0, 2)})
        if log_every and (i + 1) % log_every == 0:
            print(f"[{system}/{split}] {i + 1}/{len(rows)}  ok {sum(r['ok'] for r in out_rows)}  last {out_rows[-1]['elapsed_s']}s", flush=True)
    d = os.path.join(out_dir or cfg.paths.out_dir, "gen", system)
    path = os.path.join(d, f"{split}.jsonl")
    io.write_jsonl(path, out_rows)
    return path
