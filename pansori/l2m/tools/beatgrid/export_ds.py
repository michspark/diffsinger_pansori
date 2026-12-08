"""청크 → DiffSinger `make_ds.py from-score` 악보(계획 §5). 초는 그 행의 beat_times로 tick을 되돌려 실제 템포 곡선을 따른다."""
from __future__ import annotations

import math
import os

from . import pitch
from .serialize_tuples import select_rows


def tick_to_sec(row: dict, abs_tick: int) -> float:
    bt = row["beat_times"]
    beat = abs_tick / row["ticks_per_beat"] - row["beat_times_first_index"]
    i = min(max(int(math.floor(beat)), 0), len(bt) - 2)
    return bt[i] + (beat - i) * (bt[i + 1] - bt[i])


def score_lines(row: dict) -> list[tuple[str, str, float]]:
    out = []
    t0 = row["tick0_abs"]
    for e in row["events"]:
        a, b = tick_to_sec(row, t0 + e["on"]), tick_to_sec(row, t0 + e["on"] + e["dur"])
        dur = round(b - a, 4)
        if e["k"] == "r":
            out.append(("_", "rest", dur))
        else:
            out.append(("-" if e["cont"] else e["syl"], pitch.note_name(e["midi"]), dur))
    return out


def score_text(row: dict) -> str:
    head = (f"# {row['chunk_id']}  {row['mode']}  tonic {row['tonic']['name']}  tempo {row['tempo_bpm']:.0f} bpm  "
            f"jangdan {row['jangdan']['name'] or 'none'}  speaker {row['speaker']}\n"
            f"# {row['song_stem']}  {row['song_start']:.3f}-{row['song_end']:.3f} s\n")
    return head + "\n".join(f"{s}\t{n}\t{d:.4f}" for s, n, d in score_lines(row)) + "\n"


def write_scores(rows, out_dir: str, min_bars: int = 1, qc: str = "none") -> int:
    n = 0
    for r in select_rows(rows, min_bars, qc):
        d = os.path.join(out_dir, r["split"] or "unsplit")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"{r['chunk_id']}.txt"), "w", encoding="utf-8") as fp:
            fp.write(score_text(r))
        n += 1
    return n
