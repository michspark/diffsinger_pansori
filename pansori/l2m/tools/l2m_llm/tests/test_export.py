import re

import pytest

from tools.l2m_llm import data, export
from tools.l2m_llm.tests.test_generate import FakeDecoder
from tools.l2m_llm import generate
from tools.beatgrid import io


def parse_like_make_ds(text):
    comment = re.compile(r"(?:^|\s)#")
    out = []
    for raw in text.splitlines():
        line = comment.split(raw, maxsplit=1)[0].strip()
        if line:
            parts = line.split(); assert len(parts) == 3, raw
            out.append((parts[0], parts[1], float(parts[2])))
    return out


def test_gen_row_becomes_score_with_gt_clock(corpus):
    cfg = corpus.write()
    rows = data.load_split(cfg, "test", qc="none")
    path = generate.run_split(cfg, FakeDecoder(), rows, system="stub", split="test", greedy=True, seed=0)
    gen = io.read_jsonl(path)[0]
    meta = rows[0]["meta"]
    row = export.gen_to_chunk_row(gen, meta)
    assert row["tick0_abs"] == meta["tick0_abs"] and row["beat_times"] == meta["beat_times"]
    assert row["events"][0]["midi"] == meta["tonic"]["midi"] + row["events"][0]["rel"]
    lines = parse_like_make_ds(export.score_text(row))
    assert lines[0][0] == "마" and lines[0][1] == "C4"
    assert sum(l[2] for l in lines) == pytest.approx(meta["song_end"] - meta["song_start"], abs=1e-3)


def test_inspect_text_aligns_gt_and_generated_by_syllable(corpus):
    cfg = corpus.write()
    rows = data.load_split(cfg, "test", qc="none")
    path = generate.run_split(cfg, FakeDecoder(), rows, system="stub", split="test", greedy=True, seed=0)
    gen = io.read_jsonl(path)[0]
    txt = export.inspect_text(rows[0], gen)
    assert "마" in txt and "바" in txt and "GT" in txt and "gen" in txt
    assert "[score GT]" in txt and "[score gen]" in txt


def test_write_scores_creates_one_file_per_row(corpus):
    cfg = corpus.write()
    rows = data.load_split(cfg, "test", qc="none")
    generate.run_split(cfg, FakeDecoder(), rows, system="stub", split="test", greedy=True, seed=0)
    n = export.write_scores(cfg, system="stub", split="test")
    assert n == 1
    import os
    assert os.path.exists(os.path.join(cfg.paths.out_dir, "gen", "stub", "scores", "test", "p3_c.txt"))
