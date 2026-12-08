import re

import pytest

from tools.beatgrid import __main__ as cli
from tools.beatgrid import export_ds, io


def S(syl, *notes):
    return {"syl": syl, "start": notes[0][1], "end": notes[-1][2], "notes": [list(n) for n in notes]}


def build_rows(corpus):
    cfg = corpus.write()
    assert cli.main(["--config", cfg.source_path, "build", "--qc-mode", "none"]) == 0
    return io.read_jsonl(corpus.root / "out" / "chunks.jsonl"), cfg


def parse_like_make_ds(text):
    """make_ds.parse_score와 같은 규칙: 줄 시작/공백 뒤 '#'는 주석, 3필드."""
    comment = re.compile(r"(?:^|\s)#")
    out = []
    for raw in text.splitlines():
        line = comment.split(raw, maxsplit=1)[0].strip()
        if not line:
            continue
        parts = line.split()
        assert len(parts) == 3, raw
        out.append((parts[0], parts[1], float(parts[2])))
    return out


def test_score_lines_follow_from_score_grammar_and_sum_to_chunk_length(corpus):
    corpus.add_beats()
    corpus.add_utt(0, 10.0, 13.0, text="아이", syllables=[S("아", (69, 0.0, 0.4), (71, 0.6, 1.0)), S("이", (61, 1.3, 2.0))])
    rows, _ = build_rows(corpus)
    row = rows[0]
    lines = parse_like_make_ds(export_ds.score_text(row))
    assert [(l[0], l[1]) for l in lines] == [("아", "A4"), ("-", "B4"), ("_", "rest"), ("이", "C#4"), ("_", "rest")]
    assert lines[0][0] != "-"
    assert sum(l[2] for l in lines) == pytest.approx(row["song_end"] - row["song_start"], abs=1e-3)
    assert lines[0][2] == pytest.approx(14 / 24, abs=1e-3)      # 14 ticks at 0.5 s/beat


def test_cli_writes_one_score_per_chunk_under_split_dirs(corpus):
    corpus.add_beats()
    corpus.add_utt(0, 10.0, 16.0, text="가나다")
    corpus.add_utt(1, 16.0, 22.0, text="라마바")
    rows, cfg = build_rows(corpus)
    assert cli.main(["--config", cfg.source_path, "export-ds", "--min-bars", "1"]) == 0
    path = corpus.root / "out" / "scores" / rows[0]["split"] / f"{rows[0]['chunk_id']}.txt"
    assert path.exists()
    assert parse_like_make_ds(path.read_text(encoding="utf-8"))[0][0] == "가"
