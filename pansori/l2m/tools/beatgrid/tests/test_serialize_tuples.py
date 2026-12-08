import json

import pytest

from tools.beatgrid import __main__ as cli
from tools.beatgrid import io, serialize_tuples as st
from tools.beatgrid.tests.conftest import UUID


def S(syl, *notes):
    return {"syl": syl, "start": notes[0][1], "end": notes[-1][2], "notes": [list(n) for n in notes]}


def build_rows(corpus, qc="none"):
    cfg = corpus.write()
    assert cli.main(["--config", cfg.source_path, "build", "--qc-mode", qc]) == 0
    return io.read_jsonl(corpus.root / "out" / "chunks.jsonl"), cfg


def test_exact_text_for_a_simple_chunk(corpus):
    corpus.add_beats()
    corpus.add_utt(0, 10.0, 12.0, text="가나", syllables=[S("가", (60, 0.0, 1.0)), S("나", (61, 1.0, 2.0))])
    rows, _ = build_rows(corpus)
    out = st.serialize_chunk(rows[0])
    assert out["header"] == "<mode=계면조> <mode2=계면조> <tonic=C4> <tempo=120> <jangdan=none> <tpb=12>"
    assert out["lyrics"] == "가 나"
    assert out["target"] == "(가,0,0,0,24) (나,1,0,0,24) (_,R,R,0,96)"
    assert out["chunk_id"] == rows[0]["chunk_id"] and out["n_bars"] == 1 and out["split"] == rows[0]["split"]


def test_round_trip_with_melisma_rests_and_clamping(corpus):
    corpus.add_beats()
    corpus.add_utt(0, 10.0, 13.0, text="아이", syllables=[S("아", (69, 0.0, 0.4), (71, 0.6, 1.0)), S("이", (100, 1.3, 2.0))])
    rows, _ = build_rows(corpus)
    row = rows[0]
    out = st.serialize_chunk(row)
    parsed = st.parse_tuples(out["target"])
    assert [p["syl"] for p in parsed] == ["아", "-", "_", "이", "_"]
    assert parsed[3]["deg"] == 0 and parsed[3]["oct"] == 2                 # tonic lands on C5=72 (register 71); rel 28 → clamped to 24
    assert st.tuples_match_events(parsed, row) == {"n": len(row["events"]), "pos_mismatch": 0}
    rebuilt = st.tuples_to_events(parsed)
    assert [(e["on"], e["dur"]) for e in rebuilt] == [(e["on"], e["dur"]) for e in row["events"]]


def test_pos_is_optional_and_parser_accepts_both(corpus):
    corpus.add_beats()
    corpus.add_utt(0, 10.0, 12.0, text="가나")
    rows, _ = build_rows(corpus)
    out = st.serialize_chunk(rows[0], emit_pos=False)
    assert out["target"].startswith("(가,0,0,24) (나,1,0,24)")
    parsed = st.parse_tuples(out["target"])
    assert parsed[0]["pos"] is None and parsed[0]["dur"] == 24
    assert st.tuples_match_events(parsed, rows[0])["pos_mismatch"] == 0


def test_cli_writes_split_files_filtered_by_min_bars_and_qc(corpus):
    corpus.add_beats()
    corpus.add_utt(0, 10.0, 16.0, text="가나다")                        # bar 0, qc pass
    corpus.add_utt(1, 16.0, 22.0, text="라마바", qc_pass=False)          # bar 1, qc fail → same run under none
    rows, cfg = build_rows(corpus)
    assert [r["n_bars"] for r in rows] == [2]
    assert cli.main(["--config", cfg.source_path, "serialize", "--min-bars", "1", "--qc", "none"]) == 0
    files = sorted(p.name for p in (corpus.root / "out" / "tuples").iterdir())
    split = rows[0]["split"]
    assert f"{split}.jsonl" in files and f"{split}.txt" in files
    assert len(io.read_jsonl(corpus.root / "out" / "tuples" / f"{split}.jsonl")) == 1
    assert cli.main(["--config", cfg.source_path, "serialize", "--min-bars", "1", "--qc", "strict"]) == 0
    assert len(io.read_jsonl(corpus.root / "out" / "tuples" / f"{split}.jsonl")) == 0
