from tools.beatgrid import __main__ as cli
from tools.beatgrid import io, serialize_cp as cp, serialize_tuples as st


def S(syl, *notes):
    return {"syl": syl, "start": notes[0][1], "end": notes[-1][2], "notes": [list(n) for n in notes]}


def build_rows(corpus):
    cfg = corpus.write()
    assert cli.main(["--config", cfg.source_path, "build", "--qc-mode", "none"]) == 0
    return io.read_jsonl(corpus.root / "out" / "chunks.jsonl"), cfg


def test_vocab_sizes_follow_the_plan(corpus):
    corpus.add_beats()
    corpus.add_utt(0, 10.0, 13.0, text="아이", syllables=[S("아", (69, 0.0, 0.4), (71, 0.6, 1.0)), S("이", (61, 1.3, 2.0))])
    rows, _ = build_rows(corpus)
    v = cp.build_vocab(rows)
    assert len(v["DEG"]) == 16 and len(v["OCT"]) == 8 and len(v["POS"]) == 15 and len(v["DUR"]) == 55
    assert len(v["SYL"]) == 2 + 3 + 3                       # 아, 이 + '-', '_', UNK + PAD/BOS/EOS
    assert v["DEG"]["PAD"] == 0 and v["DEG"]["BOS"] == 1 and v["DEG"]["EOS"] == 2


def test_round_trip_exact_below_48_ticks_and_representative_above(corpus):
    corpus.add_beats()
    corpus.add_utt(0, 10.0, 13.0, text="아이", syllables=[S("아", (69, 0.0, 0.4), (71, 0.6, 1.0)), S("이", (61, 1.3, 2.0))])
    rows, _ = build_rows(corpus)
    row = rows[0]
    v = cp.build_vocab(rows)
    enc = cp.encode_chunk(row, v)
    assert len(enc["tokens"]) == len(row["events"]) and all(len(t) == 5 for t in enc["tokens"])
    parsed = cp.decode_tokens(enc["tokens"], v)
    # 마지막 쉼(96 tick 넘김)은 넘침 bin의 대표값으로 돌아온다 = 관측된 넘침 길이의 중앙값 = 그 길이 자체
    assert parsed[-1]["dur"] == row["events"][-1]["dur"] > 48
    assert st.tuples_match_events(parsed, row) == {"n": len(row["events"]), "pos_mismatch": 0}
    assert enc["meta"]["MODE"] == "MODE_계면조" and enc["meta"]["TONIC"].startswith("TONIC_") and enc["meta"]["JANGDAN"] == "JANGDAN_NONE"


def test_cli_writes_cp_files_and_vocab(corpus):
    corpus.add_beats()
    corpus.add_utt(0, 10.0, 16.0, text="가나다")
    corpus.add_utt(1, 16.0, 22.0, text="라마바")
    rows, cfg = build_rows(corpus)
    assert cli.main(["--config", cfg.source_path, "serialize-cp", "--min-bars", "1"]) == 0
    assert (corpus.root / "out" / "cp" / "cp_vocab.json").exists()
    items = io.read_jsonl(corpus.root / "out" / "cp" / f"{rows[0]['split']}.jsonl")
    assert len(items) == 1 and items[0]["chunk_id"] == rows[0]["chunk_id"]
