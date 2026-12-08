import copy
import json

import pytest

from tools.beatgrid import __main__ as cli
from tools.beatgrid import io, schema
from tools.beatgrid.tests.conftest import UUID, STEM


def built(corpus, extra_args=()):
    cfgpath = corpus.write().source_path
    assert cli.main(["--config", cfgpath, "build", *extra_args]) == 0
    rows = io.read_jsonl(corpus.root / "out" / "chunks.jsonl")
    report = io.read_json(corpus.root / "out" / "build_report.json")
    return rows, report, cfgpath


def test_build_writes_one_validated_chunk_with_metadata(corpus):
    corpus.add_beats()
    corpus.add_utt(0, 11.0, 13.0, text="가나", book_block=1)
    corpus.add_utt(1, 13.0, 15.5, text="다라마", book_block=1)
    rows, report, cfgpath = built(corpus)
    assert len(rows) == 1
    r = rows[0]
    schema.validate_chunk(r)
    assert r["chunk_id"] == f"{UUID}_s0010000_b0000"
    assert (r["uuid"], r["song_stem"], r["speaker"]) == (UUID, STEM, "테스트창자")
    assert (r["mode"], r["mode_binary"]) == ("계면조", "계면조")
    assert (r["bar_start"], r["bar_end"], r["n_bars"], r["beats_per_bar"]) == (0, 1, 1, [12])
    assert (r["tick0_abs"], r["n_ticks"], r["bar_tick0_abs"]) == (0, 144, 0)
    assert r["downbeat_ticks_abs"] == [0, 144]
    assert len(r["beat_times"]) == 13 and r["beat_times"][0] == pytest.approx(10.0) and r["beat_times_first_index"] == 0
    assert (r["song_start"], r["song_end"]) == (pytest.approx(10.0), pytest.approx(16.0))
    assert r["tempo_bpm"] == pytest.approx(120.0)
    assert r["tonic"] == {"pc": 0, "midi": 60, "name": "C4", "level": "span"}
    assert r["lyrics"] == list("가나다라마") and r["n_syllables"] == 5
    assert [u["item_name"] for u in r["utterances"]] == [f"{UUID}_0000", f"{UUID}_0001"]
    assert r["utterances"][0]["qc_pass"] is True and r["utterances"][0]["book_source"] == "book"
    e = [x for x in r["events"] if x["k"] == "n"][0]
    assert {"syl", "cont", "midi", "rel", "deg", "oct", "on", "dur", "bar", "beat", "pos", "utt", "si", "ni"} <= set(e)
    assert e["midi"] == 60 and e["rel"] == 0 and e["bar"] == 0 and e["beat"] == 2 and e["pos"] == 0
    assert r["qc"]["all_pass"] is True
    assert r["jangdan"] == {"name": "중모리", "source": "corpus", "confidence": 1.0, "votes": {"중모리": 2}}
    assert r["split"] in ("train", "val", "test")
    assert report["funnel"]["contained"] == 2 and report["chunks"]["total"] == 1
    assert cli.main(["--config", cfgpath, "validate"]) == 0


def test_build_respects_qc_mode_none_and_records_flags(corpus):
    corpus.add_beats()
    corpus.add_utt(0, 11.0, 13.0, text="가나")
    corpus.add_utt(1, 13.0, 15.5, text="다라", qc_pass=False)
    rows, report, _ = built(corpus, ["--qc-mode", "none"])
    assert len(rows) == 1 and rows[0]["qc"]["all_pass"] is False and rows[0]["qc"]["all_relaxed"] is True
    assert [u["qc_pass"] for u in rows[0]["utterances"]] == [True, False]


@pytest.mark.parametrize("mutate, msg", [
    (lambda r: r["events"][1].__setitem__("on", r["events"][1]["on"] + 1), "tiling"),
    (lambda r: r["events"].__setitem__(0, {**r["events"][0], "cont": True}), "cont"),
    (lambda r: r["events"][0].__setitem__("pos", 5), "pos"),
    (lambda r: r.__setitem__("n_syllables", 99), "syllable"),
    (lambda r: r["events"][-1].__setitem__("dur", r["events"][-1]["dur"] + 1), "n_ticks"),
])
def test_validate_chunk_rejects_broken_rows(corpus, mutate, msg):
    corpus.add_beats()
    corpus.add_utt(0, 10.0, 12.0, text="가나")
    rows, _, _ = built(corpus)
    bad = copy.deepcopy(rows[0])
    mutate(bad)
    with pytest.raises(ValueError, match=msg):
        schema.validate_chunk(bad)


def test_inspect_prints_seconds_ticks_tuples_and_score_for_one_chunk(corpus, capsys):
    corpus.add_beats()
    corpus.add_utt(0, 10.0, 12.0, text="가나")
    rows, _, cfgpath = built(corpus)
    cid = rows[0]["chunk_id"]
    assert cli.main(["--config", cfgpath, "inspect", "--chunk", cid]) == 0
    out = capsys.readouterr().out
    assert cid in out and "(가,0,0,0,24)" in out and "가\tC4\t1.0000" in out and "10.000" in out
