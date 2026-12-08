from tools.beatgrid import __main__ as cli
from tools.beatgrid import io, stats


def S(syl, *notes):
    return {"syl": syl, "start": notes[0][1], "end": notes[-1][2], "notes": [list(n) for n in notes]}


def test_stats_report_has_yield_table_and_core_numbers(corpus):
    corpus.add_beats()
    corpus.add_utt(0, 10.0, 16.0, text="가나다", book_block=1)
    corpus.add_utt(1, 16.0, 22.0, text="라마", qc_pass=False,
                   syllables=[S("라", (60, 0.0, 2.0), (62, 2.0, 3.0)), S("마", (64, 3.0, 6.0))])
    cfg = corpus.write()
    assert cli.main(["--config", cfg.source_path, "build", "--qc-mode", "none"]) == 0
    assert cli.main(["--config", cfg.source_path, "stats"]) == 0
    rep = io.read_json(corpus.root / "out" / "report" / "report.json")
    md = (corpus.root / "out" / "report" / "report.md").read_text(encoding="utf-8")
    # 수율표: min_bars × qc_mode
    assert rep["yield"]["1"]["none"]["chunks"] == 1 and rep["yield"]["1"]["strict"]["chunks"] == 0
    assert rep["yield"]["2"]["none"]["hours"] > 0
    assert rep["funnel"]["contained"] == 2
    assert rep["melisma"]["notes_per_syllable"] > 1.0 and 0 < rep["melisma"]["syllables_with_melisma_frac"] < 1
    assert rep["tempo"]["median_bpm"] == 120.0
    assert rep["jangdan"]["by_source"]["corpus"] == 1
    assert rep["rounding"]["mean_ms_median"] >= 0
    assert "수율" in md and "| min_bars" in md and "멜리스마" in md
    assert (corpus.root / "out" / "report" / "tempo_hist.png").exists()


def test_stats_handle_zero_rows():
    rep = stats.compute([], None)
    assert rep["n_chunks"] == 0 and rep["yield"]["1"]["none"]["chunks"] == 0
    md = stats.to_markdown(rep)
    assert "청크 0개" in md
