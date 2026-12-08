from tools.beatgrid import index
from tools.beatgrid.tests.conftest import UUID, SEG_START


def test_utterances_sorted_by_song_start_not_item_index(corpus):
    corpus.add_utt(1, SEG_START + 4.0, SEG_START + 6.0)
    corpus.add_utt(0, SEG_START + 1.0, SEG_START + 3.0)
    cfg = corpus.write()
    utts = index.load_utterances(cfg)[UUID]
    assert [u.item_name for u in utts] == [f"{UUID}_0000", f"{UUID}_0001"]
    assert utts[0].speaker == "테스트창자" and utts[0].melody is not None


def test_containment_uses_tolerance_and_marks_opaque(corpus):
    seg = corpus.add_beats()                      # [10.0, 40.3]
    corpus.add_utt(0, SEG_START + 1.0, seg["end"] + 0.03)   # 0.03 s past the end: contained
    corpus.add_utt(1, seg["end"] - 1.0, seg["end"] + 0.5)   # 0.5 s past: not contained
    corpus.add_utt(2, seg["end"] + 2.0, seg["end"] + 4.0)   # outside entirely
    cfg = corpus.write()
    clocks = index.load_clocks(cfg)
    assert list(clocks) == [(UUID, seg["id"])]
    utts = index.load_utterances(cfg)
    groups = index.assign_to_segments(utts, clocks, cfg.containment_tol_s)
    names = [(u.item_name, u.contained) for u in groups[(UUID, seg["id"])]]
    assert names == [(f"{UUID}_0000", True), (f"{UUID}_0001", False)]   # overlapping one is kept as opaque


def test_usable_reason_order_and_qc_modes(corpus):
    s_ok, _ = corpus.add_utt(0, 11.0, 13.0)
    corpus.add_utt(1, 13.0, 15.0, melody=False)
    corpus.add_utt(2, 15.0, 17.0, mode="창조")
    corpus.add_utt(3, 17.0, 19.0, qc_pass=False,
                   syllables=[{"syl": "가", "start": 0.0, "end": 1.0, "notes": [[60, 0.0, 1.0]]},
                              {"syl": "나", "start": 1.0, "end": 2.0, "notes": []}])
    corpus.add_utt(4, 19.0, 21.0, qc_pass=False,
                   syllables=[{"syl": "가", "start": 0.0, "end": 0.01, "notes": [[60, 0.0, 1.0]]},
                              {"syl": "나", "start": 0.01, "end": 2.0, "notes": [[62, 1.0, 2.0]]}])
    cfg = corpus.write()
    u = {x.item_name.split("_")[1]: x for x in index.load_utterances(cfg)[UUID]}
    assert index.usable_reason(u["0000"], "strict") is None
    assert index.usable_reason(u["0001"], "none") == "no_melody_row"
    assert index.usable_reason(u["0002"], "none") == "mode_not_kept"
    assert index.usable_reason(u["0003"], "strict") == "qc_fail"
    assert index.usable_reason(u["0003"], "relaxed") == "qc_fail"       # a syllable without a note fails even `none`
    assert index.usable_reason(u["0003"], "none") == "qc_fail"
    assert index.usable_reason(u["0004"], "strict") == "qc_fail"
    assert index.usable_reason(u["0004"], "relaxed") == "qc_fail"       # min_syl_dur 0.01 < 0.03
    assert index.usable_reason(u["0004"], "none") is None


def test_qc_flags_computed_from_syllables_when_qc_fields_missing():
    melody = {"qc": {"pass": False, "reason": "fewer notes than syllables"},
              "syllables": [{"syl": "가", "start": 0.0, "end": 0.5, "notes": [[60, 0.0, 0.5]]},
                            {"syl": "나", "start": 0.5, "end": 1.0, "notes": []}]}
    assert index.qc_flags(melody) == {"strict": False, "relaxed": False, "none": False}
    melody["syllables"][1]["notes"] = [[62, 0.5, 1.0]]
    assert index.qc_flags(melody) == {"strict": False, "relaxed": True, "none": True}
