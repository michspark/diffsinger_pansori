import pytest

from tools.beatgrid import jangdan
from tools.beatgrid.tests.conftest import STEM, UUID


@pytest.mark.parametrize("raw, want", [
    ("중머리", "중모리"), ("중몰이", "중모리"), ("잦은 머리", "자진모리"), ("자진머리", "자진모리"), ("진양조", "진양"),
    ("늦은 중머리", "늦은중모리"), ("휘몰이", "휘모리"), ("엇중몰이", "엇중모리"), ("단중몰이", "단중모리"), ("세마치", "세마치"),
])
def test_normalize_spellings(raw, want):
    assert jangdan.normalize_jangdan(raw) == want


def row(start, end, blocks=()):
    return {"uuid": UUID, "song_stem": STEM, "song_start": start, "song_end": end,
            "utterances": [{"book_source": "book", "book_ref": {"book": "심청가", "block": b, "span": [0, 1]}}
                           for b in blocks]}


def test_span_labels_win_and_use_the_chunk_midpoint(corpus):
    corpus.jangdan_labels[STEM] = {"stem": STEM, "duration": 100.0, "status": "done", "note": "",
                                   "spans": [{"start": 0.0, "end": 20.0, "jangdan": "아니리"},
                                             {"start": 20.0, "end": 100.0, "jangdan": "중모리"}]}
    corpus.audio_suffix = "자진모리"
    src = jangdan.JangdanSources(corpus.write())
    assert src.for_chunk(row(10.0, 16.0, blocks=[2])) == {"name": "아니리", "source": "labels", "confidence": 1.0, "votes": None}
    out = src.for_chunk(row(18.0, 26.0))
    assert out["name"] == "중모리" and out["source"] == "labels" and out["confidence"] == pytest.approx(0.75)


def test_filename_suffix_beats_corpus_vote(corpus):
    corpus.audio_suffix = "중머리"
    src = jangdan.JangdanSources(corpus.write())
    assert src.for_chunk(row(10.0, 16.0, blocks=[2, 2])) == {"name": "중모리", "source": "filename", "confidence": 1.0, "votes": None}


def test_corpus_vote_is_per_chunk_majority_ignoring_aniri(corpus):
    src = jangdan.JangdanSources(corpus.write())
    out = src.for_chunk(row(10.0, 16.0, blocks=[1, 1, 2, 0]))
    assert out["confidence"] == pytest.approx(2 / 3, abs=1e-3)
    assert {k: v for k, v in out.items() if k != "confidence"} == {"name": "중모리", "source": "corpus", "votes": {"중모리": 2, "자진모리": 1}}


def test_no_source_gives_nulls(corpus):
    src = jangdan.JangdanSources(corpus.write())
    assert src.for_chunk(row(10.0, 16.0)) == {"name": None, "source": None, "confidence": None, "votes": None}
    assert src.for_chunk(row(10.0, 16.0, blocks=[0])) == {"name": None, "source": None, "confidence": None, "votes": None}
