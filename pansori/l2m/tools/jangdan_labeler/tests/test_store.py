import json

import numpy as np
import pytest
import soundfile as sf

from tools.jangdan_labeler import store

NAMES = ["진양", "중모리", "아니리", "미정"]


def sp(*triples):
    return [{"start": s, "end": e, "jangdan": j} for s, e, j in triples]


# ---- validate_spans ----

def test_valid_partition_passes_and_rounds_to_ms():
    out = store.validate_spans(sp((0, 10.00049, "진양"), (10.0004, 20, "미정")), 20.0, NAMES)
    assert out == sp((0.0, 10.0, "진양"), (10.0, 20.0, "미정"))


@pytest.mark.parametrize("spans, msg", [
    ([], "1개"),
    (sp((1, 20, "진양")), "0"),
    (sp((0, 19, "진양")), "duration"),
    (sp((0, 10, "진양"), (11, 20, "미정")), "이어지지"),
    (sp((0, 10, "진양"), (9, 20, "미정")), "이어지지"),
    (sp((0, 10, "진양"), (10, 10, "미정"), (10, 20, "미정")), "길이"),
    (sp((0, 20, "세마치")), "모르는"),
])
def test_invalid_partitions_rejected(spans, msg):
    with pytest.raises(ValueError, match=msg):
        store.validate_spans(spans, 20.0, NAMES)


# ---- draft_spans ----

def test_draft_without_reference_is_one_unknown_span():
    assert store.draft_spans(30.0, []) == sp((0.0, 30.0, "미정"))


def test_draft_cuts_aniri_out_of_unknown():
    ref = [(0, 5, "아니리"), (5, 12, "계면조"), (12, 15, "아니리"), (15, 30, "우조")]
    assert store.draft_spans(30.0, ref) == sp(
        (0.0, 5.0, "아니리"), (5.0, 12.0, "미정"), (12.0, 15.0, "아니리"), (15.0, 30.0, "미정"))


def test_draft_clips_merges_overlaps_and_absorbs_slivers():
    # 겹치는 아니리 둘은 하나로, 곡 끝 밖은 잘라내고, 0.1초 틈은 앞 구간에 흡수한다
    ref = [(2, 6, "아니리"), (5, 8, "아니리"), (8.1, 9, "아니리"), (25, 40, "아니리")]
    out = store.draft_spans(30.0, ref)
    assert out == sp((0.0, 2.0, "미정"), (2.0, 9.0, "아니리"), (9.0, 25.0, "미정"), (25.0, 30.0, "아니리"))
    store.validate_spans(out, 30.0, NAMES)


def test_draft_fills_non_aniri_with_given_jangdan():
    ref = [(0, 5, "아니리"), (5, 30, "계면조")]
    assert store.draft_spans(30.0, ref, fill="중모리") == sp((0.0, 5.0, "아니리"), (5.0, 30.0, "중모리"))
    assert store.draft_spans(30.0, [], fill="중모리") == sp((0.0, 30.0, "중모리"))


def test_etc_label_passes_validation_when_configured():
    store.validate_spans(sp((0, 20, "기타")), 20.0, NAMES + ["기타"])


# ---- filename_jangdan ----

ALIASES = {"중머리": "중모리", "중모리": "중모리", "진양조": "진양", "진양": "진양", "자진중모리": "기타"}


@pytest.mark.parametrize("stem, want", [
    ("01ed19bb-06-김소희-춘향가_사랑가_중머리", "중모리"),
    ("01ed19bb-06-김소희-춘향가_쑥대머리_진양조", "진양"),
    ("01ed19bb-06-김소희-춘향가_어사출두_자진중모리", "기타"),
    ("01ed19bb-06-김소희-춘향가_군로사령_대목", None),
    ("01ed19bb-06-김소희-심청가_초경이경삼사오경이진양", None),   # 이름 중간 표기는 무시
])
def test_filename_jangdan(stem, want):
    assert store.filename_jangdan(stem, ALIASES) == want


def test_filename_jangdan_normalizes_nfd():
    import unicodedata
    stem = unicodedata.normalize("NFD", "01ed19bb-06-김소희-춘향가_사랑가_중머리")
    assert store.filename_jangdan(stem, ALIASES) == "중모리"


# ---- reference / keys ----

def test_track_key_is_hex_prefix():
    assert store.track_key("01ED19bb-06-김소희-춘향가_자진모리") == "01ed19bb"


def test_load_ref_reads_label_studio_export(tmp_path):
    data = [{"file_upload": "abcd1234-01-x.mp3", "annotations": [{"result": [
        {"value": {"start": 0, "end": 3.5, "labels": ["아니리"]}},
        {"value": {"start": 3.5, "end": 9, "labels": ["우조"]}},
        {"value": {"labels": ["깨진 행"]}},
    ]}]}, {"file_upload": "ffff0000-02-y.mp3", "annotations": []}]
    p = tmp_path / "labels.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    ref = store.load_ref(str(p))
    assert ref["abcd1234"] == [(0.0, 3.5, "아니리"), (3.5, 9.0, "우조")]
    assert ref["ffff0000"] == []


# ---- io ----

def test_write_json_atomic_keeps_one_backup(tmp_path):
    p = tmp_path / "sub" / "a.json"
    store.write_json_atomic(str(p), {"v": 1})
    store.write_json_atomic(str(p), {"v": 2})
    assert store.read_json(str(p)) == {"v": 2}
    assert store.read_json(str(p) + ".bak") == {"v": 1}
    assert store.read_json(str(tmp_path / "missing.json")) is None


def _wav(tmp_path, seconds, sr=8000):
    t = np.arange(int(seconds * sr)) / sr
    x = 0.5 * np.sin(2 * np.pi * 220 * t)
    x[: sr] = 0.0                                   # 첫 1초는 무음
    path = tmp_path / "x.wav"
    sf.write(str(path), np.stack([x, x * 0.2], axis=1), sr, subtype="PCM_16")
    return str(path)


def test_duration_floors_to_ms(tmp_path):
    path = _wav(tmp_path, 2.0, sr=8000)
    sf.write(path, np.zeros(16001), 8000)            # 2.000125초
    assert store.audio_duration(path) == 2.0


def test_peaks_shape_and_range(tmp_path):
    path = _wav(tmp_path, 3.0)
    peaks = store.compute_peaks(path, per_sec=50)
    assert len(peaks) == 150
    assert max(peaks[:50]) == 0.0
    assert all(0.45 <= v <= 0.51 for v in peaks[55:])


def test_peaks_cached(tmp_path):
    path = _wav(tmp_path, 1.5)
    cache = tmp_path / "peaks"
    a = store.cached_peaks(path, "x", str(cache))
    assert (cache / "x.json").exists()
    b = store.cached_peaks(path, "x", str(cache))
    assert a == b
