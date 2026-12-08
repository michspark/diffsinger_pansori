import unicodedata

from tools.beatgrid import io


def test_track_key_is_lowercased_8hex_prefix():
    assert io.track_key("01ED19bb-06-김소희-춘향가_군로사령") == "01ed19bb"
    assert io.track_key("02b8fd02") == "02b8fd02"


def test_nfc_normalizes_decomposed_hangul():
    nfd = unicodedata.normalize("NFD", "중모리")
    assert nfd != "중모리"
    assert io.nfc(nfd) == "중모리"


def test_jsonl_roundtrip(tmp_path):
    rows = [{"a": 1, "s": "한글"}, {"a": 2, "s": None}]
    path = tmp_path / "x.jsonl"
    io.write_jsonl(path, rows)
    assert io.read_jsonl(path) == rows
    assert "한글" in path.read_text(encoding="utf-8")  # ensure_ascii=False


def test_write_jsonl_is_atomic_and_keeps_old_file_on_failure(tmp_path):
    path = tmp_path / "x.jsonl"
    io.write_jsonl(path, [{"a": 1}])

    def rows():
        yield {"a": 2}
        raise RuntimeError("boom")

    import pytest
    with pytest.raises(RuntimeError):
        io.write_jsonl(path, rows())
    assert io.read_jsonl(path) == [{"a": 1}]
    assert not (tmp_path / "x.jsonl.tmp").exists()


def test_write_json_is_atomic(tmp_path):
    path = tmp_path / "x.json"
    io.write_json(path, {"a": 1})
    assert io.read_json(path) == {"a": 1}
    assert not (tmp_path / "x.json.tmp").exists()
