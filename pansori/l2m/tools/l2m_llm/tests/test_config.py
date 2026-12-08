import pytest
import yaml

from tools.l2m_llm import config as cfgmod


def write(tmp_path, **over):
    d = tmp_path / "bg"; d.mkdir(exist_ok=True)
    (d / "chunks.jsonl").write_text(""); (d / "tuples").mkdir(exist_ok=True)
    doc = {"paths": {"data_dir": str(d), "out_dir": str(tmp_path / "out"), "model_name": "Qwen/Qwen2.5-0.5B"}}
    doc.update(over)
    f = tmp_path / "config.yaml"; f.write_text(yaml.safe_dump(doc, allow_unicode=True), encoding="utf-8")
    return f


def test_defaults(tmp_path):
    cfg = cfgmod.load_config(write(tmp_path))
    assert cfg.format.add_ticks is True and "mode" in cfg.format.header_fields
    assert cfg.train.max_len == 2560 and cfg.train.learning_rate == pytest.approx(5e-5)
    assert cfg.decode.temperature == pytest.approx(1.0) and cfg.decode.max_tuples == 400
    assert cfg.eval.min_bars == 2 and cfg.eval.qc == "none"


def test_unknown_key_rejected(tmp_path):
    with pytest.raises(KeyError, match="bogus"):
        cfgmod.load_config(write(tmp_path, train={"bogus": 1}))


def test_missing_data_dir_rejected(tmp_path):
    f = write(tmp_path)
    doc = yaml.safe_load(f.read_text(encoding="utf-8")); doc["paths"]["data_dir"] = str(tmp_path / "nope")
    f.write_text(yaml.safe_dump(doc), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="data_dir"):
        cfgmod.load_config(f)
