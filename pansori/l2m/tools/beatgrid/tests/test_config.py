import pytest
import yaml

from tools.beatgrid import config as cfgmod


def write_cfg(tmp_path, **overrides):
    d = tmp_path / "data"
    d.mkdir(exist_ok=True)
    paths = {}
    for key in cfgmod.INPUT_PATH_KEYS:
        p = d / key
        if key.endswith("_dir"):
            p.mkdir(exist_ok=True)
        else:
            p.write_text("")
        paths[key] = str(p)
    paths["out_dir"] = str(tmp_path / "out")
    paths.update(overrides)
    doc = {"paths": paths, "ticks_per_beat": 12}
    f = tmp_path / "config.yaml"
    f.write_text(yaml.safe_dump(doc, allow_unicode=True), encoding="utf-8")
    return f


def test_load_config_defaults_and_paths(tmp_path):
    cfg = cfgmod.load_config(write_cfg(tmp_path))
    assert cfg.ticks_per_beat == 12
    assert cfg.max_bars == 4 and cfg.min_bars == 2
    assert cfg.containment_tol_s == pytest.approx(0.05)
    assert cfg.qc_mode == "strict"
    assert cfg.paths.out_dir.endswith("out")


def test_load_config_reports_missing_input_path(tmp_path):
    f = write_cfg(tmp_path, melody_data=str(tmp_path / "nope.jsonl"))
    with pytest.raises(FileNotFoundError, match="melody_data"):
        cfgmod.load_config(f)


def test_optional_jangdan_labels_dir_may_be_missing(tmp_path):
    f = write_cfg(tmp_path, jangdan_labels_dir=str(tmp_path / "absent"))
    cfg = cfgmod.load_config(f)  # optional: warning-level, not an error
    assert cfg.paths.jangdan_labels_dir.endswith("absent")
