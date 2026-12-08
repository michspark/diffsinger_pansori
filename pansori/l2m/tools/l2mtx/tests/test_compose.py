"""compose 입구(가사 → 접두)와 config 경로 변수 풀기. GPU·외부 파일 불필요."""
import os
import tarfile

import pytest

from tools import pathvars
from tools.l2mtx import bundle
from tools.l2mtx import config as C
from tools.l2mtx import tokens as T
from tools.l2mtx.compose import prefix, syllables
from tools.l2mtx.train import exp_cfg, music_start

cfg = C.load()
V = T.Vocab(cfg.tokens)


def test_syllables_keep_only_hangul():
    assert syllables("춘향이가, 그네를 (뛰는디) abc 春") == list("춘향이가그네를뛰는디")
    assert syllables("ㅎㅎ !!") == []


def test_prefix_v0_and_v1():
    syls = list("사랑가")
    toks, sidx = prefix(syls, exp_cfg(cfg, "E1"), V, 2, 70)
    assert toks == ["BOS", "LYR", "LYR", "LYR", "SEP"] and sidx == [-1, 0, 1, 2, -1]
    assert music_start(toks + ["EOS"]) == len(toks)
    toks, sidx = prefix(syls, exp_cfg(cfg, "E4"), V, 3, 60)
    assert toks[-3:] == ["SEP", "DIV3", "T12"] and len(sidx) == len(toks)
    assert music_start(toks + ["EOS"]) == len(toks)


def test_pathvars_env_wins_and_unknown_fails(monkeypatch):
    monkeypatch.setenv("PANSORI_DATA", "/data/p")
    monkeypatch.delenv("L2M_DATA", raising=False)
    v = pathvars.defaults()
    assert v["L2M_DATA"] == "/data/p/l2m"
    assert pathvars.expand({"a": ["${L2M_DATA}/x", 3], "b": "~/y"}, v) == {"a": ["/data/p/l2m/x", 3],
                                                                          "b": os.path.expanduser("~/y")}
    with pytest.raises(KeyError):
        pathvars.expand_str("${NOPE}/x", v)


def test_no_absolute_home_paths_in_configs():
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for d in os.listdir(here):
        for f in os.listdir(os.path.join(here, d)) if os.path.isdir(os.path.join(here, d)) else []:
            if f.startswith("config") and f.endswith(".yaml"):
                assert "/home/" not in open(os.path.join(here, d, f), encoding="utf-8").read(), f"{d}/{f}"


def test_unbundle_rejects_escaping_paths(tmp_path):
    bad = tmp_path / "bad.tar"
    src = tmp_path / "x.txt"
    src.write_text("x")
    with tarfile.open(bad, "w") as tf:
        tf.add(src, arcname="diffsinger/../../evil.txt")
    c = C.Cfg({**cfg, "paths": C.Cfg({**dict(cfg.paths), "diffsinger_repo": str(tmp_path / "ds"),
                                      "out_dir": str(tmp_path / "out")})})
    with pytest.raises(ValueError):
        bundle.unbundle(c, str(bad))
    assert not (tmp_path.parent / "evil.txt").exists()
