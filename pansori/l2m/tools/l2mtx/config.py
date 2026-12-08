"""config.yaml → 속성 접근 dict. 하이퍼파라미터는 전부 config를 거친다(CLAUDE.md 실험 규칙).

다른 config 파일은 `base: config.yaml`로 기본값을 물려받고 바꿀 키만 적는다. 기본값에 없는 키는 오타로 보고 막는다.
"""
from __future__ import annotations

import copy
import os

import yaml

from tools.pathvars import expand

DEFAULT = os.path.join(os.path.dirname(__file__), "config.yaml")
EXP_KEYS = {"tok", "subset", "lyrics", "frac", "syl_content"}


class Cfg(dict):
    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) and not isinstance(v, Cfg) else v


def _merge(base: dict, over: dict, path="") -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k not in base and path != "experiments":
            raise KeyError(f"모르는 config 키: {path + k}")
        if isinstance(v, dict) and isinstance(base.get(k), dict) and path != "experiments":
            out[k] = _merge(base[k], v, path + k + ".")
        else:
            out[k] = v
    return out


def _wrap(d):
    if isinstance(d, dict):
        return Cfg({k: _wrap(v) for k, v in d.items()})
    return d


def load(path: str | None = None) -> Cfg:
    path = path or DEFAULT
    with open(path, encoding="utf-8") as fp:
        doc = yaml.safe_load(fp) or {}
    base_name = doc.pop("base", None)
    if base_name:
        base = dict(load(os.path.join(os.path.dirname(path), base_name)))
        doc = _merge(base, doc)
    elif os.path.abspath(path) != os.path.abspath(DEFAULT):
        with open(DEFAULT, encoding="utf-8") as fp:
            doc = _merge(yaml.safe_load(fp), doc)
    for name, e in doc.get("experiments", {}).items():
        bad = set(e) - EXP_KEYS
        if bad:
            raise KeyError(f"experiments.{name}: 모르는 키 {sorted(bad)}")
        if e["tok"] not in ("v0", "v1") or e["subset"] not in ("all", "beat") or e["lyrics"] not in ("full", "masked"):
            raise ValueError(f"experiments.{name}: 값 오류 {e}")
        if e["tok"] == "v1" and e["subset"] != "beat":
            raise ValueError(f"experiments.{name}: v1은 subset beat만")
    cfg = _wrap(expand(doc))
    cfg["source_path"] = os.path.abspath(path)
    return cfg


def out(cfg, *parts) -> str:
    p = os.path.join(cfg.paths.out_dir, *parts)
    os.makedirs(os.path.dirname(p) if os.path.splitext(p)[1] else p, exist_ok=True)
    return p
