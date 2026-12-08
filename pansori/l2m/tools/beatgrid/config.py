"""config.yaml → Config. 입력 경로가 없으면 바로 실패한다(출력 폴더와 jangdan_labels_dir는 예외)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import yaml

from tools.pathvars import expand

# 반드시 존재해야 하는 입력
INPUT_PATH_KEYS = (
    "melody_data", "segments", "lyrics_snapped", "spk_map", "tonic", "corpus",
    "beat_labels_dir", "audio_dir", "labeler_config",
)
# 없어도 되는 입력(경고만)
OPTIONAL_PATH_KEYS = ("jangdan_labels_dir", "tokenizer")

MODES_KEPT = ("계면조", "우조", "평조", "설렁제", "경드름")
MODE_BINARY = {"계면조": "계면조", "우조": "우조", "평조": "우조", "설렁제": "우조", "경드름": "우조"}


@dataclass
class Paths:
    melody_data: str
    segments: str
    lyrics_snapped: str
    spk_map: str
    tonic: str
    corpus: str
    beat_labels_dir: str
    audio_dir: str
    labeler_config: str
    out_dir: str
    jangdan_labels_dir: str | None = None
    tokenizer: str | None = None


@dataclass
class Config:
    paths: Paths
    ticks_per_beat: int = 12
    containment_tol_s: float = 0.05
    dedup_s: float = 0.1
    extrapolate_beats: float = 1.0
    max_onset_shift_ticks: int = 2
    min_rest_ticks: int = 1
    max_gap_beats: float = 4.0
    max_bars: int = 4
    min_bars: int = 2
    window_stride: int = 0             # 0: 균등 분할만(v1). k>0: 분할 청크마다 k마디씩 민 같은 길이의 겹치는 창을 aug 청크로 추가(train 전용)
    qc_mode: str = "strict"            # strict | relaxed | none (빌드에서 usable 판정 기준)
    modes_kept: tuple = MODES_KEPT
    mode_binary: dict = field(default_factory=lambda: dict(MODE_BINARY))
    split_fractions: dict = field(default_factory=lambda: {"train": 0.9, "val": 0.05, "test": 0.05})
    split_seed: int = 0
    singer_disjoint: bool = False
    source_path: str = ""
    missing_optional: list = field(default_factory=list)


def load_config(path, check_paths: bool = True) -> Config:
    with open(path, "r", encoding="utf-8") as fp:
        doc = expand(yaml.safe_load(fp) or {})
    raw_paths = dict(doc.get("paths") or {})
    missing = [k for k in INPUT_PATH_KEYS if k not in raw_paths]
    if missing:
        raise KeyError(f"config paths에 빠진 키: {missing}")
    if "out_dir" not in raw_paths:
        raise KeyError("config paths에 out_dir가 없습니다")
    paths = Paths(**{k: raw_paths.get(k) for k in Paths.__dataclass_fields__})
    cfg = Config(paths=paths, source_path=str(path))
    for key, val in doc.items():
        if key == "paths":
            continue
        if not hasattr(cfg, key):
            raise KeyError(f"모르는 config 키: {key}")
        setattr(cfg, key, tuple(val) if key == "modes_kept" else val)
    if cfg.qc_mode not in ("strict", "relaxed", "none"):
        raise ValueError(f"qc_mode는 strict|relaxed|none: {cfg.qc_mode}")
    if check_paths:
        absent = [k for k in INPUT_PATH_KEYS if not os.path.exists(getattr(paths, k))]
        if absent:
            raise FileNotFoundError("입력 경로가 없습니다: " + ", ".join(f"{k}={getattr(paths, k)}" for k in absent))
        cfg.missing_optional = [k for k in OPTIONAL_PATH_KEYS
                                if getattr(paths, k) and not os.path.exists(getattr(paths, k))]
    return cfg
