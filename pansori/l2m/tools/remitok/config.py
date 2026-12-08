"""config.yaml → Config. 하이퍼파라미터는 전부 여기를 거친다(CLAUDE.md 실험 규칙)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields

import yaml

from tools.pathvars import expand

REQUIRED_PATHS = ("segments", "notes", "sofa_dir", "spk_map", "out_dir")
OPTIONAL_PATHS = ("labeler_config", "audio_dir", "jangdan_labels_dir", "corpus", "base_splits", "rosvot_midi_dir")


@dataclass
class Align:
    min_piece_s: float = 0.04
    borrow_max_s: float = 0.25
    squeeze_s: float = 0.05
    max_squeeze_run: int = 1
    max_no_note: int = 0
    drop_text_exact: list = field(default_factory=list)      # 음절을 이은 문자열이 이것과 같으면 발화를 버린다
    drop_text_contains: list = field(default_factory=list)   # 이것을 품으면 발화를 버린다(Whisper 환각)


@dataclass
class Boundary:
    max_gap_beats: float = 6.0
    phrase_rest_beats: float = 2.0
    phrase_ap_beats: float = 1.0
    max_phrase_bars: int = 4
    sample_max_bars: int = 8
    sample_min_syllables: int = 4
    drop_flagged: bool = False


@dataclass
class Config:
    paths: dict
    label_sources: list
    ticks_per_beat: int = 12
    dedup_s: float = 0.1
    extrapolate_beats: float = 1.0
    containment_tol_s: float = 0.05
    notes_fill_from_midi: bool = False
    align: Align = field(default_factory=Align)
    max_onset_shift_ticks: int = 2
    merge_rest_runs: bool = True       # 연속 쉼(AP·SP 섞임)을 하나로. AP가 하나라도 있으면 AP
    tempo_bin_bpm: float = 5.0
    akjo_names: dict = field(default_factory=dict)
    header_fields: list = field(default_factory=lambda: ["cycle", "akjo"])
    boundary: Boundary = field(default_factory=Boundary)
    split_fractions: dict = field(default_factory=lambda: {"train": 0.9, "val": 0.05, "test": 0.05})
    split_seed: int = 0
    source_path: str = ""

    @property
    def out_dir(self) -> str:
        return self.paths["out_dir"]


HEADER_FIELDS = ("cycle", "akjo", "jangdan", "tempo")


def _sub(cls, raw: dict | None):
    raw = dict(raw or {})
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise KeyError(f"{cls.__name__}: 모르는 키 {sorted(unknown)}")
    return cls(**raw)


def from_dict(doc: dict, check_paths: bool = True, source_path: str = "") -> Config:
    doc = dict(doc)
    paths = dict(doc.pop("paths", {}) or {})
    label_sources = paths.pop("label_sources", None) or []
    missing = [k for k in REQUIRED_PATHS if k not in paths]
    if missing:
        raise KeyError(f"paths에 빠진 키: {missing}")
    if not label_sources:
        raise KeyError("paths.label_sources가 비었습니다")
    cfg = Config(paths=paths, label_sources=label_sources, source_path=source_path)
    for key, val in doc.items():
        if key == "align":
            cfg.align = _sub(Align, val)
        elif key == "boundary":
            cfg.boundary = _sub(Boundary, val)
        elif hasattr(cfg, key):
            setattr(cfg, key, val)
        else:
            raise KeyError(f"모르는 config 키: {key}")
    bad = [h for h in cfg.header_fields if h not in HEADER_FIELDS]
    if bad:
        raise ValueError(f"header_fields는 {HEADER_FIELDS} 중에서: {bad}")
    if cfg.boundary.max_phrase_bars > cfg.boundary.sample_max_bars:
        raise ValueError("max_phrase_bars가 sample_max_bars보다 클 수 없습니다")
    if cfg.notes_fill_from_midi and not paths.get("rosvot_midi_dir"):
        raise KeyError("notes_fill_from_midi에는 paths.rosvot_midi_dir가 필요합니다")
    if check_paths:
        absent = [k for k in REQUIRED_PATHS if k != "out_dir" and not os.path.exists(paths[k])]
        absent += [s["dir"] for s in label_sources if not os.path.isdir(s["dir"])]
        if absent:
            raise FileNotFoundError(f"입력 경로가 없습니다: {absent}")
    return cfg


def load_config(path, check_paths: bool = True) -> Config:
    with open(path, "r", encoding="utf-8") as fp:
        doc = expand(yaml.safe_load(fp) or {})
    return from_dict(doc, check_paths=check_paths, source_path=str(path))
