"""config.yaml → Config. beatgrid와 같은 관례: 모르는 키는 오류, 입력 경로는 존재해야 함."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields

import yaml

from tools.pathvars import expand

HEADER_FIELDS = ["mode", "mode2", "tonic", "tempo", "jangdan", "tpb"]


@dataclass
class Paths:
    data_dir: str                 # beatgrid 출력(chunks.jsonl, tuples/, report/)
    out_dir: str                  # 이 패키지 출력(runs/, gen/, results/)
    model_name: str = "Qwen/Qwen2.5-0.5B"


@dataclass
class FormatCfg:
    header_fields: list = field(default_factory=lambda: list(HEADER_FIELDS))
    add_ticks: bool = True        # 프롬프트 헤더 끝에 <ticks=N>
    lead_space: bool = True       # completion 첫 튜플 앞 공백
    rem_field: bool = False       # 튜플에 남은 tick(T − 누적) 필드를 pos와 dur 사이에 넣는다: (syl,deg,oct,pos,rem,dur). 생성 때 강제


@dataclass
class TrainCfg:
    max_len: int = 2560
    per_device_batch: int = 2
    grad_accum: int = 8
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    epochs: float = 12
    eval_steps: int = 41
    early_stopping_patience: int = 4
    gradient_checkpointing: bool = True
    seed: int = 0
    min_bars: int = 2
    qc: str = "none"
    val_min_bars: int | None = None   # None이면 min_bars. train만 늘리고 val(조기 종료 기준)을 고정할 때 쓴다
    report_to: list = field(default_factory=list)   # transformers report_to, 예: [wandb]. smoke는 항상 끔
    wandb_project: str = "l2m_llm"
    dur_loss_weight: float = 1.0  # dur 조각 토큰의 학습 손실 배수(다른 토큰 기울기는 그대로). eval loss는 가중하지 않는다
    wandb_python: str = ""        # wandb_tail.py를 돌릴 파이썬(현재 서버와 맞는 wandb가 있는). 비우면 학습과 같은 파이썬


@dataclass
class DecodeCfg:
    temperature: float = 1.0
    top_p: float = 0.95
    max_tuples: int = 400
    max_dur: int = 143
    seed: int = 0


@dataclass
class EvalCfg:
    min_bars: int = 2
    qc: str = "none"
    bootstrap: int = 1000
    seed: int = 0


@dataclass
class Config:
    paths: Paths
    format: FormatCfg = field(default_factory=FormatCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    decode: DecodeCfg = field(default_factory=DecodeCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    source_path: str = ""


def _fill(cls, doc: dict, name: str):
    known = {f.name for f in fields(cls)}
    bad = [k for k in doc if k not in known]
    if bad:
        raise KeyError(f"config.{name}에 모르는 키: {bad}")
    return cls(**doc)


def load_config(path, check_paths: bool = True) -> Config:
    with open(path, "r", encoding="utf-8") as fp:
        doc = expand(yaml.safe_load(fp) or {})
    known = {"paths", "format", "train", "decode", "eval"}
    bad = [k for k in doc if k not in known]
    if bad:
        raise KeyError(f"config에 모르는 키: {bad}")
    paths = _fill(Paths, dict(doc.get("paths") or {}), "paths")
    cfg = Config(paths=paths, format=_fill(FormatCfg, dict(doc.get("format") or {}), "format"),
                 train=_fill(TrainCfg, dict(doc.get("train") or {}), "train"),
                 decode=_fill(DecodeCfg, dict(doc.get("decode") or {}), "decode"),
                 eval=_fill(EvalCfg, dict(doc.get("eval") or {}), "eval"), source_path=str(path))
    if check_paths:
        if not os.path.isdir(paths.data_dir):
            raise FileNotFoundError(f"data_dir가 없습니다: {paths.data_dir}")
        for sub in ("chunks.jsonl", "tuples"):
            if not os.path.exists(os.path.join(paths.data_dir, sub)):
                raise FileNotFoundError(f"data_dir에 {sub}가 없습니다: {paths.data_dir}")
    return cfg
