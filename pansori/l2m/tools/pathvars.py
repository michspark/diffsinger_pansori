"""config 경로 안의 ${변수}와 ~ 를 푼다. 같은 config가 어느 컴퓨터·어느 위치(독립 L2M 레포, 또는
DiffSinger/pansori/l2m 안)에서도 돌게 하려는 것.

변수 (환경변수로 주면 그 값이 이긴다):
    L2M_ROOT         이 L2M 코드의 루트(tools/의 부모). 항상 자동.
    DIFFSINGER_ROOT  DiffSinger 레포. 이 코드가 DiffSinger 안에 있으면 그 레포, 아니면 ~/Desktop/DiffSinger
    PANSORI_DATA     레포 밖 원자료(Audio, beat_pred, rosvot_midi, …). 기본 ~/Desktop/Pansori_Data
    L2M_DATA         L2M 산출물(beatgrid_v1, l2mtx_v1, …). 기본 ${PANSORI_DATA}/l2m
    L2M_PYTHON       DiffSinger 추론을 돌릴 파이썬. 기본 지금 파이썬(sys.executable)
    WANDB_PYTHON     l2m_llm의 wandb 곁 프로세스용 파이썬. 기본 ~/miniconda3/bin/python (없으면 지금 파이썬)
    BEAT_LABELER     PansoriBeatLabeler 레포(손 박 라벨). 기본 ~/Desktop/PansoriBeatLabeler
"""
from __future__ import annotations

import os
import re
import sys

L2M_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_VAR = re.compile(r"\$\{([A-Z0-9_]+)\}")


def _is_diffsinger(d: str) -> bool:
    return os.path.isfile(os.path.join(d, "pansori", "make_ds.py")) and os.path.isfile(os.path.join(d, "scripts", "infer.py"))


def _find_diffsinger() -> str:
    d = L2M_ROOT
    while True:
        if _is_diffsinger(d):
            return d
        up = os.path.dirname(d)
        if up == d:
            return os.path.expanduser("~/Desktop/DiffSinger")
        d = up


def _wandb_python() -> str:
    p = os.path.expanduser("~/miniconda3/bin/python")
    return p if os.path.exists(p) else sys.executable


def defaults() -> dict:
    v = {"L2M_ROOT": L2M_ROOT}
    v["DIFFSINGER_ROOT"] = os.environ.get("DIFFSINGER_ROOT") or _find_diffsinger()
    v["PANSORI_DATA"] = os.environ.get("PANSORI_DATA") or os.path.expanduser("~/Desktop/Pansori_Data")
    v["L2M_DATA"] = os.environ.get("L2M_DATA") or os.path.join(v["PANSORI_DATA"], "l2m")
    v["L2M_PYTHON"] = os.environ.get("L2M_PYTHON") or sys.executable
    v["WANDB_PYTHON"] = os.environ.get("WANDB_PYTHON") or _wandb_python()
    v["BEAT_LABELER"] = os.environ.get("BEAT_LABELER") or os.path.expanduser("~/Desktop/PansoriBeatLabeler")
    return v


def expand_str(s: str, var: dict | None = None) -> str:
    var = var or defaults()

    def sub(m):
        k = m.group(1)
        if k not in var:
            raise KeyError(f"config 경로에 모르는 변수 ${{{k}}} (쓸 수 있는 것: {sorted(var)})")
        return var[k]

    s = _VAR.sub(sub, s)
    return os.path.expanduser(s) if s.startswith("~") else s


def expand(obj, var: dict | None = None):
    """yaml에서 읽은 dict/list 안의 문자열을 모두 푼다. 문자열이 아닌 값은 그대로."""
    var = var or defaults()
    if isinstance(obj, str):
        return expand_str(obj, var)
    if isinstance(obj, dict):
        return {k: expand(v, var) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand(v, var) for v in obj]
    return obj
