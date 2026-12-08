"""프롬프트/완성 문자열(계획 §3)과 생성 텍스트 파싱.

prompt     = 헤더(선택한 필드만, 끝에 <ticks=N>) + "\\n" + 가사 + "\\n"
completion = " " + 튜플 열            (EOS는 토크나이저가 붙인다)
"""
from __future__ import annotations

import re

from tools.beatgrid.serialize_tuples import parse_tuples, tuples_to_events

from .config import FormatCfg

FIELD_RE = re.compile(r"<([a-z0-9]+)=([^>]*)>")
REM_TUPLE_RE = re.compile(r"\(([^,()]*),([^,()]*),([^,()]*),(\d+),(\d+),(\d+)\)")   # (syl,deg,oct,pos,rem,dur)


def header_fields(header: str) -> dict:
    return {k: v for k, v in FIELD_RE.findall(header)}


def render_header(fields: dict, order) -> str:
    return " ".join(f"<{k}={fields[k]}>" for k in order if k in fields)


def build_prompt(row: dict, meta: dict, fmt: FormatCfg, header: str | None = None) -> str:
    f = header_fields(header if header is not None else row["header"])
    head = render_header(f, fmt.header_fields)
    if fmt.add_ticks:
        head += f" <ticks={int(meta['n_ticks'])}>"
    return head + "\n" + row["lyrics"] + "\n"


def add_rem(target: str, total_ticks: int) -> str:
    """5필드 튜플 열 → 남은 tick 필드를 넣은 6필드 열. rem = total − (이 튜플 앞까지의 길이 합)."""
    out, cum = [], 0
    for p in parse_tuples(target):
        if p["pos"] is None:
            raise ValueError("rem_field는 pos 필드가 있어야 합니다")
        deg, octv = ("R", "R") if p["k"] == "r" else (p["deg"], p["oct"])
        out.append(f"({p['syl']},{deg},{octv},{p['pos']},{int(total_ticks) - cum},{p['dur']})")
        cum += p["dur"]
    return " ".join(out)


def strip_rem(text: str) -> str:
    """6필드 튜플의 rem을 빼서 평가·악보용 5필드로. 5필드 텍스트는 그대로."""
    return REM_TUPLE_RE.sub(r"(\1,\2,\3,\4,\6)", text)


def build_completion(target: str, lead_space: bool = True, rem_ticks: int | None = None) -> str:
    body = target.strip() if rem_ticks is None else add_rem(target, rem_ticks)
    return (" " if lead_space else "") + body


def completion_for(row: dict, fmt: FormatCfg) -> str:
    return build_completion(row["target"], fmt.lead_space, int(row["meta"]["n_ticks"]) if fmt.rem_field else None)


def strip_header_fields(header: str, drop) -> str:
    f = header_fields(header)
    return render_header({k: v for k, v in f.items() if k not in set(drop)}, list(f))


def swap_mode_header(header: str, new_binary_mode: str) -> str:
    """mode·mode2를 주어진 이진 조로 바꾼다(평조·설렁제 등은 그 이진 조로 덮어쓴다)."""
    f = header_fields(header)
    f["mode"] = new_binary_mode
    f["mode2"] = new_binary_mode
    return render_header(f, list(f))


def parse_generation(text: str, lyrics: list[str], target_ticks: int | None = None) -> dict:
    parsed = parse_tuples(strip_rem(text))
    events = tuples_to_events(parsed)
    heads = [e["syl"] for e in events if e["k"] == "n" and not e["cont"]]
    n_ticks = sum(e["dur"] for e in events)
    parse_ok = len(events) > 0
    align_ok = parse_ok and heads == list(lyrics)
    len_ok = parse_ok and (target_ticks is None or n_ticks == target_ticks)
    return {"events": events, "n_tuples": len(events), "n_ticks": n_ticks, "parse_ok": parse_ok,
            "align_ok": align_ok, "len_ok": len_ok, "ok": bool(parse_ok and align_ok and len_ok)}
