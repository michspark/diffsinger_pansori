"""규칙 기반 경계. 세 층:

1. 대목(passage): 박 세그먼트 안에서 연속으로 쓸 수 있는 발화들. 다음에서 끊는다 — 발화를 버렸을 때(정렬 실패·
   SOFA 없음), 발화 번호가 연속이 아닐 때, 발화 사이 틈이 `max_gap_beats`보다 길 때, 악조가 바뀔 때, 박 시계 밖.
   대목마다 머리 [Cycle][Akjo]가 붙는다.
2. 프레이즈: 쉼 블록(연속 AP/SP)의 길이가 `phrase_rest_beats` 이상이거나, AP를 품고 `phrase_ap_beats` 이상이면
   그 쉼 뒤 첫 음절에서 새 프레이즈. 쉼은 앞 프레이즈 끝에 붙는다(숨 = 프레이즈의 끝).
   `max_phrase_bars`보다 길면 가장 긴 내부 쉼에서, 쉼이 없으면 마디선에 가장 가까운 음절 onset에서 재귀적으로 자른다.
3. 샘플: 같은 대목의 프레이즈를 순서대로 이어 `sample_max_bars`(첫 onset 마디 ~ 끝 마디)까지 담는다. 샘플은
   항상 음절 onset에서 시작하고 쉼에서 끝나므로 음표·음절이 잘리지 않는다.
"""
from __future__ import annotations

from .grid import Grid


def rest_blocks(evs):
    """[(i, j, ticks, has_ap)] — evs[i:j]가 연속 쉼."""
    out, i = [], 0
    while i < len(evs):
        if evs[i].kind != "note":
            j = i
            while j < len(evs) and evs[j].kind != "note":
                j += 1
            out.append((i, j, sum(e.dur for e in evs[i:j]), any(e.kind == "AP" for e in evs[i:j])))
            i = j
        else:
            i += 1
    return out


def split_phrases(evs, grid: Grid, bcfg) -> list[list]:
    """evs: 대목의 QEv(첫 이벤트는 음절 첫 음). → 프레이즈별 QEv 목록."""
    tpb = grid.tpb
    starts = [0]
    for i, j, ticks, ap in rest_blocks(evs):
        if j >= len(evs):
            continue
        if ticks >= bcfg.phrase_rest_beats * tpb or (ap and ticks >= bcfg.phrase_ap_beats * tpb):
            starts.append(j)
    phrases = [evs[a:b] for a, b in zip(starts, starts[1:] + [len(evs)])]
    out = []
    for ph in phrases:
        out.extend(_cap(ph, grid, bcfg.max_phrase_bars))
    return out


def span_bars(evs, grid: Grid) -> int:
    end = evs[-1].tick + evs[-1].dur - 1
    return grid.bar_of_tick(end) - grid.bar_of_tick(evs[0].tick) + 1


def _cap(ph, grid: Grid, max_bars: int) -> list[list]:
    if span_bars(ph, grid) <= max_bars:
        return [ph]
    cands = []
    for i, j, ticks, _ in rest_blocks(ph):
        if j < len(ph) and ph[j].first:
            cands.append((ticks, 0, j))
    if not cands:
        bar_ticks = {grid.bar_start_tick(k) for k in range(len(grid.bar_starts))}
        for j in range(1, len(ph)):
            if ph[j].first:
                d = min(abs(ph[j].tick - b) for b in bar_ticks)
                mid = abs(j - len(ph) / 2)
                cands.append((-d, -mid, j))
    if not cands:
        return [ph]
    j = max(cands)[2]
    return _cap(ph[:j], grid, max_bars) + _cap(ph[j:], grid, max_bars)


def pack_samples(phrases, grid: Grid, bcfg) -> list[list[list]]:
    """프레이즈 → 샘플(프레이즈 목록) 탐욕 포장."""
    out, cur = [], []
    for ph in phrases:
        if cur and span_bars([cur[0][0], ph[-1]], grid) > bcfg.sample_max_bars:
            out.append(cur)
            cur = []
        cur.append(ph)
    if cur:
        out.append(cur)
    return out
