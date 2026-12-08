"""곡(uuid) 단위 train/val/test 분할. 옵션으로 창자 단위. 가중치 = min_bars 이상 청크의 초."""
from __future__ import annotations

import collections
import random


def assign_splits(rows: list[dict], fractions: dict, seed: int = 0, singer_disjoint: bool = False,
                  min_bars: int = 1) -> dict[str, str]:
    weight: dict[str, float] = collections.defaultdict(float)
    speaker_of: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in rows:
        if r["n_bars"] >= min_bars:
            weight[r["uuid"]] += r["song_end"] - r["song_start"]
        speaker_of[r["uuid"]][r.get("speaker") or "unknown"] += 1
    uuids = sorted(speaker_of)
    # 단위: uuid 또는 (다수 창자) 그룹. unknown은 각자 그룹.
    groups: dict[str, list[str]] = collections.defaultdict(list)
    for u in uuids:
        spk = speaker_of[u].most_common(1)[0][0]
        gid = spk if (singer_disjoint and spk != "unknown") else f"uuid:{u}"
        groups[gid].append(u)
    units = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(units)
    total = sum(weight[u] for u in uuids) or float(len(uuids))
    names = list(fractions)
    target = {s: fractions[s] * total for s in names}
    filled = {s: 0.0 for s in names}
    out: dict[str, str] = {}
    for gid in units:
        w = sum(weight[u] for u in groups[gid]) or (1.0 if total == len(uuids) else 0.0)
        # 목표 대비 가장 덜 찬 split에 넣는다(초 단위 비율 균형)
        s = max(names, key=lambda n: (target[n] - filled[n]) / max(target[n], 1e-9))
        filled[s] += w
        for u in groups[gid]:
            out[u] = s
    return out


def apply(rows: list[dict], mapping: dict[str, str]) -> None:
    for r in rows:
        r["split"] = mapping[r["uuid"]]


def summary(rows: list[dict], min_bars: int = 1) -> dict:
    hours = collections.defaultdict(float)
    n = collections.Counter()
    pieces = collections.defaultdict(set)
    for r in rows:
        if r["n_bars"] < min_bars:
            continue
        hours[r["split"]] += r["song_end"] - r["song_start"]
        n[r["split"]] += 1
        pieces[r["split"]].add(r["uuid"])
    return {s: {"chunks": n[s], "hours": round(hours[s] / 3600, 3), "pieces": len(pieces[s])} for s in sorted(n)}
