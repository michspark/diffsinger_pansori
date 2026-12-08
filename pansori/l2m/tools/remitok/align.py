"""SOFA 음절 구간 + ROSVOT 음표 → 시간축 이벤트(초). 규칙:

1. SOFA words 층의 음절 구간 [s, e)을 음절의 시간으로 삼는다(음절 onset = SOFA 경계).
2. 그 구간과 겹치는 ROSVOT 음표를 구간 경계에서 잘라 조각으로 만든다. `min_piece_s`보다 짧은 조각은 버린다
   (음절에 하나뿐이면 가장 긴 것을 남긴다).
3. 조각이 음절 구간을 빈틈없이 덮도록 늘린다: 첫 조각은 s부터, 각 조각은 다음 조각 시작까지, 마지막은 e까지
   (자음·무성 구간·ROSVOT 빈틈을 음절 안으로 흡수). 같은 음높이가 이어지면 합친다.
4. 겹치는 음표가 없으면 `borrow_max_s` 안의 가장 가까운 음표 음높이를 빌린다. 그것도 없으면 no_note.
5. SP/AP 구간은 쉼 이벤트. 그 안의 ROSVOT 음표는 버린다(SOFA가 무음/숨이라고 본 곳).
6. QC: `squeeze_s`보다 짧은 음절이 `max_squeeze_run`보다 많이 연달아 나오거나, no_note가 `max_no_note`를 넘으면
   발화 전체를 버린다(가사–음성 불일치로 SOFA가 음절을 한 점에 몰아넣은 경우).
"""
from __future__ import annotations

from dataclasses import dataclass, field

REST_LABELS = {"SP", "AP", "", "sil", "pau"}


@dataclass
class Ev:
    kind: str                # "note" | "AP" | "SP"
    on: float
    off: float
    syl: str | None = None   # note이고 음절 첫 음일 때만
    pitch: int | None = None
    utt: str = ""
    si: int = -1             # 발화 안 음절 번호(note만)
    flags: list = field(default_factory=list)

    @property
    def first(self) -> bool:
        return self.kind == "note" and self.syl is not None


def bind_utterance(words, notes, acfg, offset: float = 0.0, utt: str = ""):
    """→ (events, qc dict). qc["ok"]가 False면 쓰지 않는다. 시각은 offset을 더한 곡 시각."""
    notes = sorted(([int(p), float(s), float(e)] for p, s, e in (notes or [])), key=lambda n: n[1])
    events: list[Ev] = []
    qc = {"n_syl": 0, "n_squeezed": 0, "max_squeeze_run": 0, "n_borrowed": 0, "n_no_note": 0,
          "n_pieces_dropped": 0, "voiced_in_rest_s": 0.0}
    run = 0
    si = 0
    for s, e, lab in words:
        if lab in REST_LABELS:
            kind = "AP" if lab == "AP" else "SP"
            qc["voiced_in_rest_s"] += sum(max(0.0, min(e, ne) - max(s, ns)) for _, ns, ne in notes)
            if events and events[-1].kind == kind:
                events[-1].off = e + offset
            else:
                events.append(Ev(kind, s + offset, e + offset, utt=utt))
            continue
        qc["n_syl"] += 1
        if e - s < acfg.squeeze_s:
            qc["n_squeezed"] += 1
            run += 1
            qc["max_squeeze_run"] = max(qc["max_squeeze_run"], run)
        else:
            run = 0
        pieces = [[p, max(s, ns), min(e, ne)] for p, ns, ne in notes if ns < e and ne > s]
        keep = [x for x in pieces if x[2] - x[1] >= acfg.min_piece_s]
        qc["n_pieces_dropped"] += len(pieces) - len(keep)
        if not keep and pieces:
            keep = [max(pieces, key=lambda x: x[2] - x[1])]
        flags = []
        if not keep:
            near = _nearest(notes, s, e, acfg.borrow_max_s)
            if near is None:
                qc["n_no_note"] += 1
                keep = [[None, s, e]]
                flags.append("no_note")
            else:
                qc["n_borrowed"] += 1
                keep = [[near, s, e]]
                flags.append("borrowed")
        # 덮기 + 같은 음 합치기
        merged: list[list] = []
        for p, a, b in keep:
            if merged and merged[-1][0] == p:
                continue
            merged.append([p, a, b])
        for j, piece in enumerate(merged):
            piece[1] = s if j == 0 else piece[1]
            piece[2] = merged[j + 1][1] if j + 1 < len(merged) else e
        for j, (p, a, b) in enumerate(merged):
            events.append(Ev("note", a + offset, b + offset, syl=lab if j == 0 else None, pitch=p,
                             utt=utt, si=si, flags=list(flags)))
        si += 1
    qc["voiced_in_rest_s"] = round(qc["voiced_in_rest_s"], 4)
    reasons = []
    text = "".join(lab for _, _, lab in words if lab not in REST_LABELS)
    if text in set(acfg.drop_text_exact) or any(p in text for p in acfg.drop_text_contains):
        reasons.append("hallucinated_text")
    if qc["n_syl"] == 0:
        reasons.append("no_syllable")
    if qc["max_squeeze_run"] > acfg.max_squeeze_run:
        reasons.append("squeeze_run")
    if qc["n_no_note"] > acfg.max_no_note:
        reasons.append("no_note")
    qc["ok"] = not reasons
    qc["reasons"] = reasons
    return events, qc


def _nearest(notes, s, e, max_d):
    best, best_d = None, None
    for p, ns, ne in notes:
        d = max(ns - e, s - ne, 0.0)
        if d <= max_d and (best_d is None or d < best_d):
            best, best_d = p, d
    return best
