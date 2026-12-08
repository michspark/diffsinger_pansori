"""청(tonic) 기준 음도. DiffSinger/pansori/melody/{tonic,tokens}.py의 규칙을 그대로 옮겨 적었다(대조: tokenizer.json)."""
from __future__ import annotations

import numpy as np

PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
REL_MIN, REL_MAX = -12, 24


def resolve_tonic_pc(table: dict, piece: str, mode: str) -> tuple[int, str]:
    """(청 pitch class, level). span(곡×조) → piece(곡 pooled) → corpus."""
    entry = table.get("pieces", {}).get(piece)
    if entry:
        span = entry.get("modes", {}).get(mode)
        if span:
            return int(span["tonic_pc"]), "span"
        pooled = entry.get("pooled")
        if pooled:
            return int(pooled["tonic_pc"]), "piece"
    return int(table["corpus"]["tonic_pc"]), "corpus"


def anchor_octave(tonic_pc: int, reference_midi: float) -> int:
    """곡의 음역에 가장 가까운 옥타브에 놓인 청 MIDI(tokens.py:anchor_octave)."""
    candidates = [tonic_pc + 12 * k for k in range(11)]
    return min(candidates, key=lambda c: abs(c - reference_midi))


def piece_register(rows) -> float:
    """곡의 길이 가중 중앙 음높이(tokens.py:piece_registers와 같은 계산)."""
    pairs = [(int(p), e - s) for row in rows for syl in row["syllables"] for p, s, e in syl["notes"]]
    if not pairs:
        raise ValueError("음표가 없습니다")
    pitches = np.array([p for p, _ in pairs])
    weights = np.array([w for _, w in pairs])
    order = np.argsort(pitches, kind="stable")
    pitches, weights = pitches[order], weights[order]
    half = int(np.searchsorted(np.cumsum(weights), weights.sum() / 2))
    return float(pitches[min(half, len(pitches) - 1)])


def rel_deg_oct(midi: int, tonic_midi: int) -> tuple[int, int, int]:
    rel = int(midi) - int(tonic_midi)
    return rel, rel % 12, rel // 12


def clamp_rel(rel: int) -> int:
    return max(REL_MIN, min(REL_MAX, rel))


def note_name(midi: int) -> str:
    return f"{PITCH_CLASSES[midi % 12]}{midi // 12 - 1}"
