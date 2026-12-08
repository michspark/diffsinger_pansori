"""chunks.jsonl 행의 불변식(계획 §3)."""
from __future__ import annotations

REQUIRED = ("chunk_id", "uuid", "mode", "mode_binary", "ticks_per_beat", "bar_start", "bar_end", "n_bars",
            "tick0_abs", "n_ticks", "bar_tick0_abs", "downbeat_ticks_abs", "beat_times", "song_start", "song_end",
            "tempo_bpm", "tonic", "jangdan", "utterances", "lyrics", "events", "n_notes", "n_syllables", "n_rests", "qc")


def validate_chunk(row: dict) -> None:
    missing = [k for k in REQUIRED if k not in row]
    if missing:
        raise ValueError(f"{row.get('chunk_id')}: 빠진 필드 {missing}")
    cid = row["chunk_id"]
    tpb = row["ticks_per_beat"]
    ev = row["events"]
    if not ev:
        raise ValueError(f"{cid}: 이벤트가 없습니다")
    cur = 0
    for i, e in enumerate(ev):
        if e["dur"] < 1:
            raise ValueError(f"{cid}: 이벤트 {i} 길이 {e['dur']} < 1")
        if e["on"] != cur:
            raise ValueError(f"{cid}: tiling 깨짐 — 이벤트 {i} on {e['on']} ≠ {cur}")
        cur = e["on"] + e["dur"]
    if cur != row["n_ticks"]:
        raise ValueError(f"{cid}: 이벤트 끝 {cur} ≠ n_ticks {row['n_ticks']}")
    notes = [e for e in ev if e["k"] == "n"]
    if not notes:
        raise ValueError(f"{cid}: 음표가 없습니다")
    if notes[0]["cont"]:
        raise ValueError(f"{cid}: 첫 음표가 cont 입니다")
    for i, e in enumerate(ev):
        if e["pos"] != (row["tick0_abs"] + e["on"]) % tpb:
            raise ValueError(f"{cid}: 이벤트 {i} pos {e['pos']} ≠ {(row['tick0_abs'] + e['on']) % tpb}")
    heads = [e for e in notes if not e["cont"]]
    if not (len(heads) == row["n_syllables"] == len(row["lyrics"])):
        raise ValueError(f"{cid}: syllable 수 불일치 heads {len(heads)} n_syllables {row['n_syllables']} lyrics {len(row['lyrics'])}")
    if [e["syl"] for e in heads] != row["lyrics"]:
        raise ValueError(f"{cid}: lyrics가 음절 머리 순서와 다릅니다")
    if row["n_notes"] != len(notes) or row["n_rests"] != len(ev) - len(notes):
        raise ValueError(f"{cid}: n_notes/n_rests 불일치")
    if row["n_bars"] != row["bar_end"] - row["bar_start"] or len(row["downbeat_ticks_abs"]) != row["n_bars"] + 1:
        raise ValueError(f"{cid}: 마디 수 불일치")
    if row["song_end"] <= row["song_start"]:
        raise ValueError(f"{cid}: song_end ≤ song_start")
