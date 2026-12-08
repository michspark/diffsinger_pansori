"""chunks.jsonl + build_report.json → report/report.{json,md} + 그림(계획 §6)."""
from __future__ import annotations

import collections
import os

import numpy as np

from . import io, pitch
from .serialize_tuples import select_rows

QC_MODES = ("strict", "relaxed", "none")


def _hours(rows) -> float:
    return round(sum(r["song_end"] - r["song_start"] for r in rows) / 3600, 3)


def _pct(vals, q):
    return float(np.percentile(vals, q)) if len(vals) else None


def compute(rows: list[dict], build_report: dict | None, max_bars: int = 4) -> dict:
    rep: dict = {"n_chunks": len(rows), "funnel": (build_report or {}).get("funnel", {}),
                 "counters": (build_report or {}).get("counters", {}), "qc_mode_build": (build_report or {}).get("qc_mode")}
    rep["yield"] = {str(mb): {qc: {"chunks": len(sel), "hours": _hours(sel)}
                              for qc in QC_MODES for sel in [list(select_rows(rows, mb, qc))]}
                    for mb in range(1, max_bars + 1)}

    def group_hours(key):
        out = collections.defaultdict(list)
        for r in rows:
            out[str(key(r))].append(r)
        return {k: {"chunks": len(v), "hours": _hours(v)} for k, v in sorted(out.items(), key=lambda kv: -len(kv[1]))}

    rep["by_mode"] = group_hours(lambda r: r["mode"])
    rep["by_mode_binary"] = group_hours(lambda r: r["mode_binary"])
    rep["by_split"] = group_hours(lambda r: r["split"])
    rep["by_beat_source"] = group_hours(lambda r: r["beat_source"])
    rep["by_n_bars"] = group_hours(lambda r: r["n_bars"])
    rep["jangdan"] = {"by_source": {k: v["chunks"] for k, v in group_hours(lambda r: r["jangdan"]["source"]).items()},
                      "by_name": group_hours(lambda r: r["jangdan"]["name"]),
                      "mean_confidence": round(float(np.mean([r["jangdan"]["confidence"] for r in rows
                                                              if r["jangdan"]["confidence"] is not None])), 3)
                      if any(r["jangdan"]["confidence"] is not None for r in rows) else None}
    rep["tonic_levels"] = dict(collections.Counter(r["tonic"]["level"] for r in rows))
    rep["irregular_bar_chunks"] = sum(1 for r in rows if r["irregular_bars"])

    notes = [e for r in rows for e in r["events"] if e["k"] == "n"]
    heads = [e for e in notes if not e["cont"]]
    syl_notes = collections.Counter((r["chunk_id"], e["utt"], e["si"]) for r in rows for e in r["events"] if e["k"] == "n")
    n_rest_ticks = sum(e["dur"] for r in rows for e in r["events"] if e["k"] == "r")
    n_ticks = sum(r["n_ticks"] for r in rows)
    rep["melisma"] = {"notes": len(notes), "syllables": len(heads),
                      "notes_per_syllable": round(len(notes) / max(len(heads), 1), 3),
                      "syllables_with_melisma_frac": round(sum(1 for v in syl_notes.values() if v > 1) / max(len(syl_notes), 1), 4),
                      "rest_tick_frac": round(n_rest_ticks / max(n_ticks, 1), 4)}
    ev_len = [len(r["events"]) for r in rows]
    secs = [r["song_end"] - r["song_start"] for r in rows]
    rep["length"] = {"events_median": _pct(ev_len, 50), "events_p95": _pct(ev_len, 95), "events_max": max(ev_len) if ev_len else None,
                     "seconds_median": _pct(secs, 50), "seconds_p95": _pct(secs, 95), "seconds_max": max(secs) if secs else None,
                     "utterances_per_chunk_median": _pct([len(r["utterances"]) for r in rows], 50)}
    durs = np.array([e["dur"] for e in notes]) if notes else np.zeros(0)
    rep["duration_ticks"] = {"median": _pct(durs, 50), "p95": _pct(durs, 95), "max": int(durs.max()) if len(durs) else None,
                             "frac_ge_48": round(float((durs >= 48).mean()), 4) if len(durs) else None}
    q = [r["qc"] for r in rows]
    n_in = sum(x["n_notes_in"] for x in q) or 1
    rep["rounding"] = {"mean_ms_median": _pct([x["rounding_err_ms_mean"] for x in q if x["rounding_err_ms_mean"] is not None], 50),
                       "max_ms": max((x["rounding_err_ms_max"] for x in q if x["rounding_err_ms_max"] is not None), default=None),
                       "merged_frac": round(sum(x["n_notes_merged"] for x in q) / n_in, 5),
                       "clamped_frac": round(sum(x["n_min_dur_clamped"] for x in q) / n_in, 5),
                       "shifted_frac": round(sum(x["n_onset_shifted"] for x in q) / n_in, 5),
                       "intra_syl_gaps_absorbed": sum(x["n_intra_syl_gaps_absorbed"] for x in q),
                       "cut_offset_hist": dict(sorted(collections.Counter(
                           min(abs(x["cut_offset_ticks_start"]), 24) for x in q).items()))}
    bpm = [r["tempo_bpm"] for r in rows]
    rep["tempo"] = {"median_bpm": _pct(bpm, 50), "p10_bpm": _pct(bpm, 10), "p90_bpm": _pct(bpm, 90),
                    "by_jangdan_median": {k: round(float(np.median([r["tempo_bpm"] for r in rows if r["jangdan"]["name"] == k])), 1)
                                          for k in sorted({r["jangdan"]["name"] for r in rows if r["jangdan"]["name"]})},
                    "within_chunk_spread_median": _pct([r["tempo_bpm_max"] - r["tempo_bpm_min"] for r in rows], 50)}
    # 조별 길이 가중 음도 히스토그램(공통 청)
    prof = {}
    for mode in sorted({r["mode_binary"] for r in rows}):
        h = np.zeros(12)
        for r in rows:
            if r["mode_binary"] != mode:
                continue
            for e in r["events"]:
                if e["k"] == "n":
                    h[pitch.clamp_rel(e["rel"]) % 12] += e["dur"]
        if h.sum():
            prof[mode] = [round(float(x), 2) for x in 100 * h / h.sum()]
    rep["degree_profile_pct"] = prof
    utts = [u for r in rows for u in r["utterances"]]
    book = [u for u in utts if u["book_source"] == "book"]
    rep["lyrics"] = {"utterances": len(utts), "book_frac": round(len(book) / max(len(utts), 1), 4),
                     "syl_count_mismatch_frac_of_book": round(sum(1 for u in book if u["syl_count_mismatch"]) / max(len(book), 1), 4),
                     "match_score_median": _pct([u["match_score"] for u in book if u["match_score"] is not None], 50)}
    return rep


def _f(x, fmt: str = ".1f") -> str:
    return "-" if x is None else format(x, fmt)


def _table(d: dict, cols: tuple[str, ...], head: str) -> str:
    lines = [f"| {head} | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for k, v in d.items():
        lines.append(f"| {k} | " + " | ".join(str(v.get(c, "")) for c in cols) + " |")
    return "\n".join(lines)


def to_markdown(rep: dict) -> str:
    out = [f"# beatgrid 보고서 — 청크 {rep['n_chunks']}개 (빌드 qc_mode={rep['qc_mode_build']})", ""]
    f = rep["funnel"]
    out += ["## Funnel", f"- 박 세그먼트 포함 발화: {f.get('contained')} ({f.get('hours', {}).get('contained')} h)",
            f"- usable strict / relaxed / none: {f.get('usable_strict')} / {f.get('usable_relaxed')} / {f.get('usable_none')}",
            f"- 탈락: no_melody_row {f.get('reason_no_melody_row')}, qc_fail(strict) {f.get('reason_qc_fail')}, opaque {f.get('opaque_overlap')}",
            f"- run/마디/청크: {rep['counters'].get('runs')} / {rep['counters'].get('bars_coverable')} / {rep['counters'].get('chunks')}"
            f" (breaks: " + ", ".join(f"{k[6:]} {v}" for k, v in rep["counters"].items() if k.startswith("break_")) + ")", ""]
    out += ["## 수율 (min_bars × qc) — 학습용 필터 선택용", "| min_bars | " + " | ".join(f"{q} chunks / h" for q in QC_MODES) + " |",
            "|---|" + "---|" * len(QC_MODES)]
    for mb, d in rep["yield"].items():
        out.append(f"| {mb} | " + " | ".join(f"{d[q]['chunks']} / {d[q]['hours']}" for q in QC_MODES) + " |")
    out += ["", "## 조 / split / 박 출처", _table(rep["by_mode"], ("chunks", "hours"), "mode"), "",
            _table(rep["by_mode_binary"], ("chunks", "hours"), "mode2"), "", _table(rep["by_split"], ("chunks", "hours"), "split"), "",
            _table(rep["by_beat_source"], ("chunks", "hours"), "beat_source"), "", _table(rep["by_n_bars"], ("chunks", "hours"), "n_bars"), ""]
    j = rep["jangdan"]
    out += ["## 장단 메타", f"- 원천: {j['by_source']}  평균 confidence {j['mean_confidence']}", _table(j["by_name"], ("chunks", "hours"), "jangdan"), ""]
    m, L, d = rep["melisma"], rep["length"], rep["duration_ticks"]
    out += ["## 멜리스마 · 길이", f"- 음표 {m['notes']} / 음절 {m['syllables']} = {m['notes_per_syllable']} 음표/음절, 멜리스마 음절 비율 {m['syllables_with_melisma_frac']:.1%}, 쉼 tick 비율 {m['rest_tick_frac']:.1%}",
            f"- 청크 이벤트 수 median {L['events_median']} p95 {L['events_p95']} max {L['events_max']}; 초 median {_f(L['seconds_median'])} p95 {_f(L['seconds_p95'])}; 발화/청크 median {L['utterances_per_chunk_median']}",
            f"- 음표 길이(tick) median {d['median']} p95 {d['p95']} max {d['max']}, ≥48 tick {_f(d['frac_ge_48'], '.2%')}", ""]
    r = rep["rounding"]
    out += ["## 양자화", f"- 반올림 오차 평균의 median {_f(r['mean_ms_median'])} ms, 최대 {_f(r['max_ms'])} ms",
            f"- 병합 {r['merged_frac']:.3%}, 최소길이 클램프 {r['clamped_frac']:.3%}, onset 밀림 {r['shifted_frac']:.3%}, 음절 내 gap 흡수 {r['intra_syl_gaps_absorbed']}",
            f"- 절단 오프셋(tick, 24 상한) 히스토그램: {r['cut_offset_hist']}", ""]
    t = rep["tempo"]
    out += ["## 템포", f"- bpm median {_f(t['median_bpm'])} (p10 {_f(t['p10_bpm'])}, p90 {_f(t['p90_bpm'])}); 청크 내 bpm 범위 median {_f(t['within_chunk_spread_median'])}",
            f"- 장단별 median bpm: {t['by_jangdan_median']}", ""]
    out += ["## 조별 음도 프로파일(길이 가중 %, 공통 청 기준 0..11)", "| mode2 | " + " | ".join(str(i) for i in range(12)) + " |", "|---|" + "---|" * 12]
    for mode, prof in rep["degree_profile_pct"].items():
        out.append(f"| {mode} | " + " | ".join(f"{x:.1f}" for x in prof) + " |")
    ly = rep["lyrics"]
    out += ["", "## 가사", f"- 발화 {ly['utterances']}, 창본 일치 비율 {ly['book_frac']:.1%}, 창본 음절 수 불일치(창본 일치분 중) {ly['syl_count_mismatch_frac_of_book']:.1%}, match_score median {ly['match_score_median']}",
            f"- tonic level: {rep['tonic_levels']}, irregular 마디 청크 {rep['irregular_bar_chunks']}", ""]
    return "\n".join(out)


ROMAN = {"계면조": "gyemyeonjo", "우조": "ujo", "평조": "pyeongjo", "설렁제": "seolleongje", "경드름": "gyeongdeureum"}


def figures(rows: list[dict], rep: dict, out_dir: str) -> list[str]:
    """그림의 글자는 로마자(matplotlib 기본 글꼴에 한글이 없다)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    paths = []
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist([r["tempo_bpm"] for r in rows], bins=40, color="#4e79a7")
    ax.set_xlabel("tempo (bpm, tapped beat)"); ax.set_ylabel("chunks"); ax.set_title("Tempo per chunk")
    p = os.path.join(out_dir, "tempo_hist.png"); fig.tight_layout(); fig.savefig(p, dpi=120); plt.close(fig); paths.append(p)
    if rep["degree_profile_pct"]:
        fig, ax = plt.subplots(figsize=(7, 3.5))
        xs = np.arange(12); w = 0.8 / max(len(rep["degree_profile_pct"]), 1)
        for i, (mode, prof) in enumerate(rep["degree_profile_pct"].items()):
            ax.bar(xs + i * w, prof, width=w, label=ROMAN.get(mode, mode))
        ax.set_xticks(xs + w / 2); ax.set_xticklabels(range(12)); ax.set_ylabel("% of note duration"); ax.legend(); ax.set_title("Degree profile on the common tonic")
        p = os.path.join(out_dir, "degree_profiles.png"); fig.tight_layout(); fig.savefig(p, dpi=120); plt.close(fig); paths.append(p)
    fig, ax = plt.subplots(figsize=(5, 3))
    nb = collections.Counter(r["n_bars"] for r in rows)
    ax.bar(list(nb), [nb[k] for k in nb], color="#59a14f"); ax.set_xlabel("bars per chunk"); ax.set_ylabel("chunks")
    p = os.path.join(out_dir, "n_bars_hist.png"); fig.tight_layout(); fig.savefig(p, dpi=120); plt.close(fig); paths.append(p)
    return paths


def run(out_dir: str, max_bars: int = 4) -> dict:
    rows = io.read_jsonl(os.path.join(out_dir, "chunks.jsonl"))
    br_path = os.path.join(out_dir, "build_report.json")
    build_report = io.read_json(br_path) if os.path.exists(br_path) else None
    rep = compute(rows, build_report, max_bars)
    rdir = os.path.join(out_dir, "report")
    os.makedirs(rdir, exist_ok=True)
    io.write_json(os.path.join(rdir, "report.json"), rep)
    with open(os.path.join(rdir, "report.md"), "w", encoding="utf-8") as fp:
        fp.write(to_markdown(rep))
    figures(rows, rep, rdir)
    return rep
