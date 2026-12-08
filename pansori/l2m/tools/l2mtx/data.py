"""00_check: 데이터 읽기 → 발화 이벤트열, 사설 기준 분할, 곡별 비트 품질 검사.

발화 하나 = 음절 목록 + 이벤트열 [kind, pitch, onset_s, dur_s, syl_idx]
  kind: 'n' 음표, 'r' 쉼, 'a' 숨(AP).  onset은 발화 시작 기준 초.
음절 i의 첫 음표가 음절의 시작이다. 음표 사이 틈은 min_rest_s 이상이면 쉼/숨, 짧으면 앞 음표를 늘려 메운다.
"""
from __future__ import annotations

import collections
import glob
import json
import os
import random
import re
import unicodedata

import numpy as np

from .config import out


def nfc(s):
    return unicodedata.normalize("NFC", s)


def iter_jsonl(path):
    with open(path, encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fp:
        for r in rows:
            fp.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(obj, fp, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def read_json(path):
    with open(path, encoding="utf-8") as fp:
        return json.load(fp)


# ------------------------------------------------------------------ 발화 → 이벤트

def _ap_spans(phones):
    return [(s, e) for p, s, e in phones if p == "AP"]


def _covered(spans, s, e):
    return sum(max(0.0, min(e, b) - max(s, a)) for a, b in spans)


def build_events(row: dict, ap_spans: list, dcfg) -> tuple[list | None, str]:
    """melody_data 한 줄 → 이벤트열. 실패하면 (None, 이유)."""
    notes = []                                       # [pitch, s, e, syl]
    for i, syl in enumerate(row["syllables"]):
        for p, s, e in syl["notes"]:
            notes.append([int(p), float(s), float(e), i])
    notes.sort(key=lambda n: (n[1], n[3]))
    if any(notes[k][3] > notes[k + 1][3] for k in range(len(notes) - 1)):
        return None, "음절 순서와 음표 순서가 어긋남"
    # 겹침은 앞 음표를 잘라 없앤다
    for k in range(len(notes) - 1):
        if notes[k][2] > notes[k + 1][1]:
            notes[k][2] = notes[k + 1][1]
    notes = [n for n in notes if n[2] - n[1] > 1e-4]
    if {n[3] for n in notes} != set(range(len(row["syllables"]))):
        return None, "음표 없는 음절"
    ev = []
    for k, (p, s, e, si) in enumerate(notes):
        ev.append(["n", p, s, e - s, si])
        nxt = notes[k + 1][1] if k + 1 < len(notes) else None
        if nxt is None:
            gap_end = float(row["duration"])
            gap = gap_end - e
            if gap >= dcfg.min_rest_s and dcfg.keep_trailing != "none":
                is_ap = _covered(ap_spans, e, gap_end) >= dcfg.ap_overlap * gap
                if dcfg.keep_trailing == "all" or is_ap:
                    ev.append(["a" if is_ap else "r", 0, e, gap, si])
            continue
        gap = nxt - e
        if gap < dcfg.min_rest_s:
            ev[-1][3] += max(0.0, gap)              # 짧은 틈은 앞 음표에 붙인다
        else:
            is_ap = _covered(ap_spans, e, nxt) >= dcfg.ap_overlap * gap
            ev.append(["a" if is_ap else "r", 0, e, gap, si])
    for x in ev:
        x[2] = round(x[2], 4)
        x[3] = round(x[3], 4)
    return ev, ""


# ------------------------------------------------------------------ 사설 기준 분할

def song_title(stem: str, singers: set) -> str:
    parts = stem.split("-")[1:]
    keep = [p for p in parts if p and not re.fullmatch(r"[\d_]+", p) and p not in singers]
    t = "".join(keep)
    t = re.sub(r"\d+", "", t)
    t = re.sub(r"[^가-힣]", "", t)
    for s in singers:
        t = t.replace(s, "")
    return t


def _ngrams(syls, n):
    return {tuple(syls[i:i + n]) for i in range(len(syls) - n + 1)}


class _UF:
    def __init__(self, keys):
        self.p = {k: k for k in keys}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def make_split(utts: list, scfg, singers: set) -> tuple[dict, dict]:
    """곡(uuid)을 사설 묶음으로 합친 뒤 묶음 단위로 train/val/test. → (uuid→split, 리포트)."""
    by_song = collections.defaultdict(list)
    for u in utts:
        by_song[u["uuid"]].append(u)
    songs = sorted(by_song)
    grams = {s: set().union(*[_ngrams(u["syls"], scfg.ngram_n) for u in by_song[s]]) for s in songs}
    uf = _UF(songs)
    merges = collections.Counter()
    pairs = []
    for i, a in enumerate(songs):
        for b in songs[i + 1:]:
            A, B = grams[a], grams[b]
            if not A or not B:
                continue
            c = len(A & B) / min(len(A), len(B))
            if c >= scfg.overlap_threshold:
                uf.union(a, b)
                merges["lyrics"] += 1
                pairs.append((a, b, round(c, 3)))
    if scfg.title_merge:
        by_title = collections.defaultdict(list)
        for s in songs:
            t = song_title(by_song[s][0]["song_stem"], singers)
            if len(t) >= 3:
                by_title[t].append(s)
        for t, ss in by_title.items():
            for s in ss[1:]:
                if uf.find(s) != uf.find(ss[0]):
                    merges["title"] += 1
                uf.union(ss[0], s)
    groups = collections.defaultdict(list)
    for s in songs:
        groups[uf.find(s)].append(s)
    hours = {g: sum(u["dur"] for s in ss for u in by_song[s]) / 3600 for g, ss in groups.items()}
    total = sum(hours.values())
    order = sorted(groups)
    random.Random(scfg.seed).shuffle(order)
    fr = scfg.fractions
    assign, acc = {}, {"test": 0.0, "val": 0.0, "train": 0.0}
    for g in order:
        if hours[g] > 0.25 * total:                  # 거대 묶음은 train으로
            sp = "train"
        elif acc["test"] < fr["test"] * total:
            sp = "test"
        elif acc["val"] < fr["val"] * total:
            sp = "val"
        else:
            sp = "train"
        acc[sp] += hours[g]
        for s in groups[g]:
            assign[s] = sp
    sizes = sorted((len(v) for v in groups.values()), reverse=True)
    rep = {
        "n_songs": len(songs), "n_groups": len(groups), "largest_groups": sizes[:10],
        "largest_group_hours": round(max(hours.values()), 2),
        "merges": dict(merges), "hours": {k: round(v, 2) for k, v in acc.items()},
        "example_lyric_merges": [
            [by_song[a][0]["song_stem"], by_song[b][0]["song_stem"], c] for a, b, c in sorted(pairs, key=lambda x: -x[2])[:12]],
    }
    return assign, rep


def leak_check(utts: list, n: int = 8) -> dict:
    """split을 넘는 같은 가사 점검: 같은 음절열, 그리고 test 발화의 8-gram이 train에 있는 비율."""
    train_text = collections.Counter(" ".join(u["syls"]) for u in utts if u["split"] == "train")
    train_grams = set()
    for u in utts:
        if u["split"] == "train":
            train_grams |= _ngrams(u["syls"], n)
    out = {}
    for sp in ("val", "test"):
        us = [u for u in utts if u["split"] == sp]
        same = sum(1 for u in us if " ".join(u["syls"]) in train_text and len(u["syls"]) >= 4)
        g_hit = g_all = 0
        for u in us:
            g = _ngrams(u["syls"], n)
            g_all += len(g)
            g_hit += len(g & train_grams)
        out[sp] = {"utts": len(us), "same_text_as_train(>=4syl)": same,
                   f"{n}gram_in_train_frac": round(g_hit / max(g_all, 1), 4)}
    return out


# ------------------------------------------------------------------ 비트 품질

def _phase(beats: np.ndarray, t: float):
    i = int(np.searchsorted(beats, t, side="right")) - 1
    if i < 0 or i + 1 >= len(beats):
        return None
    return (t - beats[i]) / (beats[i + 1] - beats[i])


def grid_excess(phases: np.ndarray, d: int, tol: float) -> float:
    """격자 k/d ± tol 안에 든 비율을 균일 분포 기대치 대비 초과분으로(0 = 균일, 1 = 전부 격자 위)."""
    pts = np.arange(d) / d
    dist = np.abs(((phases[:, None] - pts[None, :]) + 0.5) % 1.0 - 0.5).min(axis=1)
    mass = float((dist <= tol).mean())
    expect = min(1.0, 2 * tol * d)
    return (mass - expect) / (1 - expect)


def find_segment(segs, t0, t1, slack):
    for sg in segs:
        if sg["start"] - slack <= t0 and t1 <= sg["end"] + slack and len(sg["beats"]) >= 4:
            return sg
    return None


def beat_check(utts: list, beats_dir: str, bcfg) -> tuple[dict, dict]:
    """곡마다 음절 시작의 박 안 위치 히스토그램 → Div(2|3) 또는 제외. 발화마다 박 시각을 붙인다."""
    beat_files = {}
    for f in glob.glob(os.path.join(beats_dir, "*.json")):
        d = read_json(f)
        beat_files[nfc(d["stem"]).split("-")[0].lower()] = d
    by_song = collections.defaultdict(list)
    for u in utts:
        by_song[u["uuid"]].append(u)
    songs = {}
    for uuid, us in by_song.items():
        bf = beat_files.get(uuid)
        phases = []
        for u in us:
            u["beat"] = None
            if not bf:
                continue
            t0, t1 = u["t0"], u["t0"] + u["dur"]
            sg = find_segment(bf["segments"], t0, t1, bcfg.seg_slack_s)
            if sg is None:
                continue
            b = np.asarray(sg["beats"], float)
            lo = max(0, int(np.searchsorted(b, t0)) - 2)
            hi = min(len(b), int(np.searchsorted(b, t1)) + 2)
            bb = b[lo:hi]
            if len(bb) < 3:
                continue
            ons = [t0 + e[2] for e in u["ev"] if e[0] == "n" and (e is _first_note(u["ev"], e[4]))]
            ph = [p for p in (_phase(bb, t) for t in ons) if p is not None]
            if len(ph) < max(2, 0.6 * len(ons)):
                continue
            inside = bb[(bb >= t0) & (bb <= t1)]
            iv = np.diff(inside) if len(inside) >= 2 else np.diff(bb)
            u["beat"] = {"times": [round(float(x - t0), 4) for x in bb], "bpm": round(float(60.0 / np.median(iv)), 2)}
            phases.extend(ph)
        ph = np.asarray(phases)
        rec = {"n_onsets": int(len(ph)), "div": None, "excess": {}, "offset": {}, "hist24": [], "hist24_shifted": []}
        if len(ph):
            rec["hist24"] = np.histogram(ph, bins=24, range=(0, 1))[0].tolist()
            o1 = circ_offset(ph, 1)
            for d in bcfg.divs:
                od = circ_offset(ph, d)
                # 격자 d의 위상은 1/d 단위로 모호하다 → 박 하나 위상(o1)에 가장 가까운 후보를 '박'으로
                cands = [od + k / d for k in range(d)]
                od = min(cands, key=lambda c: abs(((c - o1) + 0.5) % 1.0 - 0.5))
                rec["offset"][str(d)] = round(float(od), 4)
                rec["excess"][str(d)] = round(grid_excess((ph - od) % 1.0, d, bcfg.tol), 4)
            best_d = max(bcfg.divs, key=lambda d: rec["excess"][str(d)])
            # 우연 기준: 균일 위상에서 위상까지 맞춘 초과 집중도의 99%점 ≈ 3/sqrt(n) (모의실험, 리포트 참고)
            rec["null_bar"] = round(bcfg.null_k / np.sqrt(len(ph)), 4)
            if (len(ph) >= bcfg.min_onsets and rec["excess"][str(best_d)] >= bcfg.min_excess
                    and rec["excess"][str(best_d)] >= rec["null_bar"]):
                rec["div"] = best_d
            rec["beat_offset"] = rec["offset"][str(best_d)]
            rec["hist24_shifted"] = np.histogram((ph - rec["beat_offset"]) % 1.0, bins=24, range=(0, 1))[0].tolist()
            rec["reason"] = ("ok" if rec["div"] else
                             "음절 시작이 적음" if len(ph) < bcfg.min_onsets else "박 격자에 안 몰림")
        else:
            rec["reason"] = "비트 없음"
        rec["stem"] = us[0]["song_stem"]
        rec["hours"] = round(sum(u["dur"] for u in us) / 3600, 3)
        rec["beat_hours"] = round(sum(u["dur"] for u in us if u["beat"]) / 3600, 3)
        songs[uuid] = rec
    for u in utts:
        rec = songs[u["uuid"]]
        u["div"] = rec["div"] if (rec["div"] and u.get("beat")) else None
        u["beat_offset"] = rec.get("beat_offset", 0.0) if u["div"] else 0.0
    kept = [u for u in utts if u["div"]]
    rep = {
        "songs_total": len(songs),
        "songs_kept": sum(1 for r in songs.values() if r["div"]),
        "reasons": collections.Counter(r["reason"] for r in songs.values()),
        "div_counts": collections.Counter(r["div"] for r in songs.values() if r["div"]),
        "hours_all": round(sum(u["dur"] for u in utts) / 3600, 2),
        "hours_beat_covered": round(sum(u["dur"] for u in utts if u.get("beat")) / 3600, 2),
        "hours_kept": round(sum(u["dur"] for u in kept) / 3600, 2),
        "kept_by_split": collections.Counter(u["split"] for u in kept),
    }
    return songs, rep


def _first_note(ev, si):
    for e in ev:
        if e[0] == "n" and e[4] == si:
            return e
    return None


def circ_offset(ph: np.ndarray, d: int) -> float:
    """박 안 위치의 d-주기 원형 평균 → 격자 위상(박 비율). 가수는 북보다 조금 앞서 들어가는 경향이 있어 곡마다 보정한다."""
    return float(np.angle(np.exp(2j * np.pi * d * ph).mean()) / (2 * np.pi * d))


# ------------------------------------------------------------------ 실행

def run(cfg, limit: int | None = None) -> dict:
    P, D = cfg.paths, cfg.data
    seg = {r["item_name"]: r for r in iter_jsonl(P.segments)}
    spk = read_json(P.spk_map)
    singers = set(spk["speakers"]) - {"unknown"}
    item2spk = spk.get("item2spk", {})
    aps = {r["item_name"]: _ap_spans(r["phones"]) for r in iter_jsonl(P.phones)}
    funnel = collections.Counter()
    utts = []
    for k, row in enumerate(iter_jsonl(P.melody_data)):
        if limit and k >= limit:
            break
        funnel["rows"] += 1
        if not row["syllables"]:
            funnel["drop: 음표가 음절보다 적음(묶기 실패)"] += 1
            continue
        if D.rows == "pass" and not row["qc"]["pass"]:
            funnel["drop: qc 불통과"] += 1
            continue
        if len(row["syllables"]) > D.max_syllables:
            funnel["drop: 음절이 너무 많음"] += 1
            continue
        syls = [nfc(s["syl"]) for s in row["syllables"]]
        if not all(len(s) == 1 and "가" <= s <= "힣" for s in syls):
            funnel["drop: 한글 음절 아닌 가사"] += 1
            continue
        ev, why = build_events(row, aps.get(row["item_name"], []), D)
        if ev is None:
            funnel["drop: " + why] += 1
            continue
        s = seg[row["item_name"]]
        utts.append({
            "item": row["item_name"], "uuid": row["uuid"], "song_stem": nfc(s["song_stem"]),
            "spk": item2spk.get(row["item_name"], "unknown"), "mode": row["mode"],
            "t0": float(s["song_start"]), "dur": float(row["duration"]),
            "qc_pass": bool(row["qc"]["pass"]), "syls": syls, "ev": ev,
        })
        funnel["kept"] += 1
    assign, split_rep = make_split(utts, cfg.split, singers)
    for u in utts:
        u["split"] = assign[u["uuid"]]
    leak = leak_check(utts)
    songs, beat_rep = beat_check(utts, P.beats_dir, cfg.beat)
    write_jsonl(out(cfg, "00_check", "utts.jsonl"), utts)
    write_json(out(cfg, "00_check", "songs.json"), songs)
    n_notes = sum(1 for u in utts for e in u["ev"] if e[0] == "n")
    n_syl = sum(len(u["syls"]) for u in utts)
    rep = {
        "funnel": dict(funnel),
        "hours": round(sum(u["dur"] for u in utts) / 3600, 2),
        "hours_qc_pass": round(sum(u["dur"] for u in utts if u["qc_pass"]) / 3600, 2),
        "utts": len(utts), "songs": len({u["uuid"] for u in utts}),
        "syllables": n_syl, "notes": n_notes, "notes_per_syl": round(n_notes / max(n_syl, 1), 3),
        "rests": sum(1 for u in utts for e in u["ev"] if e[0] == "r"),
        "aps": sum(1 for u in utts for e in u["ev"] if e[0] == "a"),
        "split": split_rep, "split_utts": collections.Counter(u["split"] for u in utts),
        "leak": leak, "beat": beat_rep,
    }
    write_json(out(cfg, "00_check", "report.json"), rep)
    _plot(cfg, songs)
    return rep


def _plot(cfg, songs):
    from .plotutil import setup
    plt = setup()
    recs = [r for r in songs.values() if r["n_onsets"] >= 60]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    x = (np.arange(24) + 0.5) / 24
    for ax, (label, pick) in zip(axes, [("2분할로 판정", lambda r: r["div"] == 2), ("3분할로 판정", lambda r: r["div"] == 3),
                                        ("제외", lambda r: not r["div"])]):
        hs = [np.asarray(r["hist24_shifted"], float) / max(1, sum(r["hist24_shifted"])) for r in recs if pick(r)]
        if hs:
            ax.bar(x, np.mean(hs, axis=0), width=1 / 24 * 0.9, color="#4c72b0")
        for v in (1 / 3, 1 / 2, 2 / 3):
            ax.axvline(v, color="#999", lw=0.8, ls="--")
        ax.set_title(f"{label} ({len(hs)}곡)")
        ax.set_xlabel("박 안 위치 (곡별 위상 보정 후, 0 = 박)")
    axes[0].set_ylabel("음절 시작 비율")
    fig.tight_layout()
    fig.savefig(out(cfg, "00_check", "beat_phase_hist.png"), dpi=110)
    plt.close(fig)
