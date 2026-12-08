"""report.md: 아침에 이것만 보면 되게. 표 + '결과 읽는 법' 자동 판정."""
from __future__ import annotations

import json
import os

import numpy as np

from . import data as D
from .config import out
from .evaluate import BINS, FEAT_KO


def _f(x, n=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{n}f}"


def position(js_sys, js_low, js_ref):
    """0 = 바닥선(n-gram)과 같음, 1 = 실제(train 대 test)만큼 가까움."""
    den = js_low - js_ref
    return (js_low - js_sys) / den if abs(den) > 1e-9 else float("nan")


def verdicts(R, runs):
    V = []
    Ball, Bbeat = R["B"].get("all", {}), R["B"].get("beat", {})
    mean_js = lambda row: float(np.mean(list(row["js"].values())))   # noqa: E731
    for tag, lab in (("", "top-p 0.9"), ("_p1", "top-p 1.0")):
        e1, e0 = Ball.get("E1" + tag), Ball.get("E0" + tag)
        if e1 and e0:
            ref = mean_js(Ball["real(train 표본)"])
            pos = position(mean_js(e1), mean_js(e0), ref)
            V.append((f"E1이 B에서 n-gram과 비슷한가 ({lab})",
                      f"평균 JS E1 {mean_js(e1):.4f} · n-gram {mean_js(e0):.4f} · 실제끼리 {ref:.4f} → 위치 {pos:.2f} (0 = n-gram, 1 = 실제)",
                      "배운 게 없음 → 정렬·토큰화 점검" if pos < 0.2 else ("실제에 가까움" if pos > 0.7 else "n-gram보다는 실제 쪽")))
    A = R["A"]
    if "E2_minus_E1_ci95" in A:
        d = A["E2"]["bits_per_syl"] - A["E1"]["bits_per_syl"]
        lo, hi = A["E2_minus_E1_ci95"]
        V.append(("E1과 E2의 NLL 차이", f"{d:.3f} bit/음절 (95% 구간 {lo}~{hi}); 전체 {A['E1']['bits_per_syl']:.2f} bit/음절의 {100 * d / A['E1']['bits_per_syl']:.1f}%",
                  "가사를 거의 못 씀 → 가사 입력 방식 점검" if d < 0.2 else "가사를 씀"))
    if "E1" in Ball:
        g, r = Ball["E1"]["copy"], Ball["real(test)"]["copy"]
        V.append(("C 최장 일치 구간", f"E1 중앙 {g['median']:.0f}·p90 {g['p90']:.0f}·최대 {g['max']} 음 / 실제 test 중앙 {r['median']:.0f}·p90 {r['p90']:.0f}·최대 {r['max']} 음",
                  "외움 → 모델 축소·dropout 증가" if g["p90"] > 2 * r["p90"] else "외운 흔적 없음"))
    for tag, lab in (("", "top-p 0.9"), ("_p1", "top-p 1.0")):
        if "E3" + tag in Bbeat and "E4" + tag in Bbeat:
            j3, j4 = mean_js(Bbeat["E3" + tag]), mean_js(Bbeat["E4" + tag])
            ref = mean_js(Bbeat["real(train 표본)"])
            V.append((f"E4(박) 대 E3(시간), 같은 15h ({lab})", f"평균 JS E3 {j3:.4f} · E4 {j4:.4f} · 실제끼리 {ref:.4f}; 청취는 06_synth",
                      "차이가 실제끼리 거리보다 작음 → 분포로는 구분 안 됨, 청취로 판단" if abs(j3 - j4) < ref else
                      ("분포 기준 E4가 나음" if j4 < j3 else "분포 기준 E4가 나쁨")))
    e5 = [(k, A[k]["bits_per_syl"]) for k in ("E5a", "E5b", "E1") if k in A]
    if len(e5) == 3:
        V.append(("E5 데이터 곡선 (25% · 50% · 100%)", " → ".join(f"{v:.2f}" for _, v in e5) + " bit/음절",
                  "계속 내려감 → 데이터가 병목, 정렬 데이터 확대" if e5[2][1] < e5[1][1] - 0.05 else "평평해짐 → 데이터 양보다 다른 병목"))
    return V


def run(cfg):
    R = D.read_json(out(cfg, "05_eval", "results.json"))
    chk = D.read_json(out(cfg, "00_check", "report.json"))
    tk = D.read_json(out(cfg, "01_tokens", "report.json"))
    runs = {}
    for e in cfg.experiments:
        p = out(cfg, "03_runs", e, "summary.json")
        if os.path.exists(p):
            runs[e] = D.read_json(p)
            w = out(cfg, "03_runs", e, "wandb.json")
            runs[e]["wandb"] = D.read_json(w)["url"] if os.path.exists(w) else ""
    L = ["# l2mtx_v1 결과 (하룻밤 파이프라인)", ""]
    L += ["## 아침에 결과 읽는 법 (자동 판정)", "", "| 질문 | 수치 | 판정 |", "|---|---|---|"]
    for q, v, j in verdicts(R, runs):
        L.append(f"| {q} | {v} | {j} |")
    L += ["", "## 데이터", "",
          f"- 발화 {chk['utts']:,}개, {chk['hours']} h, {chk['songs']}곡, 음절당 음표 {chk['notes_per_syl']}",
          f"- 분할(사설 묶음 기준) 발화 수: {json.dumps(chk['split_utts'], ensure_ascii=False)}; 묶음 {chk['split']['n_groups']}개",
          f"- 누수: test 8-gram 중 train에 있는 비율 {chk['leak']['test']['8gram_in_train_frac']}, 같은 가사열 {chk['leak']['test']['same_text_as_train(>=4syl)']}",
          f"- 비트 통과 {chk['beat']['songs_kept']}/{chk['beat']['songs_total']}곡, {chk['beat']['hours_kept']} h (Div {json.dumps(chk['beat']['div_counts'])})",
          f"- 토큰: v0 {tk['v0']['tokens']['total']:,} · v1 {tk['v1']['tokens']['total']:,}; 역변환 실패 v0 {tk['v0']['roundtrip_fail']} · v1 {tk['v1_tps_scan'][str(tk['v1']['ticks_per_sub'])]['roundtrip_fail']}",
          ""]
    L += ["## 학습", "", "| 실험 | 토큰 | 데이터 | 가사 | train 발화 | 파라미터 | epoch | best val nats/tok | 분 | wandb |", "|---|---|---|---|---|---|---|---|---|---|"]
    for e, s in runs.items():
        L.append(f"| {e} | {s['tok']} | {s['subset']} ×{s['frac']} | {s['lyrics']}{' +syl' if s.get('syl_content') else ''} | {s['train_utts']:,} | {s['params'] / 1e6:.2f}M | {s['epochs']} | {s['best_val_nats_per_tok']:.4f} | {s['minutes']:.1f} | {s['wandb']} |")
    L += ["", "## A. 음절당 bit (test, 낮을수록 좋음)", "", "| 시스템 | 평가셋 | bit/음절 | nats/토큰 |", "|---|---|---|---|"]
    for k, v in R["A"].items():
        if isinstance(v, dict):
            L.append(f"| {k} | {v['set']} | {v['bits_per_syl']:.3f} | {v['nats_per_tok']:.4f} |")
    L += ["", "차이의 95% 구간(곡 단위 bootstrap): " + ", ".join(f"{k} {v}" for k, v in R["A"].items() if k.endswith("ci95")), ""]
    for setname in ("all", "beat"):
        B = R["B"].get(setname)
        if not B:
            continue
        L += [f"## B·C·D. 분포 거리 · 베끼기 · 구 끝 늘이기 (test {setname})", "",
              "| 시스템 | " + " | ".join(f"JS {FEAT_KO[f]}" for f in BINS) + " | PD↑ | DD↑ | MD↓ | 최장일치 중앙/p90/최대 | 구끝 log비 | 음표/음절 | 쉼비율 |",
              "|---" * (len(BINS) + 8) + "|"]
        for k, v in B.items():
            pair = v.get("pair", {})
            cp = v.get("copy")
            L.append(f"| {k} | " + " | ".join(_f(v["js"][f]) for f in BINS) +
                     f" | {_f(pair.get('PD'))} | {_f(pair.get('DD'))} | {_f(pair.get('MD'), 2)} | "
                     f"{(str(int(cp['median'])) + '/' + str(int(cp['p90'])) + '/' + str(cp['max'])) if cp else '–'} | {_f(v.get('final_len'), 2)} | "
                     f"{_f(v.get('notes_per_syl'), 2)} | {_f(v.get('restfrac'), 3)} |")
        L.append("")
    if R["D"].get("shuffle"):
        L += ["## D. 가사 섞기", "", "| 시스템 | 섞은 뒤 bit/음절 | 증가 | 95% 구간 |", "|---|---|---|---|"]
        for k, v in R["D"]["shuffle"].items():
            L.append(f"| {k} | {v['bits_per_syl']:.3f} | {v['delta_bits_per_syl']:+.3f} | {v['ci95']} |")
        L.append("")
    if R["E"].get("control"):
        L += ["## E. 제어 (E4: 같은 가사에 Div·Tempo를 바꿔 줌)", "", "| Div | Tempo(BPM) | 박당 음절 | 실제 박당 음절 | 음절당 초 | 정박 비율 | ½박 비율 | ⅓박 비율 |", "|---|---|---|---|---|---|---|---|"]
        real = {(r["div"], r["tempo_tok"]): r["syl_per_beat"] for r in R["E"]["real"]}
        for r in R["E"]["control"]:
            L.append(f"| {r['div']} | {r['bpm']:.0f} | {r['syl_per_beat']:.2f} | {_f(real.get((r['div'], r['tempo_tok'])), 2)} | {r['sec_per_syl']:.2f} | {r['onbeat_frac']:.2f} | {r['half_frac']:.2f} | {r['third_frac']:.2f} |")
        L.append("")
    man = out(cfg, "06_synth", "manifest.json")
    if os.path.exists(man):
        M = D.read_json(man)
        ok = sum(v.get("ok", False) for m in M for v in m["systems"].values())
        tot = sum(len(m["systems"]) for m in M)
        L += ["## 06. 합성", "", f"- {len(M)}세트, {ok}/{tot} 합성 성공 → `{out(cfg, '06_synth')}`", ""]
    with open(out(cfg, "report.md"), "w", encoding="utf-8") as fp:
        fp.write("\n".join(L) + "\n")
    print(out(cfg, "report.md"))
