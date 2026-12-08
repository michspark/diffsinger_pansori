# beatgrid — 박 레이블 + 가사 + ROSVOT 음표 → 박 격자 청크

손으로 찍은 박(`Pansori_Data/beat_orig/beat_labels`)을 박 시계로 삼아, DiffSinger 레포의 음절–음표 정렬
(`pansori/data/full/melody_data.jsonl`)을 tick(박당 12)으로 양자화하고, 12박 = 1마디로 묶은 청크를 만든다.
설계와 결정 사항은 `~/.claude/plans/l2m-shimmering-flask.md`, 상위 설계는
`docs/superpowers/specs/2026-10-08-mode-aware-l2m-design.md` §4.5.

```
conda activate pansori                                   # 새 환경 없음. python 3.10, numpy 1.26
python -m tools.beatgrid validate-inputs                 # 입력 건수 확인
python -m tools.beatgrid build [--qc-mode none|relaxed|strict]   # chunks.jsonl, build_report.json, splits.json
python -m tools.beatgrid validate                        # 전 행 불변식
python -m tools.beatgrid serialize    [--min-bars 2] [--qc none] [--no-pos]   # tuples/{split}.jsonl + .txt
python -m tools.beatgrid serialize-cp [--min-bars 2] [--qc none]             # cp/{split}.jsonl + cp_vocab.json
python -m tools.beatgrid export-ds    [--min-bars 2] [--qc none]             # scores/{split}/{chunk_id}.txt
python -m tools.beatgrid stats                           # report/report.md, report.json, *.png
python -m tools.beatgrid inspect --chunk <chunk_id>      # 초/tick/튜플/악보 나란히
python -m tools.beatgrid resplit [--seed N] [--singer-disjoint]
python -m pytest tools/beatgrid/tests -q                 # 레포 루트에서
```

출력은 `config.yaml`의 `out_dir`(기본 `Pansori_Data/l2m/beatgrid_v1/`). 레포에는 코드·테스트만 둔다.

## 결정(2026-10-19)

- 찍은 박 1개 = 1박, **12박 = 1마디로 모든 장단 통일**(장단 레이블이 아직 없음). 마디는 `down` 플래그에서만 온다.
- 표현에 **마디 위치는 넣지 않는다**. 박 내 위치(`pos`, 0–11)와 tick 길이만. 마디·박 index는 canonical에 남긴다.
- 청크 = 연속 usable 발화를 2~4마디로 묶고 마디 경계에서 자른다. 경계가 음표 안이면 그 음절의 가까운 끝으로 옮긴다.
- 빌드는 **1마디 이상 전부, qc_mode=none**으로 만들고(`qc.all_pass`/`all_relaxed` 플래그 보존), `--min-bars`·`--qc`는
  직렬화·악보·통계 단계의 필터다. 재빌드 없이 수율표(`report.md`)를 보고 고른다.
- 음높이는 (곡, 조) 청 기준 반음 `rel`(tokens.py와 동일, tokenizer.json과 384/384 일치), 직렬화는 `deg = rel % 12`, `oct = rel // 12`.
- 장단은 메타만: `jangdan_labels/` 구간 > 파일명 접미사 > 창본 블록 투표(청크 단위) > null.

## 수율(실측, 빌드 qc none)

| min_bars | strict chunks / h | relaxed | none |
|---|---|---|---|
| 1 | 363 / 1.15 | 596 / 1.96 | 2184 / 9.50 |
| **2** | 146 / 0.71 | 263 / 1.29 | **1454 / 7.99** |
| 3 | 90 / 0.51 | 157 / 0.89 | 1003 / 6.19 |

strict QC(음절마다 겹치는 음표가 있고 음절 ≥ 30 ms)를 통과하는 연속 발화가 짧아서 strict는 1시간 남짓이다.
병목은 박 레이블이 아니라 QC다(MELODY.md가 "미진단"으로 남긴 원인).

## 파일

| 파일 | 역할 |
|---|---|
| `config.yaml` | 절대 경로 + 임계값(tick 12, 포함 허용 0.05 s, 박 중복 0.1 s, 외삽 1박, onset 밀림 한도 2 tick, rest 최소 1 tick, run gap 4박, max_bars 4, min_bars 2) |
| `index.py` | segments.jsonl(마스터) + melody_data + lyrics_snapped + spk_map ↔ done 박 세그먼트. contained/opaque, usable 사유 |
| `beatclock.py` | 박 ↔ 초 ↔ tick 선형 보간, 중복 박 병합, `down` → 마디, 템포 |
| `pitch.py` | tonic.json(span→piece→corpus), 곡 음역, anchor octave, rel/deg/oct |
| `quantize.py` | 발화 → tick 이벤트: 반올림, 단조 패스, 병합 가드, 음절 내 gap 흡수, rest |
| `chunk.py` | run → 덮을 수 있는 마디 → 균등 분할 → 음절 안전 절단 → 재기준 |
| `jangdan.py`, `splits.py` | 장단 메타, uuid(또는 창자) 단위 split |
| `build.py`, `schema.py` | 행 조립, 불변식 |
| `serialize_tuples.py` | `(syl,deg,oct,pos,dur)` 텍스트 + `parse_tuples` 역변환 |
| `serialize_cp.py` | `[SYL,DEG,OCT,POS,DUR]` id + vocab(SYL 데이터 결정 + `-` `_` UNK, DEG 16, OCT 8, POS 15, DUR 55) |
| `export_ds.py` | `make_ds.py from-score` 악보(`syl note dur_s`, `-` 멜리스마, `_ rest`), 초는 `beat_times`로 역변환 |
| `stats.py` | funnel, 수율표, 조/split/박출처/장단, 멜리스마, 양자화 오차, 템포, 조별 음도 프로파일, 가사 |

## 청크 행(`chunks.jsonl`) 요약

`chunk_id = {uuid}_s{박세그먼트id}_b{첫마디}`. `events`는 `[0, n_ticks)`를 빈틈 없이 덮는 `{k, on, dur, pos, bar, beat, syl, cont, midi, rel, deg, oct, utt, si, ni}`.
`beat_times`(청크가 걸친 박의 시각)로 tick → 초를 되돌린다. `utterances`에는 QC 플래그·창본 텍스트·match_score·음절 수 불일치.
`qc`에 병합·클램프·밀림·반올림 오차·절단 오프셋. 전체 스키마는 계획 §3, 불변식은 `schema.validate_chunk`.

## 튜플 텍스트 예

```
<mode=계면조> <mode2=계면조> <tonic=B3> <tempo=75> <jangdan=엇중모리> <tpb=12>
아 이 고 아 이 고 ...
(_,R,R,0,11) (아,10,-1,11,1) (-,10,0,0,3) (이,7,0,3,3) (고,5,0,6,6) (-,2,0,0,6) ...
```

## 렌더(검증용, DiffSinger 레포에서)

```
cd ~/Desktop/DiffSinger
PYTHONPATH=. conda run -n dsp python pansori/make_ds.py from-score <scores/train/xxx.txt> --spk <창자> --out /tmp/xxx.ds
# 이후 pansori/examples/run_examples.sh의 4_full 사다리처럼 variance → acoustic
```

## sliding window (`window_stride`)

`window_stride: k`(기본 0)이면 균등 분할 청크마다 k마디씩 민 같은 길이의 겹치는 창을 `aug: true` 청크로 더한다. 창은 연속 마디 묶음을 넘지 않는다.
split은 aug 창을 빼고 계산하므로 v1과 같고, `serialize`는 aug 창을 train에만 쓴다(val·test는 v1과 동일). 예: `tools/beatgrid/config_v2_sw.yaml` → `beatgrid_v2_sw/`.
