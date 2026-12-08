# 실험 로그

실험마다 가설, 변경점, config, 결과, 커밋 해시를 기록한다. 상세는 같은 폴더의 스냅샷 문서.

## 2026-10-20 — v1 기준선 정리 (실험은 2026-10-19 수행)
상세: [2026-10-20_v1_snapshot.md](2026-10-20_v1_snapshot.md)

- **가설**: 조 헤더를 붙인 사설 → 박 격자 튜플로 Qwen2.5-0.5B를 미세조정하면 조를 따르는 선율을 만든다. ablation `v1_nomode`(조 헤더 제거)와 비교해 조 헤더의 효과를 본다.
- **변경점**: 첫 버전. `v1_nomode`는 `--drop mode mode2` 한 가지만 바꿈.
- **config**: 데이터 `beatgrid_v1` (qc none, min_bars 2; train/val/test 1309/69/76 청크, 곡 단위 split). 학습 유효 배치 16, lr 5e-5 cosine, warmup 0.05, epochs 12 + early stop 4, bf16, seed 0. 디코딩 top-p 0.95, T 1.0.
- **결과**: best val loss v1 0.4714 / v1_nomode 0.4717 (둘 다 epoch 4). MD 2.50 (검색 기준선 2.63) 외에는 검색 기준선과 비슷. 꼬리 쉼 17%, 옥타브 seed 분산 큼, **조 헤더 무시**(swap 시 출력 거의 동일, probe 0.68 → 0.37).
- **커밋**: 전처리 `d8d6633`, 학습 `df07ea9`, 평가 최종 `e170225`.
- **산출물**: `~/Desktop/Pansori_Data/l2m/{beatgrid_v1,llm_v1}/`

## 2026-10-20 — v1_mb1: 1마디 청크를 train에 추가 (데이터 +50%)

- **가설**: 데이터가 병목이면, 버려 둔 1마디 청크 651개(같은 빌드, 같은 곡 split)를 train에 넣는 것만으로 val loss와 test 지표가 좋아진다.
- **변경점**: train 데이터 하나. `beatgrid_v1_mb1/`(chunks·splits는 v1 심볼릭 링크, tuples만 `min_bars 1`로 재직렬화) → train 1309 → 1960 청크(completion 토큰 91.4만 → 107.6만).
  val은 `train.val_min_bars: 2`로 v1과 같은 69청크, test·probe는 `eval.min_bars 2`로 v1과 같은 76청크. 기존 v1 행은 바이트 단위로 동일함을 확인. 누수 없음(uuid가 split 하나에만 속함).
- **config**: `tools/l2m_llm/config_v1_mb1.yaml`(config.yaml과 data_dir·min_bars·val_min_bars만 다름), 직렬화 `tools/beatgrid/config_v1_mb1.yaml` + `python -m tools.beatgrid --config tools/beatgrid/config_v1_mb1.yaml serialize`.
  학습 하이퍼파라미터·seed 0·디코딩은 v1과 같다. 단 `eval_steps 41`·patience 4가 step 단위라, epoch당 step이 82 → 123으로 늘면서 조기 종료 창이 2 epoch → 1.33 epoch로 줄었다(교란 요인).
- **결과**: best val loss **0.4744**(step 287, epoch 2.33; v1 0.4714 step 328, epoch 4). 6.8분, step 451에서 조기 종료. test 생성 76/76 × 3 seed 전부 parse·align·len 통과.

  | system | PD | PD12 | DD | IOI | MD ↓ | DA | POS | rest_frac | tail_frac | melisma_rate | probe_acc |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | GT | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 0.138 | 0.009 | 0.366 | 0.789 |
  | retrieval | 0.437 | 0.558 | 0.628 | 0.606 | 2.634 | 0.796 | 0.588 | 0.211 | 0.070 | 0.383 | 0.724 |
  | v1 (3 seeds) | 0.412±0.028 | 0.513±0.022 | 0.618±0.007 | 0.598±0.007 | 2.496±0.007 | 0.809±0.011 | 0.598±0.003 | 0.253±0.004 | 0.168±0.023 | 0.385±0.017 | 0.680±0.043 |
  | v1_mb1 (3 seeds) | 0.381±0.066 | 0.499±0.048 | 0.597±0.010 | 0.577±0.008 | 2.792±0.303 | 0.814±0.006 | 0.591±0.012 | 0.274±0.052 | 0.137±0.035 | 0.272±0.009 | 0.605±0.021 |

  **읽기.** 개선 없음. val loss는 같고(차이 0.003), test는 DD·IOI가 조금 떨어지고 MD는 seed 1에서 3.21로 튀었다. 원인 두 가지:
  (1) 멜리스마 비율이 0.385 → 0.272(GT 0.366)로 줄었다. 추가한 1마디 청크의 멜리스마 비율은 0.338로 기존 0.343과 같으므로 데이터 분포 탓이 아니다.
  (2) 옥타브 표류 방향이 뒤집혔다. 청크 평균 음고 − GT가 v1은 −2.7/−0.7/−0.6, v1_mb1은 +1.1/+4.6/+2.5 반음(1마디 청크는 오히려 음고가 낮다).
  둘 다 학습 런 하나(seed 0)의 분산과 더 이른 조기 종료 시점으로 보이며, 학습 seed를 반복하지 않았으므로 분리할 수 없다.
  결론: **데이터를 50% 늘려도 같은 분포에서는 val loss가 안 움직인다** → 병목은 양보다 조건 신호(조·길이)이며, 다음은 증강보다 길이 힌트·조 보상 쪽이 맞다.
- **커밋**: 미커밋(HEAD `5ce8208` + 작업트리: config 키 `val_min_bars`·`report_to`·`wandb_project`·`wandb_python`, `wandb_tail.py`).
- **wandb**: https://wandb.ai/michpark-georgia-institute-of-technology/l2m_llm/runs/w7txekgr (v1·v1_nomode 학습 로그도 같은 프로젝트에 소급 업로드, run summary에 `test/*` 3-seed 평균)
- **산출물**: `~/Desktop/Pansori_Data/l2m/beatgrid_v1_mb1/`, `llm_v1/runs/v1_mb1/`, `llm_v1/gen/v1_mb1_sampled{,_s1,_s2}/`, `llm_v1/results/`(전 시스템 재평가, 기존 시스템 수치 불변)

## 2026-10-20 — 2번 sliding window, 3번 남은 tick 필드·dur 손실 가중 (단독 3개 + 합본 1개 + 학습 seed 반복)

- **가설**: (2) 마디를 1개씩 민 겹치는 창으로 train을 늘리면 일반화가 좋아진다. (3a) 튜플마다 남은 tick을 주면 모델이 길이를 채운다(꼬리 쉼 감소).
  (3b) dur 토큰 손실을 3배로 하면 길이 선택이 정확해진다.
- **변경점**: 사용자가 "2번과 3번을 동시에" 요청 → 한 변수 규칙을 지키려고 단독 run 3개(`v2_sw`, `v1_rem`, `v1_durw`)와 합본 `v2_all`을 함께 돌렸다.
  - `v2_sw`: `beatgrid_v2_sw`(beatgrid `window_stride: 1`). 균등 분할 청크마다 1·2·3마디 민 같은 길이 창을 train에만 추가 → 1309 → 2242 청크(+933, 4마디 495·3마디 438).
    split·val·test·기존 1309 청크는 v1과 내용이 같음을 확인(split은 aug 창을 빼고 계산). 창은 연속 마디 묶음을 넘지 않아 기대(3배)보다 적다.
  - `v1_rem`: `format.rem_field: true` → 튜플 `(syl,deg,oct,pos,rem,dur)`, rem = T − 누적, 생성 때 pos처럼 강제. completion이 ~34% 길어져 `max_len` 2560 → 3072(잘림 0 유지용).
  - `v1_durw`: `train.dur_loss_weight: 3.0`. dur 조각 토큰 손실만 3배, 다른 토큰 기울기는 v1과 같음(합 / num_items_in_batch). eval loss는 가중 안 함.
  - `v2_all`: 셋 다.
  - 반복: `v1_tseed1`, `v2_sw_tseed1`(학습 seed 1, 나머지 동일)로 학습 run 간 분산 확인.
- **config**: `tools/l2m_llm/config_{v2_sw,v1_rem,v1_durw,v2_all,v1_tseed1,v2_sw_tseed1}.yaml`, `tools/beatgrid/config_v2_sw.yaml`. 실행 `llm_v1/runs/pipeline_v2.sh`, `pipeline_tseed1.sh`.
- **결과 1 — teacher forcing 손실은 아무것도 안 움직였다.** val best loss v1 0.4714 · v2_sw 0.4726 · v1_durw 0.4734 · (rem 형식) v1_rem 0.3508 · v2_all 0.3515.
  형식이 달라 평균 손실은 비교가 안 되므로 필드별로 나눴다(`python -m tools.l2m_llm field-loss`, `results/field_loss_val_6runs.json`):

  | run | open(음절 선택) | degoct(음높이) | dur(길이) | 청크당 내용 손실 합 |
  |---|---|---|---|---|
  | v1 | 0.285 | 0.522 | 1.071 | 330.7 |
  | v1_tseed1 | 0.284 | 0.526 | 1.074 | 332.1 |
  | v2_sw | 0.290 | 0.521 | 1.070 | 331.5 |
  | v1_durw | 0.288 | 0.525 | 1.068 | 331.4 |
  | v1_rem | 0.288 | 0.524 | 1.062 | 329.8 |
  | v2_all | 0.286 | 0.525 | 1.061 | 329.4 |

  dur 손실은 3배 가중(1.068)이나 남은 tick 힌트(1.062)로도 사실상 그대로다. 모델은 남은 tick을 보고도 길이를 그에 맞춰 고르지 않는다.
- **결과 2 — 생성(test 76청크, 생성 seed 3개 평균 ± 표준편차)**:

  | system | PD | PD12 | DD | IOI | MD ↓ | rest_frac (GT 0.138) | tail_frac ↓ | melisma (GT 0.366) | probe_acc |
  |---|---|---|---|---|---|---|---|---|---|
  | retrieval | 0.437 | 0.558 | 0.628 | 0.606 | 2.634 | 0.211 | 0.070 | 0.383 | 0.724 |
  | v1 (학습 seed 0) | 0.412±0.028 | 0.513±0.022 | 0.618±0.007 | 0.598±0.007 | 2.496±0.007 | 0.253±0.004 | 0.168±0.023 | 0.385±0.017 | 0.680±0.043 |
  | v1 (학습 seed 1) | 0.436±0.011 | 0.546±0.015 | 0.625±0.011 | 0.601±0.014 | 2.489±0.040 | 0.260±0.007 | 0.169±0.013 | 0.353±0.015 | 0.711±0.028 |
  | **v2_sw (학습 seed 0)** | 0.448±0.013 | 0.533±0.014 | 0.643±0.006 | 0.616±0.005 | 2.534±0.009 | 0.183±0.006 | 0.090±0.008 | 0.435±0.005 | 0.684±0.047 |
  | **v2_sw (학습 seed 1)** | 0.456±0.010 | 0.541±0.010 | 0.633±0.006 | 0.615±0.004 | 2.472±0.107 | 0.186±0.009 | 0.097±0.013 | 0.417±0.013 | 0.553±0.057 |
  | v1_rem | 0.409±0.016 | 0.505±0.013 | 0.596±0.007 | 0.579±0.009 | 2.473±0.034 | 0.227±0.008 | 0.147±0.017 | 0.349±0.023 | 0.671±0.019 |
  | v1_durw | 0.354±0.049 | 0.445±0.027 | 0.639±0.001 | 0.614±0.003 | 2.480±0.117 | 0.316±0.007 | 0.250±0.016 | 0.304±0.039 | 0.601±0.035 |
  | v2_all | 0.438±0.029 | 0.537±0.024 | 0.656±0.006 | 0.630±0.002 | 2.477±0.041 | 0.229±0.022 | 0.135±0.028 | 0.372±0.030 | 0.575±0.022 |

  **읽기.**
  1. **sliding window만 효과가 있고, 학습 seed를 바꿔도 재현된다.** 꼬리 쉼 0.17 → 0.09, rest_frac 0.26 → 0.18, DD·IOI +0.015, PD +0.03. PD·DD·IOI·MD에서 처음으로 검색 기준선을 넘었다.
     대가: 멜리스마가 GT보다 많아지고(0.43 vs 0.37 — 음표를 더 써서 시간을 채움), 조 probe는 학습 seed 1에서 0.55로 떨어졌다(seed 0은 0.68). val 손실은 그대로라
     효과는 teacher forcing이 아니라 샘플링 행동에서만 보인다. 추가된 창이 3·4마디뿐이라 긴 청크 비중이 늘어난 것도 함께 바뀐 요인이다.
  2. **남은 tick 필드는 거의 효과 없음.** 꼬리 0.168 → 0.147(생성 seed 분산 안팎), DD·IOI는 오히려 조금 하락. 모델이 rem을 읽지 않는다(dur 손실 불변). 남은 음절 수 같은 두 번째 계수기가 없으면 "남은 tick ÷ 남은 음절"을 스스로 못 하는 것으로 보인다.
  3. **dur 손실 가중은 해롭다.** dur 손실은 안 줄고, 꼬리 0.25·PD 0.35로 v1보다 나쁘다. 버린다.
  4. **합본 v2_all**은 DD 0.656·IOI 0.630으로 리듬 분포가 가장 좋지만, 꼬리(0.135)는 v2_sw 단독보다 나쁘고 probe 0.575로 조 일치가 가장 낮다. dur 가중이 sliding window 효과를 깎은 것으로 보인다.
  5. v1 자체도 학습 seed에 따라 PD 0.41 ↔ 0.44, probe 0.68 ↔ 0.71로 움직인다. 이보다 작은 차이는 읽지 않는다.
- **채택**: `v2_sw`(sliding window)를 새 기준으로. `rem_field`, `dur_loss_weight`는 기본 꺼짐 유지.
- **커밋**: 미커밋(HEAD `5ce8208` + 작업트리).
- **wandb**: v2_sw https://wandb.ai/michpark-georgia-institute-of-technology/l2m_llm/runs/b6044psk · v2_sw_tseed1 …/t7xepfy4 · v1_tseed1 …/adl79uq0 · v1_rem …/vyzzhk2a · v1_durw …/rh7kh1vj · v2_all …/vow210v7 (summary에 `test/*`, `val_field/*`)
- **산출물**: `Pansori_Data/l2m/beatgrid_v2_sw/`, `llm_v1/runs/{v2_sw,v1_rem,v1_durw,v2_all,v1_tseed1,v2_sw_tseed1}/best`(중간 체크포인트는 디스크 부족으로 삭제), `llm_v1/gen/*`, `llm_v1/results/`.

## 2026-12-05 — remitok_v1: 손 박 라벨 + SOFA + ROSVOT → REMI식 토큰 (전처리만, 학습 없음)

- **가설**: MFA 기반 beatgrid 튜플 대신 SOFA 음절 구간 + ROSVOT 음표를 손 박 격자에 올리고, 대목 머리 `[Cycle][Akjo]`·`[Phrase]`·`[Bar][Tempo]`·`[Syl]`·`[Beat][Sub]`·`[Pitch][Dur]`·`[AP]/[SP]`로 쓰면(REMI/CSL-L2M 계열) 박·숨·시김새 구조가 드러난 학습 데이터가 된다.
- **변경점**: 새 도구 `tools/remitok`(beatgrid는 그대로). 입력 박 라벨은 `PansoriBeatLabeler/labels/corpus`의 done 508구간. JBG 13곡은 박이 madmom 초안 그대로이고 SOFA·ROSVOT 정렬이 없어 제외.
- **config**: `tools/remitok/config.yaml`(tpb 12, 프레이즈 쉼 ≥ 2박 / 숨 ≥ 1박, 샘플 ≤ 8마디, 눌린 음절 연속 ≤ 1, 환각 가사 제거, 연속 쉼 병합). 비교판 `config_tpb6.yaml`.
- **결과**: 17.35 h → 구간 안 발화 15.28 h → 묶기 통과 11.92 h → 3,123샘플 12.52 h(쉼 포함), train/val/test 235/12/18곡 2,787/153/183샘플. 어휘 1,481(음절 1,251). 샘플 토큰 중앙값 164, 마디 중앙값 2.
  끊은 이유 상위: SOFA 정렬 없음 1,491발화, 눌린 음절 1,118, 악조 변화 455, 음 없는 음절 439, 환각 가사 119.
  tpb 6 vs 12: 평균 onset 오차 27.1 vs 13.1 ms, 버린 시김새 조각 3,050 vs 580, 토큰 중앙값 158 vs 164 → 12 채택.
  프레이즈 문턱 스윕(쉼/숨 박): 1/0.5 → 중앙값 5음절, 2/1 → 8음절 0.62마디(채택), 2/2 → 11음절 0.92마디.
  누수: 곡이 split을 넘은 것 0, 동일 토큰열 0, 동일 가사열 1(흔한 탄식구), 같은 대목 제목 1(적벽가 새타령, 다른 창자 두 녹음 — beatgrid_v1 split 승계).
  역변환: 3,123샘플 전부 원래 이벤트와 일치(불규칙 마디 2샘플만 onset+길이 불일치).
- **커밋**: 미커밋(브랜치 `remitok`, 기준 `c48639b`).
- **산출물**: `~/Desktop/Pansori_Data/l2m/remitok_v1/`, `remitok_v1_tpb6/`. 리포트 artifact https://claude.ai/artifact/AFY421RN2sbctyTxum45Wg

## 2026-12-07 — l2mtx_v1: 하룻밤 파이프라인 (가사 → 선율, 소형 Transformer, E0–E6)

- **가설**: 4층 3.5M Transformer가 가사(자모 임베딩)만 보고 실제 선율 분포에 n-gram보다 가깝게 다가간다. 가사를 가리면(E2) 손실이 늘고, 박 토큰(v1)을 쓰면 박 위치·속도 제어가 생긴다.
- **변경점**: 새 도구 `tools/l2mtx`(00_check → 01_tokenize → 02_baseline → 03_train → 04_generate → 05_eval → 06_synth → report, `run_night.sh`). 입력은 DiffSinger `melody_data.jsonl`(transcriptions.csv에는 음-음절 묶음이 없어서) + SOFA2 AP + madmom `beat_pred` JSON.
  계획에서 바꾼 점: v1 tick 4/sub(1이면 음표 18%가 사라짐). 박 품질은 곡별 위상 보정 + 귀무 문턱(3/√n, excess ≥ 0.25)으로 판정. E2는 가사를 자리표시자로 가림. 두 번째 음절부터 Sub는 강제. E6(음절 내용 직접 입력)을 추가. top-p 1.0 진단 생성도 함께 함.
- **config**: `tools/l2mtx/config.yaml` (d256, 4층, 4헤드, dropout 0.2, lr 1e-3, batch_tokens 8000, ±5 반음 전조, patience 10; 생성 top-p 0.9 ×3 샘플).
- **데이터**: 25,247발화, 27.25 h, 385곡. 사설 기준 split 22,671/1,281/1,295(291 묶음). test 8-gram이 train에 있는 비율 0.67%. 박 통과 223곡 15.17 h. 역변환 실패 v0·v1 모두 0.
- **결과** (test):
  - A bits/음절: E0 14.75 · E1 13.06 · E2 13.17 · E6 13.07 · E5a(25%) 13.50 · E5b(50%) 13.30 · 박 부분집합에서 E1 11.76 · E3 11.89 · E4(v1, 직접 비교 불가) 10.51. E2−E1 [0.083, 0.14], E0−E1 [1.49, 1.88], E1−E6 [−0.028, 0.008].
  - B 평균 JS: p0.9에서 E1 0.053 > E0 0.016(top-p가 꼬리를 잘라 선율이 밋밋해짐). p1.0에서 E1 0.0053 < E0 0.028, real↔real 기준 0.0027. 박 부분집합 p1.0: E3 0.0130 · E4 0.0107(기준 0.0107).
  - C 복사: 최장 공통 구간 중앙값 5, p90 6, 최대 11(real 4/6/10). 외운 흔적 없음.
  - D 가사 섞기 손실 증가: E1 +0.080, E6 +0.184. 끝음절 늘이기: real 0.21, E1(p1.0) 0.23, E0 0.99.
  - E 제어(E4): DIV3 → ⅓·⅔ 위치 onset 약 20%(real과 비슷). 빠른 Tempo → 박당 음절 3.0 → 1.7(real 2.0 → 1.3), 방향은 맞지만 과함.
  - 합성 120/120 성공(20세트 × real, E0, E1, E1_p1, E4, E4_p1).
- **채택/다음**: 생성 기본값은 top-p 1.0(또는 온도 조정)을 검토. 가사 사용량(E2−E1 0.11 bit)은 작아서 E6식 음절 내용 입력을 키우는 쪽을 다음 실험 후보로.
- **커밋**: 미커밋(브랜치 `remitok`, 기준 `c48639b`).
- **wandb**: https://wandb.ai/michpark-georgia-institute-of-technology/l2m_tx — E1 a55rm0mt · E2 t710p74p · E3 ra30yqpq · E4 o0z7fsmc · E5a acwy8whc · E5b o1bzbclt · E6 oaryl765 (시험 실행 ht4gwi23)
- **산출물**: `~/Desktop/Pansori_Data/l2m/l2mtx_v1/`(report.md, 05_eval/results.json, 06_synth/, page/). 리포트 artifact https://claude.ai/artifact/AmwJ7ywrzLC8PPm6gyWs53
