# l2m_llm — 사설 → 박 격자 음표, Qwen2.5-0.5B 전체 미세조정

`tools/beatgrid`가 만든 청크(`Pansori_Data/l2m/beatgrid_v1/tuples/`)로 작은 언어모델을 미세조정하고, 문법으로 묶어 생성하고, 정답·기준선과 비교한다.
계획: `~/.claude/plans/l2m-shimmering-flask.md`. 설명 페이지: 판소리 L2M 파이프라인(artifact).

```
conda activate pansori                       # torch 2.9 / transformers 4.57 / peft / sklearn 있음. 새 설치 없음
python -m tools.l2m_llm prepare              # 토큰 통계 + 경계 검사(잘림 0이어야)
python -m tools.l2m_llm check-grammar        # 조각 토큰화 불변식(전 행 통과해야)
python -m tools.l2m_llm smoke                # 20청크 × 40 step 암기 + 제약 생성 20/20
python -m tools.l2m_llm train --run v1       # runs/v1/best  (약 10분, RTX 4090)
python -m tools.l2m_llm train --run v1_nomode --drop mode mode2     # 조 헤더 없는 ablation
python -m tools.l2m_llm generate --run v1 --system v1_sampled --seed 0 [--greedy] [--swap-mode] [--free]
python -m tools.l2m_llm baselines            # random_same_mode, retrieval
python -m tools.l2m_llm evaluate             # results/results.md, results.json, per_chunk/
python -m tools.l2m_llm inspect --system v1_sampled --chunk <chunk_id>
python -m tools.l2m_llm field-loss --runs v1 v2_sw                     # 필드(음절·음높이·길이·끝)별 val 손실 → results/field_loss_val.json
python -m tools.l2m_llm export-ds --system v1_sampled                 # gen/v1_sampled/scores/test/*.txt (make_ds from-score)
python -m pytest tools/l2m_llm/tests -q      # 오프라인(FakeTokenizer·StubModel)
```

**wandb.** `train.report_to: [wandb]`이면 학습이 `wandb_tail.py` 곁 프로세스를 `train.wandb_python`으로 띄워 `runs/{run}/train_log.jsonl`을 실시간으로 올린다
(프로젝트 `train.wandb_project`, URL은 `runs/{run}/wandb_url.txt`·`summary.json`). pansori 환경의 wandb 0.14.2(`~/.local`)는 현재 서버와 `wandb.init`이 실패하므로
Trainer 내장 콜백 대신 base miniconda의 wandb 0.28을 쓴다. smoke는 올리지 않는다. 다른 데이터로 학습하려면 `--config tools/l2m_llm/config_v1_mb1.yaml`처럼 config를 바꾼다
(`train.val_min_bars`로 val을 고정한 채 train만 늘릴 수 있다). 실험 기록은 `experiments/LOG.md`.

**실험용 config 키(기본은 v1과 같게 꺼짐).** `format.rem_field`: 튜플에 남은 tick 필드 `(syl,deg,oct,pos,rem,dur)`를 넣고 생성 때 강제(출력·평가는 5필드로 되돌림).
`train.dur_loss_weight`: dur 조각 토큰 손실 배수. `train.val_min_bars`: val만 다른 min_bars. 데이터는 `paths.data_dir`로 고르며, sliding window 데이터는
beatgrid `window_stride`(`tools/beatgrid/config_v2_sw.yaml` → `beatgrid_v2_sw/`). 실험별 config와 결과는 `experiments/LOG.md`. 2026-10-20 기준 채택은 `config_v2_sw.yaml`.

출력은 `config.yaml`의 `out_dir`(기본 `Pansori_Data/l2m/llm_v1/`): `runs/`, `gen/{system}/`, `results/`.

## 형식

```
<mode=계면조> <mode2=계면조> <tonic=B3> <tempo=100> <jangdan=중모리> <tpb=12> <ticks=430>⏎
아 이 고 장 군 님⏎
␠(아,10,0,0,4) (이,7,0,4,6) (고,0,0,10,6) (_,R,R,4,2) … (님,1,0,6,22)<|endoftext|>
```
- 손실은 completion(튜플 열 + EOS)에만. `<ticks=N>`은 프롬프트 전용 필드(디스크의 tuples 헤더에는 없음). `runs/*/best/format.json`에 기록되어 생성 시 같은 형식을 쓴다.
- 튜플 `(음절|-|_, 음도 0..11, 옥타브 -1..2, 박내위치 0..11, 길이 tick)`. `pos`는 생성 때 강제(누적 tick % 12).

## 제약 디코딩

Qwen 전토크나이저는 ` (`→한글, 한글→`,`, `,`→숫자, 숫자→무엇, `)`→` (` 경계를 항상 끊는다(실측 1,454/1,454). 그래서 튜플을
조각(` (음절,` · ` (-,` · ` (_,R,R,` · `deg,oct,` · `pos,` · `d)`)으로 쪼개 trie를 만들고, 매 토큰 허용 집합만 남겨 샘플한다.
FSM 규칙: 첫 튜플은 `-` 불가, `_` 뒤 `-` 불가, 남은 음절마다 1 tick을 남길 수 있을 때만 `-`/`_`, 가사를 다 쓰고 Σdur == T면 종료.
→ 생성 결과는 항상 파싱되고, 가사 순서가 맞고, 길이가 정확하다(실측 test 76/76).

## 지표(`results/results.md`)

PD·PD12·DD·IOI·DA·POS = 히스토그램 겹침(1이 최고), MD = DTW 선율 거리(반음/tick, 낮을수록 좋음), 규칙(align_acc, len_exact, rest_at_beat,
melisma_rate), 조(prof_oa, prof_margin, probe_acc: GT train 음도 히스토그램으로 맞춘 로지스틱 분류기, GT test에서의 값이 상한).
시스템: GT · random_same_mode · retrieval · v1_sampled(seed 0) · v1_sampled_s1 · v1_greedy · v1_free(무제약) · v1_swapped(조 바꿈) · v1_nomode.

## 결과 (2026-10-19, test 76청크, QC 없음·2마디 이상)

학습: Qwen2.5-0.5B 전체 미세조정, 1,309 청크, 유효 배치 16, lr 5e-5 cosine. v1 best val loss **0.471**(epoch 4, early stop epoch 6, 8.4분).
조 헤더를 뺀 `v1_nomode`는 0.472로 사실상 같다. 아래는 **seed 3개(0·1·2) 평균 ± seed 간 표준편차**. 기준선은 길이를 보존해 다시 끼운 것(음절 수에 맞춰 자르고 모자라면 끝에 쉼).

| system | PD ↑ | PD12 ↑ | DD ↑ | IOI ↑ | MD ↓ | DA ↑ | POS ↑ | rest_frac (GT 0.14) | tail_frac ↓ | prof_margin | probe_acc ↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GT(상한) | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 0.138 | 0.009 | +0.023 | 0.789 |
| random_same_mode | 0.419 | 0.550 | 0.560 | 0.549 | 2.82 | 0.789 | 0.574 | 0.338 | 0.227 | +0.021 | 0.816 |
| retrieval(길이 보존) | 0.437 | 0.558 | 0.628 | 0.606 | 2.63 | 0.796 | 0.588 | 0.211 | 0.070 | +0.022 | 0.724 |
| **v1** (3 seeds) | 0.412±0.028 | 0.513±0.022 | 0.618±0.007 | 0.598±0.007 | **2.50±0.01** | 0.809±0.011 | 0.598±0.003 | 0.253±0.004 | 0.168±0.023 | +0.012±0.004 | 0.680±0.043 |
| v1_nomode (3 seeds) | 0.423±0.010 | 0.514±0.007 | 0.638±0.011 | 0.613±0.010 | 2.44±0.10 | 0.811±0.008 | 0.583±0.008 | 0.292±0.031 | 0.239±0.036 | +0.013±0.006 | 0.658±0.074 |
| v1_swapped (조 바꿈, seed 0) | 0.372 | 0.487 | 0.616 | 0.596 | 2.50 | 0.806 | 0.606 | 0.244 | — | −0.012 | 0.368 |
| v1_greedy | 0.112 | 0.139 | 0.169 | 0.166 | 2.95 | 0.657 | 0.299 | 0.185 | — | +0.004 | 0.539 |
| v1_free (무제약) | 0.402 | 0.511 | 0.639 | 0.622 | 2.23 | 0.801 | 0.588 | 0.109 | — | +0.005 | 0.566 |

시스템별 전체 표(엄격 부분집합·bootstrap CI 포함)는 `results/results.md`·`results.json`; seed별 행은 `v1_sampled`, `v1_sampled_s1`, `v1_sampled_s2`, `v1_nomode*`.

**읽기.**
1. **모델은 검색 기준선과 비슷하다.** 길이 분포(DD)·시작 간격(IOI)·음절당 음표 수(DA)는 검색 기준선과 seed 오차 안에서 같고, 음높이 분포(PD·PD12)는 조금 뒤진다.
   분명히 앞서는 지표는 **선율 거리(MD) 2.50 vs 2.63**(seed 표준편차 0.01) 하나다. 처음 평가에서 "리듬을 배웠다"고 쓴 것은 기준선을 길이에
   맞춰 늘이고 줄인 탓에 DD·IOI가 깎인 결과였고(검색 원본 그대로는 0.66/0.63), 길이를 보존하자 차이가 사라졌다.
2. **모델은 길이를 다 채우지 못하고 문법이 쉼으로 메운다.** 무제약 생성은 평균 0.82·T에서 끝나고(정확 길이 0/76), 제약 생성에서는 가사가 끝난 뒤
   붙는 꼬리가 전체 tick의 **17%**(`tail_frac`; GT 1%, 검색 7%). 그래서 `rest_frac`이 GT 0.14보다 높은 0.25다. `<ticks=N>` 조건은 따라지지 않는다.
   가장 손에 잡히는 결함이며, dur 토큰만의 손실 추적·"남은 tick" 힌트·끝 토큰 설계가 다음 실험 후보다.
3. **옥타브가 샘플마다 흔들린다(치우침이 아니라 분산).** 청 아래 음표 비율이 seed에 따라 0.58 / 0.41 / 0.39(GT 0.32), nomode는 0.30 / 0.24 / 0.11.
   청크 평균 음고가 ±3반음을 벗어나는 청크가 seed마다 16~34개. 옥타브 필드가 청크 단위로 통째로 뒤집히는 것이라, 고치려면 옥타브 사전·후처리보다
   생성 중 음역 고정(첫 음 옥타브 제약, 또는 옥타브를 헤더 조건으로)이 맞다.
4. **조 헤더는 무시된다.** 헤더를 반대 조로 바꿔도 출력이 거의 안 변하고(PD12 원본↔바꿈 0.645 > 같은 조 seed 간 0.526), probe가 요청 조를 맞히는
   비율이 0.68 → 바꾸면 0.37(원래 조를 그대로 냄). 조 헤더 없는 모델과 모든 지표가 seed 오차 안이다. **설계 노트 §2 사실 1("라벨 토큰 하나로는 조성이
   제어되지 않는다")이 우리 데이터에서도 재현됐다.** 다음 단계(조 프로파일 보상 DPO, 또는 조별 분리 학습)가 필요하다.
5. **제약 디코딩은 필요하다.** 무제약 생성은 가사 정렬 75%, 길이 정확 0%. 제약을 걸면 76/76. greedy는 반복에 빠져 샘플링(top-p 0.95)을 써야 한다.
6. 조 probe의 상한은 GT에서 0.789. 무작위 기준선이 0.816으로 더 높은 것은 "같은 조의 진짜 음악"을 통째로 가져오기 때문이며, 생성 모델끼리는 v1 vs v1_nomode로 비교한다.
7. seed 간 표준편차가 PD 0.03, probe_acc 0.04~0.07이므로 이보다 작은 차이는 읽지 않는다.

**다음.** (a) 길이 미달 진단: dur 필드별 손실, 남은 tick 힌트; (b) 옥타브 분산: 음역 제약 디코딩 또는 옥타브 헤더; (c) 조 조건 강화: 조 프로파일·구절 끝 음·음역 규칙 보상으로 DPO(Meng 2026) 또는 조별 LoRA;
(d) 악보 렌더 청취(`gen/v1_sampled/scores/test/`).
