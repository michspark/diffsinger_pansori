# remitok — 손 박 라벨 + SOFA + ROSVOT → REMI식 판소리 토큰

PansoriBeatLabeler `labels/corpus`의 `done` 박 구간을 박 시계로 삼아, SOFA 음절 구간(`aligned_sofa/*.TextGrid`의 words 층)과
ROSVOT 음표(`notes.jsonl`, 없으면 `rosvot_midi/*_vocal.mid`에서 같은 규칙으로 자름)를 묶고, 박당 12칸 격자에 양자화한 뒤
규칙으로 대목·프레이즈·샘플 경계를 자른다. `tools/beatgrid`(MFA 기반 튜플)와는 별개 산출물이며 beatgrid 코드는 건드리지 않고
`BeatClock`·`splits`·`jangdan`만 가져다 쓴다.

```
python -m tools.remitok build [--limit N]            # → Pansori_Data/l2m/remitok_v1/ (≈5초)
python -m tools.remitok inspect [--sample <id>]      # 토큰을 줄 단위로
python -m tools.remitok --config tools/remitok/config_tpb6.yaml build   # 박당 6칸판(사용자 예시 형식) → remitok_v1_tpb6/
python -m pytest tools/remitok/tests -q
```
환경: `~/venvs/pansori/bin/python`(numpy, pyyaml). MIDI·TextGrid는 의존성 없이 직접 읽는다.

## 토큰

```
[Cycle=12] [Akjo=계면]                         ← 대목 머리 (config header_fields)
[Phrase]
[Bar] [Tempo=15]                               ← Tempo = 마디 박 간격 중앙값 BPM / 5
[Syl:백] [Beat=7] [Sub=5] [Pitch=67] [Dur=5]
[Beat=7] [Sub=10] [Pitch=66] [Dur=2]           ← [Syl] 없음 = 같은 음절의 다음 음
[AP] [Beat=9] [Sub=3] [Dur=8]                  ← 숨 ([SP] = 쉼)
```
Beat 1–12(1박 = 라벨 `down`), Sub 0..tpb−1, Dur는 tick. `tokens.decode`가 역변환한다(빌드 때 전 샘플 대조).

## 규칙 (값은 config.yaml)

1. **묶기** (`align.py`): 음절 시간 = SOFA 구간. 겹치는 음표를 음절 경계에서 자르고 40 ms 미만 조각은 버림, 조각이 음절을 빈틈없이
   덮게 늘림. 음표가 없으면 250 ms 안의 음높이를 빌림. 50 ms 미만 음절이 2개 이상 연달아 있거나(SOFA가 몰아넣음) 환각 가사면 발화를 버림.
2. **양자화** (`grid.py`): 같은 칸 충돌 시 쉼·시김새 조각은 버리고, 음절 첫 음은 앞 조각 자리를 차지하거나 한 칸 밀림. 연속 쉼은 하나로.
3. **경계** (`boundary.py`): 대목 = 버린 발화·6박 넘는 틈·악조 변화에서 끊음. 프레이즈 = 쉼 ≥ 2박 또는 숨 포함 ≥ 1박.
   4마디 넘는 프레이즈는 가장 긴 내부 쉼에서 자름. 샘플 = 프레이즈를 8마디까지 이어 담음.

## 산출물 (`out_dir`)

`samples.jsonl`(샘플 메타·이벤트·토큰), `passages.jsonl`, `tokens/{train,val,test}.txt`(한 줄 한 샘플), `vocab.json`,
`report.json`(funnel, 끊은 이유, 양자화 qc, tpb별 오차, 분포, split, 누수 점검, 역변환 검사), `report/remitok_report.html`.

split은 `base_splits`(beatgrid_v1)의 곡 배정을 그대로 쓰고 새 곡만 배정한다 → llm_v1 test와 겹치지 않음.

## 범위 밖

- `labels/jbg`(JBG 13곡): 박이 madmom 초안 그대로(`in_progress`)이고 DiffSinger 코퍼스 밖이라 SOFA·ROSVOT 정렬이 없다.
- 가사는 Whisper ASR(SOFA whisper arm). 장단 이름은 `jangdan_labels/`가 비어 전부 null.
