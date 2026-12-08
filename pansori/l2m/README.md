# L2M: Mode-aware Lyrics-to-MIDI for Pansori

판소리 사설(가사)로부터 조(mode)를 인지하는 MIDI(음높이·길이·음절 정렬)를 생성하고, 이를 DiffSinger 입력으로 사용하는 연구 프로젝트.

- [`related_works/`](related_works/README.md): 관련 논문 40편(Markdown 변환본), 섹션별 요약(`*/SUMMARY.md`), 통합 연도별 흐름

## 가사 → 선율 → 판소리 목소리 (compose)

```sh
python -m tools.l2mtx speakers                                     # 합성 가능한 창자 목록
python -m tools.l2mtx compose --lyrics "춘향이가 그네를 뛰는디" --spk 김소희
python -m tools.l2mtx compose --lyrics-file 사설.txt --spk 박동진 --n 3 --name 사랑가
python -m tools.l2mtx compose --lyrics "사랑 사랑 내 사랑이야" --spk 박동진 --exp E4 --div 3 --bpm 60
```

결과는 `${L2M_DATA}/l2mtx_v1/07_compose/<name>/`:
- `<name>_<k>.txt` 악보
- `<name>_<k>.wav` 소리(44.1 kHz). ffmpeg가 있으면 `.mp3`도 생긴다.
- `compose.json` 사용한 설정과 토큰

GPU가 필요하다. 짧은 가사 하나에 20초 안팎 걸린다. 기본값은 `tools/l2mtx/config.yaml`의 `compose:` 에 있다.
- `exp: E1`
- `top_p: 1.0`
- 창자 평소 음역으로 조옮김

### 순서

1. 가사를 한글 음절로 자른다. 최대 64음절이다.
2. 음절이 DiffSinger 사전에 있는지, 창자가 있는지 확인한다.
3. l2mtx로 선율을 뽑는다. 문법 강제로 음절 수가 맞게 나온다.
4. 창자 음역으로 옮긴다. 모델에는 조성 조건이 없다.
5. DiffSinger로 합성한다: `pansori/make_ds.py` → variance(dur, pitch) → acoustic.

## 경로와 다른 컴퓨터로 옮기기

config의 경로는 모두 변수로 적혀 있다. 환경변수로 주면 그 값이 쓰인다. 정의는 `tools/pathvars.py`에 있다.

| 변수 | 기본값 |
|---|---|
| `DIFFSINGER_ROOT` | 이 코드가 DiffSinger 안(`pansori/l2m`)에 있으면 그 레포, 아니면 `~/Desktop/DiffSinger` |
| `PANSORI_DATA` | `~/Desktop/Pansori_Data` (원자료: Audio, beat_pred, rosvot_midi, …) |
| `L2M_DATA` | `${PANSORI_DATA}/l2m` (L2M 산출물) |
| `L2M_PYTHON` | 지금 파이썬 (DiffSinger 추론용) |
| `WANDB_PYTHON` | `~/miniconda3/bin/python`, 없으면 지금 파이썬 |
| `BEAT_LABELER` | `~/Desktop/PansoriBeatLabeler` |

**생성만 할 때**는 학습 결과물 tar 하나만 옮기면 된다. 약 1 GB이고, DiffSinger ckpt·보코더와 l2mtx 모델이 들어 있다.

```sh
# 학습한 컴퓨터에서
python -m tools.l2mtx bundle --out l2m_compose.tar
# 새 컴퓨터: DiffSinger 레포 clone → 환경 설치(requirements.txt 머리말) → 아래
cd DiffSinger/pansori/l2m
export L2M_DATA=/where/to/keep/l2m        # 선택
python -m tools.l2mtx unbundle l2m_compose.tar
python -m tools.l2mtx compose --lyrics "…" --spk 김소희
```

**다시 학습하거나 토큰을 새로 만들 때**는 원자료가 더 필요하다.
- `${PANSORI_DATA}` 전체
- DiffSinger의 `pansori/data/full/`

환경 설치는 `requirements.txt` 머리말을 따른다 (uv, Python 3.10, torch 2.6 cu124).
