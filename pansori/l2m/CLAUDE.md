# L2M: Mode-aware Lyrics-to-MIDI for Pansori

판소리 사설 → 조(mode)를 인지하는 MIDI(음높이·길이·음절 정렬) 생성 → DiffSinger 입력. 개요는 `README.md`, 설계는 `docs/superpowers/specs/`.

# 프로젝트 구조
- `tools/beatgrid/` : 라벨·정렬 데이터 → 박 격자 청크/튜플 전처리 파이프라인 (`config.yaml`)
- `tools/remitok/` : 손 박 라벨(PansoriBeatLabeler) + SOFA 음절 + ROSVOT 음표 → REMI식 토큰(`[Cycle][Akjo][Phrase][Bar][Syl][Beat][Sub][Pitch][Dur][AP]`), 규칙 기반 프레이즈·샘플 경계 (`config.yaml`)
- `tools/l2mtx/` : 가사→선율 트랜스포머 파이프라인(토큰화·학습·n-gram 기준선·평가·DiffSinger 합성, `config.yaml`, 전체 실행 `bash tools/l2mtx/run_night.sh`; 새 가사 생성은 `compose`, 옮기기는 `bundle`/`unbundle` — `README.md`)
- `tools/l2m_llm/` : Qwen2.5-0.5B 미세조정·제약 디코딩·기준선·평가 (`config.yaml`, 사용법은 `tools/l2m_llm/README.md`)
- `tools/jangdan_labeler/` : 장단 라벨링 웹 도구
- `related_works/` : 관련 논문 요약
- 데이터·산출물은 레포 밖 `~/Desktop/Pansori_Data/l2m/` (`beatgrid_v1/`, `llm_v1/`, `remitok_v1/`, `l2mtx_v1/`). 레포에 넣지 않는다.
- config 경로는 절대경로를 쓰지 않고 `${DIFFSINGER_ROOT}`·`${PANSORI_DATA}`·`${L2M_DATA}` 같은 변수로 적는다(`tools/pathvars.py`). 이 레포는 DiffSinger의 `pansori/l2m/`에도 복사되어 쓰인다.
- 실행은 `python -m tools.<tool> <subcommand> [--config <yaml>]`, 테스트는 `python -m pytest tools/<tool>/tests -q`.

# 실험 규칙
- 하이퍼파라미터는 코드에 하드코딩하지 말고 해당 도구의 `config.yaml`(로더는 `config.py`)로만 관리한다. 새 값은 config 스키마에 추가한다.
- 한 실험에서는 한 가지 변수만 바꾼다. 여러 개를 바꿔야 하면 먼저 사용자에게 확인한다.
- 구조/전처리를 바꿀 때 기존 버전을 지우지 말고 플래그·config 값·레지스트리로 선택 가능하게 유지한다 (예: `--drop`, `format.header_fields`, `beatgrid_v1` → `v2` 새 디렉터리).
- 학습 전에 반드시 작은 배치로 smoke test (1~2 step, shape/loss 확인). l2m_llm은 `python -m tools.l2m_llm smoke`.
- 실험마다 `experiments/LOG.md`에 가설, 변경점, config, 결과, 커밋 해시를 기록한다. (파일이 없으면 만든다.)
- 전처리를 바꿀 때마다 train/val/test 누수를 점검한다 (같은 곡·창작자·청크 중복이 split을 넘지 않는지; `tools/beatgrid/splits.py` 기준).
- 실험 단위로 git 브랜치나 커밋을 분리한다. 커밋·푸시는 사용자가 요청할 때만 한다.

# 데이터 메모
- 박 라벨은 대략 맞으면 충분하다: 박 단위 pulse 레벨과 1박 위치가 중요, ms 정밀도는 아니다.
- 상세는 auto-memory의 `l2m-data-map`, `beat-label-precision` 참고.

# Python 환경
- 새 환경·패키지는 uv (`uv venv`, `uv add` / `uv pip install`). `pip install --user`, 시스템 파이썬 설치, pyenv, 새 conda 환경은 만들지 않는다.
- 기존 `pansori` conda 환경(torch/transformers 등)이 이미 쓰이고 있다. 새로 설치하지 말고, uv로 옮길지는 사용자에게 먼저 묻는다.
