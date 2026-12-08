# 장단 구간 레이블러 설계

날짜: 2026-10-09 (2026-10-15 파일명 장단 초안·기타 추가) · 상태: 구현됨

## 목적

`Pansori_Data/Audio`의 판소리 394곡(총 45.8시간, 중앙값 6분, 최장 30분, 44.1kHz 스테레오 PCM16)을
브라우저에서 들으며 **장단 종류 구간**을 마킹한다. 결과는 L2M 설계 노트(2026-10-08) #6의
"대목별 장단 표"의 원천 데이터가 된다. 박·각 위치는 마킹하지 않는다.

사용자는 1명, 이 머신의 localhost에서만 쓴다.

## 범위 밖

로그인, 다중 사용자/동시 편집, 박·각 마킹, CSV 내보내기.

## 구조

```
L2M/tools/jangdan_labeler/
  server.py        FastAPI 앱 (API + 정적 페이지 + 오디오 스트리밍)
  store.py         라벨 읽기/쓰기, 분할 검증, labels_2.json 아니리 초안, peaks 계산·캐시
  config.yaml      경로, 장단 목록(키 매핑, 색)
  static/index.html  UI (wavesurfer.js 7, CDN 고정 버전)
  tests/test_store.py
```

실행: `conda run -n pansori --no-capture-output python -m uvicorn tools.jangdan_labeler.server:app --port 8770` (L2M 루트).
`pansori` 환경에 fastapi 0.121 / uvicorn 0.38 / soundfile 0.13이 이미 있다. 추가 설치 없음.

## 설정 (`config.yaml`)

- `audio_dir`: `/home/sangheon/Desktop/Pansori_Data/Audio` (보컬 분리본. 곡 목록·라벨 파일 이름의 기준)
- `original_dir`: `/home/sangheon/Desktop/Pansori_Data/Audio_Original` (분리 전 원본, 북 포함. 앞 8자리 hex로 짝짓고 길이가 같아 구간을 그대로 쓴다)
- `label_dir`: `/home/sangheon/Desktop/Pansori_Data/jangdan_labels`
- `peaks_dir`: `/home/sangheon/Desktop/Pansori_Data/jangdan_labels/.peaks`
- `ref_json`: `/home/sangheon/Desktop/Pansori_Data/labels_2.json` (Label Studio 조/아니리 구간, 참고용)
- `jangdan`: 순서대로 키 매핑

| 키 | 장단 |
|---|---|
| 1 | 진양 |
| 2 | 중모리 |
| 3 | 중중모리 |
| 4 | 자진모리 |
| 5 | 휘모리 |
| 6 | 엇모리 |
| 7 | 엇중모리 |
| 8 | 단중모리 |
| 9 | 세마치 |
| 0 | 아니리 |
| = | 기타 (목록에 없는 장단. 이름은 메모에) |
| - | 미정 |

## 데이터 모델

곡 전체 `[0, duration]`을 빈틈·겹침 없는 연속 구간으로 **분할**한다. 각 구간에 장단 하나.

`jangdan_labels/{stem}.json`:

```json
{
  "stem": "...",
  "duration": 360.464,
  "status": "in_progress",
  "spans": [{"start": 0.0, "end": 20.614, "jangdan": "아니리"},
            {"start": 20.614, "end": 360.464, "jangdan": "미정"}],
  "note": "",
  "updated_at": "2026-10-09T12:00:00"
}
```

- `stem`은 확장자 뺀 파일명, NFC 정규화.
- 시간은 초, 소수 셋째 자리(ms)로 반올림.
- `status`: `none`(파일 없음, 목록 표시용) | `in_progress` | `done`.

**분할 불변식** (서버가 저장 시 검증, 위반 시 400):
1. spans 1개 이상, `spans[0].start == 0`, `spans[-1].end == duration`
2. 모든 i에서 `spans[i].end == spans[i+1].start` (ms 반올림 후 비교)
3. 모든 구간 `end > start`
4. `jangdan`은 설정 목록에 있는 이름

**초안:** 라벨 파일이 없는 곡을 열면 곡 전체를 한 구간으로 둔다. 장단은 파일명 장단(아래)이 있으면
그것, 없으면 "미정"이다. `labels_2.json`에 해당 곡의 아니리 구간이 있으면, 그 구간들을 "아니리"로
잘라 넣는다. 초안은 사람이 처음 저장하기 전까지 파일로 쓰지 않는다. 파일명 장단 초안도 자동 확정하지
않는다. 사람이 들어서 중간에 장단이 바뀌는지 확인한 뒤 완료로 바꾼다.

**파일명 장단:** stem을 `_`로 나눈 마지막 토큰이 `config.yaml`의 `filename_jangdan` 매핑에 있으면
그 장단을 쓴다(중머리→중모리, 진양조→진양, 잦은머리→자진모리, 자진중모리·늦은중머리·느린중중머리→기타 등).
실측 135곡이 매칭된다. 이름 중간의 표기(`…이진양`)는 쓰지 않는다. 서버는 시작할 때 매핑 값이 장단 목록에
있는지 확인한다.

labels_2의 `창조`는 계면조·우조와 같은 조(調) 축의 라벨이다. 장단 라벨이 아니므로 초안에 쓰지 않는다.

**곡 매칭:** 파일명 앞 8자리 hex(`stem.split("-")[0].lower()`, beat_labeler의 `track_key`와 동일)로
`labels_2.json`의 `file_upload`와 맞춘다. 실측 390/394곡 일치, 키 중복 없음. 전체 파일명으로 비교하면
일부만 맞는데, wav 이름 끝에 장단이 나중에 붙었기 때문이다(`..._자진모리`, `..._중머리` 등).

## API

| 메서드 | 경로 | 내용 |
|---|---|---|
| GET | `/` | `index.html` |
| GET | `/api/config` | 장단 목록(이름, 키, 색) |
| GET | `/api/tracks` | `[{stem, duration, status, n_spans}]` 전체 곡 목록 |
| GET | `/api/tracks/{stem}` | `{stem, duration, label(저장본 또는 초안), is_draft, ref: [{start,end,label}]}` |
| GET | `/api/peaks/{stem}?src=` | `{duration, peaks: [float...]}` — 최대 절댓값, 초당 50개, 모노 |
| GET | `/audio/{stem}?src=` | wav, Range(206) 지원. `src=vocal`(기본, 분리본) \| `original`(원본). UI 기본은 원본, `V`로 전환 |
| PUT | `/api/tracks/{stem}` | `{status, spans, note}` 검증 후 저장 |

- duration은 `soundfile.info`의 `frames / samplerate`를 ms 단위로 **내림**(재생 불가 위치 방지).
- peaks는 처음 요청 때 블록 단위로 읽어 계산하고 `peaks_dir/{stem}.json`에 캐시한다.
- 저장은 tmp 파일에 쓰고 rename, 기존 파일은 `.bak` 한 벌로 보존. 쓰기는 lock으로 직렬화.
- 모르는 stem은 404. stem은 오디오 목록에 있는 것만 받는다(경로 조작 방지).

## UI

- **왼쪽 목록:** 검색창(창자/곡명 부분일치), 상태 필터, 곡마다 상태 점(미착수/진행중/완료)과 길이.
- **오른쪽:**
  - 파형(wavesurfer, 서버 peaks + `<audio>` 스트리밍. 브라우저 전체 디코딩 없음), 타임라인, 줌 슬라이더
  - 장단 구간을 색 region으로 겹쳐 표시하고, 구간 위에 장단 이름
  - 아래에 참고 레인: `labels_2.json`의 조/아니리 구간(읽기 전용)
  - 현재 위치·현재 구간 장단·저장 상태 표시, 메모 입력란
- **조작:**

| 입력 | 동작 |
|---|---|
| Space | 재생/정지 |
| ←/→ | 2초 이동 (Shift: 10초) |
| S | 재생 위치에서 구간 나누기 (양쪽 같은 장단) |
| 1–9, 0, - | 재생 위치가 속한 구간에 장단 지정 |
| 경계 드래그 | 경계 이동 (이웃 구간 안에서만) |
| Backspace | 재생 위치에서 가장 가까운 경계 삭제 → 두 구간 병합(왼쪽 장단 유지) |
| 파형 클릭 | 그 위치로 이동 |
| Ctrl+Z | 되돌리기 (편집 이력 스택) |
| D | 완료/진행중 토글 |
| [ / ] | 이전/다음 곡 |

- 편집 후 1초 디바운스로 자동 저장. 실패하면 화면에 빨갛게 표시하고, 저장 안 된 상태로 곡을 이동하면 경고.
- 0.2초보다 짧은 구간은 만들지 않는다(나누기/드래그에서 막음).

## 테스트

- `tests/test_store.py` (pytest):
  - 분할 검증: 정상, 시작≠0, 끝≠duration, 빈틈, 겹침, 길이 0, 모르는 장단
  - 아니리 초안: labels_2.json 형식의 가짜 데이터로 분할 결과 확인, 곡 범위 밖 구간 잘라내기
  - 저장/읽기 왕복, `.bak` 생성
  - peaks 길이와 범위(임시 wav 생성)
- 수동: 서버를 띄우고 브라우저에서 30분짜리 곡 열기, 나누기/지정/드래그/삭제/되돌리기/자동 저장, 새로고침 후 유지 확인.

## 다음 단계와의 연결

이 라벨은 madmom 박 예측(`Pansori_Data/beat_pred/`, 387곡, `labels_2.json`의 창 구간마다 실행)을
장단 구간으로 나눠 박·각을 복원하는 후처리에 쓰인다. `beat_pred`의 stem은 wav 이름이 바뀌기 전 것이라
133곡이 전체 파일명으로 맞지 않는다. 그래서 두 데이터는 `track_key`로 잇는다. `기타`와 `미정` 구간은
후처리에서 건너뛴다.
