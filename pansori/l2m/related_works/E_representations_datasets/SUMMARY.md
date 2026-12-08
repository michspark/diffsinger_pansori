# E. 기호 음악 표현(Tokenization) 및 가사–음표 데이터셋 요약

이 섹션은 Transformer 계열 모델에 음악을 넣기 위한 **기호(symbolic) 표현/토큰화**가 어떻게 발전했는지, 그리고 **오디오–가사–음표가 시간 정렬된 데이터셋**을 어떻게 대규모로 만들 수 있는지를 다룬다. 토큰화는 MIDI 메시지를 그대로 옮긴 MIDI-like에서, 마디/박 구조와 Tempo·Chord를 명시한 REMI, 같은 사건(event)에 속한 토큰을 한 time step으로 묶어 시퀀스 길이를 절반 이하로 줄인 Compound Word(CP), 그리고 이 방식들을 공통 파라미터로 재현·비교할 수 있게 한 라이브러리 MidiTok 순으로 발전했다. DALI는 karaoke 사용자 주석(시간·음높이·텍스트 triple)을 웹 오디오에 자동 정렬해 만든 가창 데이터셋으로, 음절(note)–단어–행–문단 네 단계의 가사 정렬을 제공한다. 판소리 mode-aware lyrics-to-MIDI 관점에서 핵심 질문은 "4/4 마디와 12평균율 semitone을 전제로 한 이 표현들을 장단·조(mode)·시김새·미분음을 담도록 어떻게 확장할 것인가"이다.

> 참고: `2020_meseguer-brocal_dali-synchronized-audio-lyrics-notes.md`의 YAML 헤더는 TISMIR 2020 논문("Creating DALI, ...")으로 표기되어 있으나, **본문은 ISMIR 2018 학회 버전**("DALI: a large Dataset of synchronized Audio, LyrIcs and notes, automatically created using teacher-student machine learning paradigm", 19th ISMIR, Paris, 2018)이다. 아래 정리는 본문(ISMIR 2018 버전)에 근거하며, TISMIR 확장판에만 있는 내용은 포함하지 않았다.

---

## 연도별 발전 타임라인

| 연도 | 논문 | 학회 | 핵심 기여 | 이전 연구 대비 개선점 |
|---|---|---|---|---|
| (참고) 2018 | MIDI-like (Oore et al., "This time with feeling") — *본 디렉터리 미포함, REMI·CP 논문의 기술에 근거* | Neural Computing and Applications | Note-On / Note-Off / Time-Shift(10–1000ms) / Velocity 토큰으로 MIDI 연주를 직렬화 | (기준선) |
| 2018 (ISMIR 2018; 헤더상 TISMIR 2020) | DALI: Synchronized Audio, Lyrics and Notes (Meseguer-Brocal et al.) | ISMIR 2018 (본문) / TISMIR 2020 (헤더) | karaoke 주석 13,339개 → 웹 오디오 검색 → SVD 기반 NCC 정렬 → teacher-student로 **5,358곡** 오디오–가사–보컬 멜로디 음표 정렬 데이터셋 구축 | 기존 가창 데이터셋은 소규모이거나 비공개 → 대규모·공개·4단계 가사 granularity(note/word/line/paragraph) 제공 |
| 2020 (arXiv 2020.02) | Pop Music Transformer / REMI (Huang & Yang) | ACM Multimedia 2020 | Note-Off→**Note Duration**, Time-Shift→**Bar + Position(16)**, **Tempo**(30–209 BPM), **Chord**(60종) 토큰 도입 | 박·마디 구조를 명시해 리듬 안정성 향상(Beat/Downbeat STD 감소, downbeat salience 증가), 청취 평가에서 Music Transformer 계열 baseline 대비 선호 |
| 2021 (arXiv 2021.01) | Compound Word Transformer (Hsiao et al.) | AAAI 2021 | REMI 토큰을 note/metric family 단위의 **compound word**로 묶고 token type별 embedding·출력 head·sampling 정책 사용, linear Transformer로 full-song(최대 10K 토큰) 학습 | 시퀀스 길이 약 절반 이하, 동일 loss(0.27) 도달까지 REMI+XL 7일 vs CP 0.6일, 추론 수 배 빠름, 품질은 비슷 |
| 2021 | MidiTok (Fradet et al.) | ISMIR 2021 Late-Breaking Demo | MIDI-Like / Structured / REMI / Compound Word / Octuple / MuMIDI를 **공통 파라미터**(pitch_range, nb_velocities, beat_res, additional_tokens)로 구현한 Python 패키지 | 같은 정보·같은 정밀도로 토큰화 방식 공정 비교, 데이터셋별 평균 시퀀스 길이 비교(CP가 절반 이하) |

---

## 논문별 핵심 정리

### 1. DALI: A Large Dataset of Synchronized Audio, Lyrics and Notes, Automatically Created Using Teacher-Student Machine Learning Paradigm (2018, ISMIR 2018 본문 / 헤더상 TISMIR 2020)
파일: `2020_meseguer-brocal_dali-synchronized-audio-lyrics-notes.md`

- **문제 설정 / 동기**
  - 가창 연구는 대규모·고품질 공개 reference 데이터셋이 없어 발전이 더딤. 기존 연구는 소규모 자체 데이터셋을 쓰고, 대규모 데이터([13], Spotify 기반)는 비공개.
  - karaoke 게임 커뮤니티에는 비전문가가 만든 {time, musical-notes, text} 주석 파일이 대량 존재. 그러나 (1) 어떤 **오디오 버전**(studio, radio edit, live, remix 등)에 맞춘 주석인지 알 수 없고, (2) 맞는 오디오를 찾아도 주석이 정확히 맞지 않음(global 문제). 특정 가사 블록의 local 정렬 오류, 오탈자, 음표 오류(local 문제)도 있음.
- **핵심 방법 (수집·정렬 파이프라인, 주석 granularity)**
  - 입력 karaoke 주석 파일 = triple 시퀀스 {시간(start + duration, frame rate 기준), 음표(0 = C3 기준 정수), 텍스트} + offset time(O) + frame rate(Fr) + 곡명·아티스트명. **13,339개** 확보.
  - WASABI 시맨틱 DB에 연결해 곡의 오디오 버전 목록과 텍스트 전용 가사(행·문단)를 얻음. note 기반 주석과 텍스트 가사를 결합해 **notes / words / lines / paragraphs 4단계 granularity** 생성. 장르·언어·아티스트·앨범 커버·뮤직비디오 링크 등 메타데이터도 제공.
  - YouTube에서 오디오 후보 자동 검색(youtube-dl).
  - "annotation을 audio로"(가사 동기화, score alignment, Melodia 멜로디 추출 후 정렬)는 실패 → "**audio를 annotation 공간으로**": 오디오는 Singing Voice Detection(SVD) 확률 p̂(t)∈[0,1], 주석은 annotation voice sequence avs(t)∈{0,1}(보컬 음표가 있으면 1).
  - SVD: Schlüter & Grill 계열 ConvNet. 80 log-Mel band × 115 frame 패치, 패치 중앙 프레임의 가창 확률 출력. binary cross-entropy, ADAMAX, mini-batch 128, 10 epochs.
  - 정렬: p̂(t)와 avs(t)의 **normalized cross-correlation(NCC)**로 offset 보정 ô를 구함. frame rate는 원래 Fr 주변(α = Fr × 0.05)을 brute-force로 탐색해 f̂r 결정(주석 구조를 보존하는 전역 상수 warp). **NCC ≥ T_corr = 0.8**이면 매칭으로 채택하고, 여러 후보가 넘으면 최댓값만 남김. DTW는 local warp가 주석의 전역 구조를 깨고 점수가 정규화되지 않아 사용하지 않음.
  - **Teacher-student**: 정답 라벨 데이터(Jamendo, MedleyDB, 둘을 합친 J+M)로 teacher SVD 학습 → 오디오 후보 선택·정렬 → 선택된 쌍으로 student SVD 학습. student 타깃은 정렬된 avs(옵션 b)만 사용. teacher 예측 p̂(a)나 일치 프레임만 쓰는 방식(c)은 탐색하지 않음. 반복은 1회.
  - (NCC 정의식, f̂r 탐색식, Figure 1–3은 변환 과정에서 누락되어 텍스트로 확인 불가.)
- **데이터셋 / 규모**
  - 최종 DALI: **5,358곡**. 전곡 길이 오디오 + 시간 정렬 가사(4단계) + 보컬 멜로디 시간 정렬 음표. 본문 기준 버전 1.0.
  - teacher별 선택 학습셋: J+M 2,440곡, Jamendo 2,673곡, MedleyDB 1,596곡. MedleyDB teacher가 고른 곡의 89.8%는 J+M 또는 Jamendo teacher의 선택에도 포함, Jamendo teacher 선택 곡의 91.4%는 J+M teacher 선택에도 포함.
  - baseline SVD 학습 데이터는 약 100곡, teacher-student 학습셋은 약 2,000곡 규모.
- **주요 결과** (SVD frame accuracy, J_test 16곡 / M_test 36곡)
  - Teacher J_train(61곡): 87% / 82%. Student(Teacher J_train, 2,673곡): 82% / 82%.
  - Teacher M_train(98곡): 76% / 85%. Student(Teacher M_train, 1,596곡): 80% / 84%.
  - Teacher J+M_train(159곡): 82% / 82%. **Student(Teacher J+M_train, 2,440곡): 86% / 87%**(본문은 평균 86.5%로 기술). 이 student로 최종 5,358곡을 선정.
  - teacher는 cross-dataset에서 성능이 떨어지고(J→M 87→82%, M→J 85→76%), student가 일반화가 더 좋음. 결론은 "불완전하지만 큰 데이터가 작고 완벽한 데이터보다 낫다".
  - student를 쓰면 정렬 파라미터(ô, f̂r)가 "거의 완벽"하다고 서술하지만, ground truth가 없어 **정량 측정은 하지 않음**.
- **한계**
  - global 문제만 다루고 local 정렬 오류·오탈자·음표 오류는 미해결(future work).
  - 정렬 품질의 정량 평가가 없고 teacher-student는 1회만 반복.
  - T_corr = 0.8로 엄격해 좋은 쌍도 버려질 수 있음(precision 우선).
  - 음표는 정수 음높이(0 = C3) + 시간뿐 → 미분음·시김새·비브라토 정보 없음. 전역 상수 warp는 템포 변동이 큰 음악에 부적합.
  - J+M 결합 teacher가 개별 teacher보다 나쁜 이유는 "설명되지 않음"으로 남김.
- **판소리 mode-aware L2M → DiffSinger 관점 시사점**
  - DALI의 "{시간, 음표, 텍스트} triple + 4단계 가사 계층"은 lyrics-to-MIDI 학습 데이터의 기본 스키마로 쓸 수 있음. 판소리에서는 **조(mode), 장단, 시김새, 미분음 pitch 곡선** 필드를 더해야 함.
  - 판소리에는 karaoke 같은 대량 비전문가 자원이 없음. 따라서 채보 악보/전문가 주석 + 오디오 정렬로 소규모 고품질 데이터를 만들고, DALI처럼 teacher-student(가창 구간 검출·음표 전사 모델 등)로 점진 확장하는 전략이 현실적.
  - DALI의 전역 offset + 상수 frame rate 정렬은 판소리에 불충분함. 판소리는 템포가 자유롭게 늘고 줄며(특히 진양조) 아니리와 창이 섞임. 따라서 local 정렬(DTW류, 음소 단위 forced alignment)이 필수이고, 이는 DiffSinger의 음소 경계(ph_dur) 확보와 직결.
  - 판별 과제(SVD)에서 "불완전하지만 큰 데이터"가 유효했다는 점은 사전학습(대중가요/DALI) → 판소리 미세조정의 근거로 참고할 수 있음. 단, 생성 과제로의 일반화는 이 논문이 보이지 않음.

### 2. Pop Music Transformer: Beat-based Modeling and Generation of Expressive Pop Piano Compositions (2020, ACM Multimedia 2020)
파일: `2020_huang_pop-music-transformer-remi.md`

- **문제 설정 / 동기**
  - 기존 Transformer 음악 생성(Music Transformer 등)은 대부분 MIDI-like(Note-On, Note-Off, Time-Shift, Velocity)를 사용 → 박·마디 구조가 암묵적이라 모델이 스스로 복원해야 함. Pop처럼 일정한 박이 중요한 장르에서 **마디선이 흔들리고 리듬이 불안정**.
  - MIDI-like에서는 Note-On과 대응 Note-Off 사이에 평균 21.7±15.3개 이벤트가 끼어 짝 학습이 어렵고, Time-Shift 오차가 추론 시 누적됨.
- **핵심 방법 (토큰 어휘/이벤트 타입)**
  - **REMI (REvamped MIDI-derived events)**
    - Note-On(0–127, 128종), Note Velocity(32단계), **Note Duration**(32분음표 배수, 1–64). 한 음 = [Velocity, Note-On, Duration] 3연속 토큰.
    - **Bar**(1종) + **Position**(한 마디를 Q=16 구간으로, 1–16): Time-Shift 대신 명시적 박 격자.
    - **Tempo**: 매 박마다 Tempo Class(low/mid/high) + Tempo Value로 30–209 BPM 표현 → 국소 템포 변화(rubato).
    - **Chord**: 12 root × 5 quality(major, minor, diminished, augmented, dominant) = 60종. Tempo/Chord 앞에는 Position이 옴.
  - 데이터 준비에 MIR 기법 결합: 오디오 → "Onsets and Frames" 피아노 전사 → madmom RNN beat/downbeat tracking(Bar·Tempo 생성, 박 사이 tick 선형 보간, 16분음표 격자 양자화) → 규칙 기반 chord 인식(chroma + 2박/4박 sliding window + interval 점수표).
  - Backbone: Transformer-XL, 12 layers, 8 heads, segment/recurrence 길이 512, 약 41M 파라미터. V100, batch 16으로 약 9시간 학습.
  - 제어: 특정 토큰의 출력 확률을 masking해 Chord/Tempo Class 강제(F:minor 금지, Tempo Class high 강제 등).
- **데이터셋 / 규모**
  - 인터넷에서 수집한 Pop 피아노 커버 오디오 **775곡, 약 48시간**(일본 애니, 한국 대중가요, 서양 팝). 모두 4/4, Q=16. 저작권 문제로 오디오 대신 전사 MIDI와 REMI 시퀀스를 공개할 계획.
  - 주관 평가 프롬프트용으로 학습셋과 겹치지 않는 100곡 추가.
- **주요 결과**
  - 객관 평가: 모델별 1,000개 시퀀스 × 4,096 이벤트 생성 → 오디오 렌더링 → beat/downbeat tracker. 학습 데이터 값에 가까울수록 좋음. 수치는 Beat STD / Downbeat STD / Downbeat salience 순.
    - 학습 데이터: 0.0607 / 0.2163 / 0.2055.
    - Baseline 1 (MIDI-like, Note-Off + Time-Shift 10–1000ms): 0.0968 / 0.3561 / 0.1033.
    - Baseline 2 (Duration + Time-Shift ms): 0.0394 / 0.1372 / 0.1651.
    - Baseline 3 (Duration + Time-Shift 16분음표 배수): 0.0396 / 0.1383 / 0.1702.
    - REMI (Tempo+Chord): 0.0386 / 0.1376 / 0.2279.
    - REMI (Tempo만): 0.0363 / 0.1265 / 0.1936.
    - REMI (Chord만): 0.0292 / 0.0932 / 0.1742.
    - REMI (둘 다 없음): 0.0199 / 0.0595 / 0.1880.
    - 해석: Note Duration이 리듬을 안정시킴. Position & Bar 덕분에 downbeat salience가 모든 baseline보다 높음. Tempo가 없는 REMI는 STD가 학습 데이터보다 훨씬 낮음(너무 경직) → **Tempo가 표현적 리듬 자유도에 중요**.
  - 학습 곡선: Baseline 1은 Time-Shift 학습이 가장 어렵고, Note-Off loss가 Note-On보다 높음(짝으로 인식하지 못함). REMI의 Position은 쉽게 학습됨.
  - 주관 평가(76명, 이 중 51명 'pros'; 4마디 프롬프트 이어 생성; 3점 척도)
    - 전체 평균: Baseline 1 1.73, Baseline 3 1.98, **REMI 2.28**. pros 1.77/2.03/2.20, non-pros 1.66/1.90/2.44.
    - 쌍대 비교(Wilcoxon): REMI vs Baseline 1 103승 49패(p=5.623e-5), REMI vs Baseline 3 92승 60패(p=0.0187), Baseline 3 vs Baseline 1 90승 62패(p=0.0440).
    - 주관 평가의 REMI는 Chord 없는 버전.
- **한계**
  - 4/4 박자만, Q=16 격자 고정. 32분/64분음표 격자를 시도하면 생성이 파편화되어 Transformer-XL 능력 밖으로 판단(triplet, swing, micro-timing 미지원).
  - 피아노 전사 오류(offset·velocity 추정이 onset·pitch보다 부정확)가 Note Duration/Velocity loss를 높임.
  - Chord 인식은 규칙 기반 60종 고정. full-song 장기 구조는 다루지 않음. 가사 조건화는 future work로만 언급.
- **판소리 mode-aware L2M → DiffSinger 관점 시사점**
  - "음악 지식을 토큰으로 명시하면 같은 모델로도 구조가 좋아진다"는 결론은 **조(mode)·장단 토큰**을 넣는 근거가 됨. Chord 토큰이 "기호일 뿐 실제 음은 이후 Note-On이 생성"하듯, Mode 토큰도 음 선택을 조건화하는 기호로 설계할 수 있음.
  - Note-Off 대신 **Duration**을 쓰는 방식은 DiffSinger의 note duration 입력과 직접 대응하며, 짝 불일치 문제도 없앰.
  - Bar/Position은 4/4·16분음표 격자를 전제함 → 판소리에서는 **장단 주기(각/박/소박)**로 다시 정의해야 함. 진양조처럼 매우 느리고 늘어지는 장단에서는 박당 Tempo 토큰이 특히 중요하며, REMI 결과(Tempo가 없으면 리듬이 경직됨)가 이를 뒷받침.
  - 격자를 세밀하게 하면 생성 품질이 나빠졌다는 관찰 → 시김새·미분음 같은 미세 정보는 **시간 격자 세분화가 아니라 별도 속성 토큰이나 연속 곡선**으로 분리해야 한다는 근거.
  - 데이터 파이프라인(오디오 → 전사 → beat tracking → 양자화)은 참고할 수 있으나, 서양 beat tracker를 장단에 그대로 쓰기는 어려울 것으로 보임(논문 외 판단).

### 3. Compound Word Transformer: Learning to Compose Full-Song Music over Dynamic Directed Hypergraphs (2021, AAAI 2021)
파일: `2021_hsiao_compound-word-transformer.md`

- **문제 설정 / 동기**
  - 음악 토큰은 pitch, duration, velocity, position 등 **서로 다른 type**인데, 기존 모델(MIDI-like, REMI)은 자연어 단어처럼 동일하게 취급함.
  - 한 음에 여러 토큰이 필요해 시퀀스가 길어지고, full-song(최대 10K 토큰) 모델링에서 Transformer 계산량이 병목이 됨.
- **핵심 방법 (토큰 어휘/이벤트 타입)**
  - **Compound word(CP)**: REMI 시퀀스에서 하나의 음악 사건을 이루는 이웃 토큰을 한 time step의 "super token"으로 묶음.
    - note 사건: [pitch], [duration], [velocity].
    - metric 사건: [beat(position/bar)], [chord], [tempo].
    - 빈 type은 **[ignore]**로 채워 매 step K개 토큰을 고정함("expansion-compression trick", T_CP < T_REMI < K·T_CP).
  - **Family token**(note / metric / track / EOS)으로 type 집합을 분할하고 2단계로 예측함(family 먼저, 나머지 type은 그다음) → [ignore] 예측이 쉬워짐. tempo/chord 변화가 없는 박 위치에는 [conti] 토큰 사용.
  - 입력: type별 embedding(크기 d_k를 어휘 크기에 맞게 다르게, adaptive)을 concat한 뒤 선형 투영. 출력: type별 feed-forward head(K+1개). sampling 정책(temperature τ, nucleus ρ)도 type별로 다름.
  - 이론적 해석: 토큰 시퀀스 = 그래프 위의 walk, CP 시퀀스 = **dynamic directed hypergraph**의 hyperedge 시퀀스.
  - 어휘(Table 3): [track] 2(+1), [tempo] 58(+2), [position/bar] 17(+1), [chord] 133(+2), [pitch] 86(+1), [duration] 17(+1), [velocity] 24(+1), [family] 4, 총 341(+9). REMI 총 338. Chord는 12 root × 7 quality를 인식하는 사내 규칙 기반 알고리즘 사용.
  - Backbone: **linear Transformer**, attention window N = 시퀀스 길이 T(분할·memory caching 없음), 12 layers, 8 heads, hidden 512, FFN 2,048. 비교군은 REMI+XL(N=512)과 REMI+linear.
  - 조건부 생성(lead sheet → 피아노): encoder 없이 T5식 Prefix LM 사용. 마디별로 [bar], [track=leadsheet], (리드시트 내용), [track=piano], (피아노 내용)을 interleave.
- **데이터셋 / 규모**
  - Pop 피아노 오디오 **1,748곡, 평균 약 4분, 총 약 108시간**, 모두 4/4.
  - 전처리: Onsets and Frames 전사 → madmom beat/downbeat → 박 사이 480 tick 보간 → 16분음표 기본 단위로 양자화. 리드시트는 Skyline 알고리즘 멜로디 + chord 인식, 4분음표 해상도. 50곡을 테스트로 홀드아웃.
  - 곡당 시퀀스 길이(Table 2)
    - 조건부: REMI 6,432(±1,689, max 10,240) vs **CP 3,142(±821, max 5,120)**.
    - 비조건부: REMI 4,873(±1,311, max 7,680) vs **CP 2,053(±580, max 3,584)**.
- **주요 결과**
  - 초록: SOTA 대비 학습 수렴이 **5–10배 빠름**(11GB GPU 1장에서 하루 이내), 생성 품질은 비슷.
  - 조건부(Table 4; 학습 시간, GPU 메모리, 곡당 추론 시간, melody/chord matchness)
    - REMI+XL@0.44: 3일, 4GB, 88.4초, 0.872/0.785.
    - REMI+XL@0.27: **7일**, 4GB, 91.5초, 0.866/0.800.
    - REMI+linear@0.50: 3일, 17GB, 48.9초, 0.779/0.709.
    - **CP+linear@0.27: 0.6일**, 10GB, **29.2초**, 0.829/0.733.
    - 기준값: 학습 데이터 0.755/0.838, 무작위 0.049/0.239.
  - 비조건부: REMI+XL@0.50은 3일, 4GB, 139.9초. **CP+linear@0.25는 1.3일, 9.5GB, 19.8초**(REMI+XL이 약 7배 느림).
  - 주관 평가(18명, 5점 Likert)
    - 조건부: REMI+XL@0.27이 전 항목 최고(F 4.29, R 3.14, H 3.70, C 3.64, O 3.35). CP+linear는 F 4.09, R 3.13, H 3.50, C 3.31, O 3.08로 차이가 크지 않음.
    - 비조건부: CP+linear(R 3.33, H 3.68, S 3.11, O 3.34)가 REMI+XL(3.11, 3.46, 2.91, 3.03)보다 일관되게 약간 높음.
- **한계**
  - 조건부 생성의 주관 품질은 REMI+XL보다 약간 낮음(저자 설명: 조건 멜로디가 전역 구조를 이미 주므로 짧은 segment 학습으로도 충분).
  - 4/4 Pop 피아노 단일 도메인. "새 token type을 추가해도 시퀀스 길이가 늘지 않는다"는 확장성은 주장만 하고 **실험하지 않음**.
  - metric 토큰과 note 토큰이 별도 step을 차지하므로, 시간 구조는 REMI의 격자 가정을 그대로 물려받음.
  - 변환 본문의 Table 5에서 비조건부 CP 행 라벨이 "@0.2"로 잘려 있음.
- **판소리 mode-aware L2M → DiffSinger 관점 시사점**
  - 노래 악보의 기본 단위는 "음절 하나에 붙은 음표(들)" → **[syllable, pitch, duration, sigimsae, slur, …]를 하나의 compound word**로 묶는 설계가 자연스러움.
  - 시김새·미분음·melisma 속성을 type으로 추가해도 시퀀스 길이가 늘지 않는다는 성질은 속성이 많은 판소리 표현에 특히 유리함. 다만 이 확장성은 논문에서 검증되지 않았으므로 우리가 실험해야 함.
  - type별 head/embedding/sampling을 활용할 수 있음. 예: 조 음계 안의 pitch는 낮은 temperature로, 시김새 type은 더 다양하게 샘플링.
  - family 구조(metric / note / track)는 판소리의 **장단(metric) / 음절-음(note) / 아니리·창 구간(track 또는 section)** 구분으로 옮길 수 있음.
  - Prefix LM 방식 interleaving은 "가사(조건) → 음표(생성)" 구조에 바로 적용 가능(장단 주기 단위로 가사와 음표를 교차 배치).
  - 긴 진양조 대목 전체를 한 시퀀스로 다루려면 CP식 길이 절감과 linear attention의 조합이 실용적임.

### 4. MidiTok: A Python Package for MIDI File Tokenization (2021, ISMIR 2021 Late-Breaking Demo)
파일: `2021_fradet_miditok-midi-tokenization.md`

- **문제 설정 / 동기**
  - 논문마다 자기 인코딩의 장점을 주장하지만 차이점·공통점을 명시하지 않고, 같은 정보·같은 정밀도로 비교하는 프레임워크도 없음.
  - quadratic attention 때문에 시퀀스 길이가 병목이 되어 CP·Octuple 같은 길이 축소 방식이 나왔지만, 어떤 방식이 어떤 상황에서 좋은지는 체계적으로 비교되지 않음.
- **핵심 방법 (토큰 어휘/이벤트 타입)**
  - 지원 토큰화
    - **MIDI-Like**: Note On/Off, Time-Shift.
    - **Structured**(Piano Inpainting Application): Note Off 대신 Duration, 토큰 type 순서가 반복되는 패턴.
    - **REMI**: Bar, Position.
    - **Compound Word**: 임베딩 결합으로 토큰 그룹화.
    - **Octuple**(MusicBERT): 각 임베딩에 bar·position·tempo·track 포함.
    - **MuMIDI**(PopMAG): 음 속성 그룹화 + beat/bar 단위 positional encoding.
  - 공통 파라미터
    - `pitch_range`: 기본 21–108(General MIDI 2 권장 범위 포괄).
    - `nb_velocities`: 0–127을 n단계로 양자화.
    - `beat_res`: 박 구간별 해상도 맵. 예: {(0,4): 8, (4,12): 4} → 짧은 음은 정밀하게, 긴 음은 거칠게.
    - `additional_tokens`.
  - 추가 토큰: **chord**(시간 step 기반 간단한 검출), **rest**(무음 구간에서 Time-Shift 역할, 쉼표 명시), **tempo**(범위와 양자화 개수 지정), 멀티트랙용 **program**. Control Change(서스테인 페달, modulation wheel 등)는 향후 계획.
  - 흐름: MIDI 로드·양자화 → 토큰화 → JSON 저장 / 역변환.
- **데이터셋 / 규모**
  - 사례 연구 데이터: MetaMIDI(MIDI–오디오 매칭으로 얻은 고유 MIDI 33,027개 부분집합)와 GiantMIDI.
  - 설정: pitch 21–108, velocity 32, beat_res {(0,8): 8, (8,16): 4, (16,32): 2}, 추가 토큰 없음.
- **주요 결과** (평균 토큰 시퀀스 길이, Table 1)
  - MetaMIDI: MIDI-Like 1,772 / Structured 1,791 / REMI 1,701 / **CP Word 806**.
  - GiantMIDI: MIDI-Like 13,281 / Structured 14,269 / REMI 12,761 / **CP Word 5,626**.
  - CP는 모든 경우 길이를 **절반 이상** 줄임. 나머지 방식은 비슷하며, 화음이 많은 MIDI에서는 MIDI-Like가 Structured보다 짧고 반대 경우도 있음.
  - kernel trick 기반 efficient Transformer(Performer, linear attention)가 attention 복잡도를 O(L²)에서 O(L)로 낮추고 있어, 길이 축소 전략의 가치 자체를 다시 따져봐야 할 수 있다고 언급. 모델 학습/생성 성능 비교는 없음(향후 연구).
- **한계**
  - 작성 시점에는 **4/4 박자만 지원**(마디는 항상 4박).
  - LBD 2쪽 분량으로, 토큰화 방식 간 모델 성능 비교가 없음. 가사·음절·미분음(pitch bend)·조 정보 토큰도 다루지 않음(Control Change는 계획 단계).
  - 변환 본문에 레이아웃 손상이 일부 있음: rest 항목 설명이 결론부로 밀려 있고 Figure 1이 없음. 내용 파악에는 지장 없음.
- **판소리 mode-aware L2M → DiffSinger 관점 시사점**
  - REMI, CP, Octuple 등 **기준선 표현을 재구현 없이 같은 조건에서 비교**하는 도구로 유용함 → 판소리 커스텀 토큰과의 비교 실험(시퀀스 길이, 생성 품질)에서 baseline을 만드는 데 활용.
  - `beat_res`의 구간별 가변 해상도는 장단마다(진양조 vs 자진모리) 다른 시간 해상도를 두는 설계에 참고할 수 있음.
  - `rest` 토큰은 판소리의 숨·쉼, 아니리 전후 공백 표현에 대응함.
  - 4/4 고정과 pitch bend 미지원(작성 시점) 때문에 판소리에 바로 쓰기는 어려움 → 장단·미분음·가사·mode를 담은 **커스텀 tokenizer 확장**이 필요함. MidiTok 최신 버전의 지원 범위는 이 논문 범위 밖이므로 별도 확인이 필요함.

---

## 발전 흐름 분석

1. **"무엇을 명시할 것인가" — 암묵적 시간에서 음악적 격자로 (MIDI-like → REMI)**
   MIDI-like는 연주 프로토콜(MIDI 메시지)을 그대로 옮긴 표현이라 범용적이지만, 박·마디·템포·화성이 모두 암묵적이었다. REMI는 이를 "사람이 악보를 읽는 방식"으로 바꿔 Bar/Position(격자), Duration(음 길이), Tempo(국소 템포), Chord(화성 기호)를 명시했다. 효과는 REMI의 ablation에서 분명하다. Note-Off를 Duration으로 바꾸기만 해도 Beat STD가 0.0968에서 0.0394로 안정되었고, Position & Bar가 downbeat salience를 끌어올렸으며, Tempo가 없으면 오히려 학습 데이터보다 경직된 리듬이 나왔다. 즉 **도메인 지식을 토큰 수준에서 주입하는 것이 모델 구조 변경보다 값싼 개선**이라는 메시지다.

2. **"어떻게 묶을 것인가" — 토큰 수에서 사건(event) 수로 (REMI → CP)**
   REMI는 정보를 명시하는 대신 한 음에 3토큰을 쓰고 메트릭 사건에도 여러 토큰을 쓰므로 시퀀스가 길다. CP는 "한 사건을 이루는 토큰은 한 step"이라는 원칙으로 길이를 약 절반(조건부 6,432→3,142, 비조건부 4,873→2,053)으로 줄이고, type별 embedding/head/sampling을 허용했다. 여기에 linear Transformer를 결합해 attention window를 곡 전체로 넓혔다.
   trade-off는 다음과 같다. 학습·추론 효율은 크게 좋아졌지만(0.6일 vs 7일, 29.2초 vs 91.5초), 조건부 생성의 주관 품질은 REMI+XL에 근소하게 뒤졌다. 또한 한 step 안의 토큰들은 독립 head로 동시에 예측되므로, type 간 상호의존(예: pitch에 따른 duration)은 2단계 family 예측 외에는 명시적으로 모델링되지 않는다.

3. **"무엇이 정말 좋은가" — 비교 인프라 (MidiTok)**
   표현이 늘어나 공정 비교가 어려워지자, MidiTok은 pitch_range/velocity/beat_res를 공유하는 공통 파라미터 위에서 여러 방식을 구현했다. 그 결과 MIDI-Like·Structured·REMI는 길이가 비슷하고(데이터 특성에 따라 순위가 바뀜), CP만 절반 이하로 짧다는 점을 데이터셋 수준에서 확인했다. 동시에 efficient attention이 O(L) 복잡도를 제공하면 길이 축소의 가치가 줄 수 있다는 문제도 제기했다. 흐름은 "길이 줄이기" 자체보다 **표현력(어떤 속성을 담는가)과 효율의 균형**을 과제·모델별로 측정하는 쪽으로 옮겨가고 있다.

4. **데이터 축: 정렬된 가창 데이터의 자동 구축 (DALI)**
   토큰화 연구들은 대부분 가사 없는 피아노 MIDI(전사본)를 다룬다. DALI는 별도 축으로, 노래 생성에 필요한 **오디오–가사–보컬 음표 정렬**을 대규모로 확보하는 방법을 보였다(비전문가 주석 + SVD 기반 전역 정렬 + teacher-student). DALI의 note 단위 {time, pitch, text} 구조는 사실상 "가사 음절이 붙은 REMI/CP note 사건"과 같은 형태다. 따라서 토큰화 계열과 결합하면 lyrics-to-melody용 표현(가사 토큰 + 음표 속성)이 된다.

5. **공통된 전제와 그 한계**
   네 논문은 모두 다음을 전제한다.
   - (a) **4/4 박자**: REMI·CP 데이터는 4/4만 골랐고, MidiTok은 4/4만 지원한다.
   - (b) **12평균율 정수 semitone**: MIDI pitch, karaoke 정수 음높이.
   - (c) 16분음표 수준의 **고정 격자**: REMI는 더 세밀한 격자에서 생성이 파편화되었다.

   이는 서양 Pop에는 맞지만, 장단 주기·자유로운 템포 변형·미분음 시김새·긴 melisma가 있는 판소리에는 그대로 맞지 않는다. 따라서 이 섹션에서 가져올 것은 구체적 어휘가 아니라 다음 **설계 원칙**이며, 어휘는 판소리에 맞게 다시 정의해야 한다.
   - 구조 지식을 토큰으로 명시하라(REMI).
   - 사건 단위로 묶어 속성을 늘려도 길이를 유지하라(CP).
   - 공통 파라미터 위에서 비교하라(MidiTok).
   - 정렬 데이터는 반자동으로 키워라(DALI).

---

## 우리 연구에 대한 시사점

> **주의: 아래 내용은 논문에서 검증된 결과가 아니다.** 위 논문들의 설계 원칙을 바탕으로 한 판소리 mode-aware lyrics-to-MIDI 토큰 체계의 **제안(proposal) 스케치**이다. 장단·조·시김새에 대한 기술은 일반적인 국악 지식에 근거하므로 전문가 검증이 필요하다. DiffSinger 입력 필드명은 구현(원 논문 구현 vs OpenVPI 포크 등)과 버전마다 다르므로, 실제 사용하는 코드베이스 기준으로 다시 확인해야 한다.

### 1. 전체 구조: CP 스타일 compound event + 장단 메트릭

REMI의 "구조 명시"와 CP의 "사건 단위 묶음"을 결합해, 시퀀스를 다음 세 family로 구성하는 안을 제안한다.

| Family | 역할 | 포함 type (각 type은 [ignore] 허용) |
|---|---|---|
| `META` | 곡/대목/구간 수준 조건 | `[MODE]`, `[JANGDAN]`, `[TEMPO]`, `[SECTION]`(창/아니리), `[SINGER/STYLE]`(선택) |
| `METRIC` | REMI의 Bar/Position 대체 | `[GAK]`(장단 한 주기 시작 = Bar 대체), `[BAK]`(박 위치), `[SOBAK]`(소박 위치), 국소 `[TEMPO]` |
| `NOTE` | 음절-음 사건 | `[SYL]`, `[PITCH]`, `[CENT]`, `[DUR]`, `[SIGIM]`, `[SLUR]`, `[DYN]`(선택) |

- CP처럼 NOTE family 한 step에 모든 속성을 담는다. 그러면 시김새·미분음 속성을 늘려도 시퀀스 길이는 음표 수에 비례한다. 이는 CP 논문이 주장만 하고 실험하지 않은 확장성을 우리가 검증하는 셈이다.
- CP 논문의 lead sheet–piano interleaving(Prefix-LM)을 차용해, `[GAK]` 단위로 "가사 조건 → 음표 생성"을 교차 배치하는 안도 고려한다.

### 2. 가사/음절 토큰 (`[SYL]`)
- 한글 음절 단위 토큰(또는 초성·중성·종성 분해)을 NOTE 사건에 붙인다. DALI의 note–word–line–paragraph 계층처럼, `[SYL]` 외에 어절/행(사설 구) 경계 토큰을 META/METRIC에 두어 사설 구조를 반영한다.
- melisma로 한 음절이 여러 음에 걸치면, 첫 음에만 `[SYL]`을 두고 이어지는 음은 `[SYL]=[ignore]` + `[SLUR]=1`로 표현한다.
- 아니리(말하듯 하는 부분)는 `[SECTION=aniri]`로 구분하고, 음높이 생성 대상에서 빼거나 따로 처리한다.

### 3. 조(mode) 토큰 (`[MODE]`)
- `[MODE=계면조 | 우조 | 평조 | 경드름 | 설렁제 | …]`를 META에 두고, 대목 안에서 조가 바뀌면 그 위치에 다시 넣는다. REMI의 Chord처럼 이후 음 선택을 조건화하는 "기호"로 쓰고, masking으로 강제/금지해(REMI의 controllable chord 실험과 같은 방식) mode 제어성을 평가한다.
- 변형안으로, `[PITCH]`를 절대 MIDI 음높이 대신 **조의 중심음 기준 상대 음도 + 옥타브**로 두고 곡별 기준음(청)을 META에 두는 방식도 비교한다. 가설은 조별 음 기능(떠는 음, 꺾는 음의 위치 등)이 상대 음도에서 더 일관되게 학습된다는 것이다.

### 4. 장단/박자 (`[JANGDAN]`, `[GAK]`, `[BAK]`, `[SOBAK]`)
- REMI의 4/4 Bar + 16 Position 대신 다음과 같이 표현한다.
  - `[JANGDAN=진양조 | 중모리 | 중중모리 | 자진모리 | 휘모리 | 엇모리 | 엇중모리]`
  - 장단 한 주기(각)는 `[GAK]`, 주기 안의 위치는 `[BAK]`/`[SOBAK]`.
  - 장단마다 Position 어휘 크기가 달라진다(예: 중모리 12박, 엇모리 10박(3+2+2+3)). 구체적 박 구조는 전문가 확인이 필요하다.
- MidiTok의 `beat_res`처럼 장단별 시간 해상도를 다르게 둔다. 느린 진양조는 소박을 세분하고, 빠른 자진모리·휘모리는 거칠게 잡는다.
- REMI 결과(Tempo 토큰이 없으면 리듬이 지나치게 경직됨)를 근거로, 매 박 또는 매 각마다 국소 `[TEMPO]`를 두어 판소리 특유의 늘임·당김을 표현한다. 격자에 맞지 않는 자유 리듬 구간(아니리, 도섭 등)에는 MIDI-like식 `[TIME_SHIFT]` fallback을 허용하는 하이브리드도 고려한다.

### 5. 시김새 / 미분음 (`[SIGIM]`, `[CENT]`)
- REMI에서 격자를 32/64분음표로 세분하자 생성이 파편화되었다. 이를 근거로 시김새를 **시간 격자 세분화나 짧은 음표 여러 개로 쪼개지 않고** 음표 속성으로 분리한다.
  - `[SIGIM]`: 떠는 소리(요성), 꺾는 소리, 흘러내리는 소리(퇴성), 밀어 올리는 소리(추성), 굴림 등 범주형 토큰. 어휘는 판소리 전문가와 확정한다.
  - `[CENT]`: 12평균율 대비 편차를 예컨대 ±50 cent 범위에서 몇 단계로 양자화한 토큰. 목표 음 자체의 미분음을 표현한다.
- 대안으로, 시김새를 "템플릿 pitch-bend 곡선 ID + 강도/깊이 파라미터"로 표현하고, 실제 연속 곡선은 생성 단계 뒤에서 합성한다.

### 6. Slur / melisma (`[SLUR]`)
- `[SLUR]∈{0,1}`은 직전 음과 같은 음절에 이어지는 음인지를 표시한다. DiffSinger 계열의 slur 또는 음절당 음표 수 정보로 바로 바꿀 수 있다.
- 긴 melisma를 "한 음 + `[SIGIM]`"으로 볼지 "여러 음 + `[SLUR]`"로 볼지는 주석 규약으로 고정해야 한다. 두 규약의 생성 품질과 시퀀스 길이를 MidiTok류 공통 조건에서 비교하는 실험을 제안한다.

### 7. DiffSinger 입력으로의 매핑 (제안)

| 제안 토큰 | DiffSinger 측 입력(구현별 명칭 확인 필요) | 변환 방법 |
|---|---|---|
| `[SYL]` | 음소 시퀀스(예: ph_seq), 음절당 음소 수 | 한국어 G2P로 음절 → 음소; melisma 음은 앞 음절의 모음을 연장 |
| `[PITCH]` + `[CENT]` | 음표 음높이(예: note_seq; cent 오프셋 표기를 지원하는 구현이면 직접, 아니면 f0 곡선으로) | 상대 음도를 쓰면 META의 기준음으로 절대 음높이 복원 |
| `[DUR]` + `[BAK]/[SOBAK]` + `[TEMPO]` | 음표 길이(초, 예: note_dur); 음소 길이(예: ph_dur)는 정렬 또는 예측 | 소박 단위 길이 × 국소 템포 → 초 단위 |
| `[SLUR]` | slur 플래그(예: note_slur) 또는 음절–음표 다대일 매핑 | 그대로 사용 |
| `[SIGIM]` | f0 곡선(예: f0_seq) 또는 pitch/variance predictor 조건 | (a) 시김새 유형별 f0 템플릿을 음표 위에 합성해 f0로 직접 입력, (b) 시김새 embedding을 pitch predictor 조건으로 추가(모델 수정 필요) |
| `[MODE]`, `[JANGDAN]` | 기본 DiffSinger 입력에는 없음 | 1차로는 symbolic 생성 단계의 조건으로만 사용; 필요하면 style/speaker embedding 같은 추가 조건 입력으로 확장 |

### 8. 데이터 구축과 평가 (제안)
- **데이터**
  - DALI의 스키마(note 단위 {time, pitch, text} + 계층적 가사)를 판소리용 `{time, pitch, cent, syllable, sigimsae, slur, mode, jangdan}` 주석으로 확장한다.
  - karaoke 같은 대량 비전문가 주석이 없으므로 채보 악보와 음원에서 출발한다.
  - DALI의 전역 offset + 상수 frame rate 정렬은 판소리의 자유 템포에 맞지 않으므로, local 정렬(DTW류, 음소 forced alignment)을 쓰고 전문가가 검수한다.
  - DALI처럼 정렬/전사 모델을 teacher-student로 반복 개선해 규모를 늘린다.
- **평가**
  1. REMI-style vs CP-style vs 제안 체계의 시퀀스 길이와 학습 시간(MidiTok/CP 논문 방식).
  2. `[MODE]`를 masking/강제했을 때의 조 정합성(예: 조별 음계 이탈률).
  3. 장단 정합성: REMI의 beat/downbeat 지표를 장단 주기 지표로 다시 정의.
  4. DiffSinger 합성 후 시김새 재현 정도(f0 곡선 비교)와 청취 평가.
