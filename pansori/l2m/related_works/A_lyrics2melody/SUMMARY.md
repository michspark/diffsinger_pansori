# A. Lyrics-to-Melody Generation (core) 요약

Lyrics-to-melody(L2M)는 가사(음절/단어 시퀀스)를 입력으로 받아 **음높이(pitch)·길이(duration)·쉼표(rest)로 이루어진 멜로디와 가사–음표 정렬(alignment)** 을 함께 생성하는 과제다. 핵심 난제는 세 가지로 수렴한다. (1) 가사와 멜로디의 상관이 **"엄격하지만 약하다"**: 정렬은 엄격해야 하지만 같은 가사에 무수히 많은 멜로디가 가능하다. (2) **정렬된 paired 데이터가 부족**하다. (3) 생성 결과의 **평가 기준이 불안정**하다(ground truth 유사도 지표가 창의성·음악성을 대변하지 못함). 이 섹션의 12편은 RNN/GAN → seq2seq+사전학습 → template/two-stage·retrieval·규칙 기반 decoding → 대규모 사전학습/LLM fine-tuning → 규칙 기반 선호 정렬(preference alignment)으로 이어지는 흐름을 보여준다.

> 읽기 참고: 모든 수치는 각 논문 본문/표에 실제로 등장하는 값만 옮겼다. 변환된 md에서 수식과 일부 그림(그래프 형태의 결과)은 빠져 있으며, 그림에만 있는 결과는 "그림으로만 제시"라고 표기했다.

---

## 연도별 발전 타임라인

공개일 기준 정렬(arXiv ID의 YYMM으로 최초 공개 시점을 판단). 헤더의 연도와 다르면 괄호에 표기.

| 최초 공개 | 논문(모델명) | 학회 | 핵심 기여 | 이전 연구 대비 개선점 |
|---|---|---|---|---|
| 2018.09 (arXiv 1809.04318; 헤더 2019) | Neural Melody Composition from Lyrics (**Songwriter**) | NLPCC 2019 | 최초의 end-to-end 신경망 L2M. 2개 encoder(가사, context melody) + 계층형 decoder(pitch→duration→alignment label) | 기존 규칙/통계 방법의 1음절-1음 가정을 깨고 **one-to-many 정렬을 0/1 경계 label로 직접 예측**. 18,451곡 중국어 데이터셋 구축 |
| 2019.08 (arXiv 1908.05551; 헤더 2021) | Conditional LSTM-GAN | ACM TOMM 17(1) | 가사 조건부 LSTM-GAN, {MIDI, note duration, rest duration} triplet 동시 생성 | 생성 분포를 실제 분포에 맞추는 adversarial 학습; **12,197곡 영어 정렬 데이터셋(LMD 기반) 공개**. 단, 1음절-1음만 사용 |
| 2020.12 (arXiv 2012.05168; 헤더 2021) | **SongMASS** | AAAI 2021 | song-level MASS 사전학습(unpaired 가사/멜로디) + sentence-/token-level attention 정렬 제약 + DP 정렬 | paired 데이터 부족을 **unpaired 사전학습**으로 완화; greedy 정렬 대신 **attention 기반 전역 정렬 + dynamic programming** |
| 2021.09 (arXiv 2109.09617; 헤더 2022) | **TeleMelody** | EMNLP 2022 | lyric→template(tonality, chord, rhythm pattern, cadence)→melody의 2단계 | paired lyric–melody 데이터 **불필요**(template-to-melody는 self-supervised); template 조작으로 **명시적 제어** |
| 2022.07 (arXiv 2207.05688) | **ReLyMe** | ACM MM 2022 | tone/rhythm/structure 가사–멜로디 관계 규칙을 **decoding 단계 reward**로 주입 | 재학습 없이 기존 시스템(SongMASS, TeleMelody)에 plug-in; 가사–멜로디 관계를 직접 재는 지표 도입 |
| 2022.08 (arXiv 2208.05697 — SongGLM 참고문헌 기준; 헤더 2024) | Re-creation of Creations (**ROC**) | IJCAI 2024 | 멜로디 LM으로 조각 생성·DB화 → 가사 특징으로 검색·재순위·연결 | paired 데이터 불필요; 작곡 가이드라인(구조 정렬, melody sharing, 음역)을 **retrieval 단계에서 명시적으로 강제** |
| 2022 (ISMIR 2022; arXiv 2301.01361은 2023.01) | Modeling the Rhythm from Lyrics (**pop-melody**) | ISMIR 2022 | lyric→rhythm(POS 토큰 + Compound Word Transformer) → rhythm+chord→pitch(CMT) | 중간 표현을 **rhythm**으로 고정, 노래방 가사-오디오 정렬로 rhythm 학습 데이터 확보; full-song 길이 rhythm 생성 |
| 2023.06 (arXiv 2306.02613) | Controllable Lyrics-to-Melody (**ConL2M**) | Neural Computing and Applications 35 | Memofu(다중 branch LSTM 메모리 융합), RSE(통계 기반 스타일 임베딩), SeqLoss | GAN 계열에 **사용자 스타일 제어(range/avg/variance)** 추가; token-level CE 대신 sequence-level 통계 손실 |
| 2024.02 (arXiv 2402.17645 — CSL-L2M 참고문헌 기준; 헤더 2025) | **SongComposer** | ACL 2025 | InternLM2-7B 기반 음악 특화 LLM, word-level tuple 포맷, pitch token scalar 초기화, motif→phrase 단계적 학습 | **LLM 하나로 L2M/M2L/continuation/text-to-song 통합**; GPT-4 대비 우위 |
| 2024.12 (arXiv 2412.09887) | **CSL-L2M** | AAAI 2025 | REMI-Aligned 표현 + in-attention Transformer decoder + 다중 입도(tone/POS/semantic, key/emotion/structure, 12개 통계 속성, VQ-VAE 특징) 제어 | 문장 단위가 아닌 **곡(song) 단위 생성**, **세밀한(time-varying) 제어**, one-to-many 명시적 표현 |
| 2024.12 (arXiv 2412.18107) | **SongGLM** | AAAI 2025 | Word ID·Phrase ID **2D alignment encoding**, harmonized n-gram 기반 다중 과제 blank-infilling 사전학습 | 정렬을 attention이 "추론"하는 대신 **표현에 직접 인코딩**; 20만+ 곡 영어 데이터셋; template/규칙 의존 없이 harmony 학습 |
| 2026.04 (arXiv 2604.18489) | Aligning LMs for L2M with Rule-Based Musical Constraints | ICASSP 2026 | SFT LLM 출력에 5개 규칙 적용 → 선호 데이터 자동 생성 → DPO→KTO 순차 정렬 | SFT의 "constraint violation"을 **인간 라벨 없이** 선호 최적화로 교정 |

---

## 논문별 핵심 정리

### 1. Neural Melody Composition from Lyrics (Songwriter) — NLPCC 2019 (arXiv 2018.09)
`2019_bao_neural-melody-composition-from-lyrics.md`

- **문제 설정 / 동기**
  - 기존 L2M(규칙·HMM·random forest 등)은 음절 수로 음표 수를 정해 1음절-1음만 다룸. 저자 통계로 18,451곡 중 **97.9%가 최소 한 번 이상 one-to-many(1음절→다음표) 정렬**을 포함하므로 이 단순화는 편향을 초래.
- **핵심 방법**
  - Seq2seq(GRU). 가사 encoder: BiGRU, 입력은 GloVe 사전학습 char embedding(256d) + Pinyin 음절 특징(128d). Context melody encoder: 2층 BiGRU(pitch, duration, label 인코딩) + attention, window 40음.
  - **계층형 3층 decoder**: pitch layer → duration layer → **label layer**. label=1은 "해당 음절에 정렬된 음표 부분열의 경계", 0은 계속. 쉼표(R)는 특수 pitch로 취급하며 항상 **다음 음절에 정렬**.
  - 정렬 방식: 지금까지 생성된 label=1 개수를 세어 현재 대응 음절의 encoder hidden을 **하드 포인터**로 선택(soft attention 대신). 문장 단위로 생성 후 이어붙임.
  - 표현: pitch는 MIDI 번호, duration은 음가 토큰. 모든 곡을 C major/A minor로 조옮김, BPM 60으로 정규화.
- **데이터셋**: 온라인 노래방 앱에서 수집한 **중국어 팝 18,451곡**(800시간 이상), 644,472개 lyrics–context–melody triple. 곡 단위 90/5/5 분할.
- **주요 결과**
  - 자동평가(Table 2): Songwriter PPL 2.01, pitch F1 62.90, duration F1 69.69, label F1 93.31, BLEU 6.63, DW(Duration of Word) 38.31 — Seq2seq(2.21 / 54.56 / 65.33 / 92.60 / 3.96 / 37.04)와 CRF(BLEU 2.02, DW 25.53)보다 모두 우수.
  - 인간평가(3명, 20곡, NiaoNiao 합성): Overall/Emotion/Rhythm = Songwriter 3.83/3.98/3.52, Seq2seq 3.28/3.52/2.66, Human 4.57/4.50/4.17.
- **한계**: 문장 단위 생성 후 병합(곡 구조 미반영), 조성 정규화로 조성 정보 소실, 평가 인원·곡 수 소규모, 인간 대비 큰 격차(저자 언급). 감정·스타일 반영은 미래 과제.
- **판소리 관점 시사점**
  - 차용: **note별 0/1 경계 label**은 DiffSinger의 `slur`(같은 음절 내 후속음 표시)와 사실상 같은 정보다. "label=1 개수로 현재 음절 포인터 이동"은 한국어 음절→다음표(멜리스마) 생성에 바로 쓸 수 있는 단순하고 강건한 정렬 메커니즘.
  - 차용: "쉼표는 다음 음절에 귀속" 규칙은 DiffSinger의 SP/AP 처리와 대응시키기 쉽다.
  - 비이전: C major/A minor 정규화, 12평균율 MIDI pitch, BPM 60 고정 — 조(mode)·장단·미분음을 지워 버리는 전처리는 판소리에 그대로 쓰면 안 됨.

### 2. Conditional LSTM-GAN for Melody Generation from Lyrics — ACM TOMM 2021 (arXiv 2019.08)
`2021_yu_conditional-lstm-gan-melody-from-lyrics.md`

- **문제 설정 / 동기**: 정렬 정보가 있는 paired 가사–멜로디 데이터의 부재, 그리고 기존 방법이 생성 분포를 실제 분포와 일치시키지 못한다는 점.
- **핵심 방법**
  - 가사 임베딩: 음절 단위·단어 단위 skip-gram을 각각 학습(각 10d) 후 concat → 20d 음절 임베딩.
  - Generator: [noise 30d + 음절 20d] → FC(400, ReLU) → LSTM 2층(400) → linear 3d 출력 {MIDI number, note duration, rest duration}. Discriminator: [triplet 3d + 음절 20d] → LSTM 2층 → sigmoid. 시퀀스 길이 20음.
  - 연속값 출력을 가장 가까운 이산값으로 **양자화**하고, 가장 가능성 높은 표준 scale을 추정해 **scale 밖 음을 가장 가까운 scale 음으로 매핑**(tuning scheme).
  - **정렬: 1음절-1음만 사용**(rest를 별도 속성으로 둬서 쉼표에 음절이 붙지 않게 함). 1음절-다음표는 미래 과제로 명시.
  - 모델 선택은 validation MMD 최소 epoch 기준.
- **데이터셋**: **영어** 12,197 MIDI(LMD-full 7,998 + reddit MIDI 4,199, 총 789.34시간). GAN 학습은 LMD-full만 사용해 20음 시퀀스 13,251개(음절-음 쌍 265,020개), 0.8/0.1/0.1 분할. GitHub 공개.
- **주요 결과**
  - Table V(1,051개 생성 평균): MIDI span — GT 10.8, LSTM-GAN 7.7, MLE 14.2, Random 18.1; 3-MIDI repetitions — 3.8 / 2.9 / 2.2 / 0.4 등. 시간 관련 지표는 baseline이 GT에 더 가깝다고 저자 스스로 언급.
  - BLEU-2/3/4: LSTM-GAN 0.735/0.460/0.230, MLE 0.659/0.331/0.137, Random 0.499/0.157/0.036.
  - Scale consistency 평균 정확도 48.6% (MLE 47.3%, Random 46.6%).
  - 가사 조건 효과: note duration에서 d=0.788로 무작위 셔플 평균(약 0.80)보다 낮음; rest duration d=1.336 vs 약 1.40.
  - 주관평가(7명, 4개 가사, Synthesizer V): **그림으로만 제시**(본문에 수치 없음).
- **한계**: 1음절-1음 전용, 20음 고정 길이, 연속값 양자화로 인한 리듬 손상 가능성(저자 언급, Gumbel-Softmax를 미래 과제로), 주관평가 소규모.
- **판소리 관점 시사점**
  - 차용: "생성 후 **scale projection**"은 mode-aware 후처리의 가장 단순한 형태. 판소리 mode별 구성음 집합으로 투영하는 baseline으로 쓸 수 있음.
  - 차용: 이 데이터셋(LMD 기반 영어)은 이후 SongMASS·ConL2M의 표준 벤치마크가 됨 — 사전학습 소스로 참고 가능.
  - 비이전: 판소리는 시김새·멜리스마가 핵심이므로 1음절-1음 가정은 치명적. 또한 scale 투영은 계면조처럼 음의 "기능"(떠는 음, 꺾는 음 등)이 중요한 선법을 단순 음 집합으로 환원하므로 불충분.

### 3. SongMASS: Automatic Song Writing with Pre-training and Alignment Constraint — AAAI 2021 (arXiv 2020.12)
`2021_sheng_songmass-automatic-song-writing.md`

- **문제 설정 / 동기**: (1) 가사–멜로디는 약한 상관이라 많은 paired 데이터가 필요하지만 부족, (2) 엄격한 정렬 필요. 기존 정렬은 greedy(예: Songwriter의 label 예측)여서 문장 전역 정렬을 못 잡음.
- **핵심 방법**
  - Transformer encoder-decoder(6층, hidden 512). 가사/멜로디 **모달리티별 별도 encoder·decoder**.
  - **Song-level MASS 사전학습**: 곡 전체를 [SEP]로 문장 분리 후 문장마다 segment masking → 복원. 여기에 paired 데이터의 L2M/M2L supervised loss를 섞어 두 모달리티의 잠재공간을 맞춤.
  - **정렬**: (a) sentence-level — decoder의 각 문장이 source의 대응 문장에만 attend하도록 attention mask, [SEP] 예측 시 다음 문장으로 전환(문장 수 일치 보장). (b) token-level — 학습 시 GT 정렬로 attention 가중치를 정규화(L2 regularization, α=0.5), 추론 시 attention 행렬에 **DP로 one-to-many/many-to-one 정렬 탐색**.
  - 멜로디 표현: "pitch, duration" 토큰 쌍 나열(예: "R, 7/16, G3, 1/16, …"), 1/16 격자, C major/A minor로 조옮김, 주 음역을 MIDI 60–71로 옥타브 이동.
- **데이터셋**: unpaired 가사 362,237곡(MetroLyrics), unpaired 멜로디 65,954개(LMD 176,581 MIDI에서 추출), paired는 Yu et al.의 LMD 7,998곡(**영어**). 8:1:1.
- **주요 결과**
  - L2M(Table 1): PD 57.00%, DD 65.90%, MD 2.28, PPL 2.41 vs Transformer baseline 38.20 / 52.00 / 2.92 / 3.27. 사전학습 제거 시 PD 43.50, supervised loss 제거 시 47.20.
  - 정렬 정확도(Table 3): L2M 62.6% → sentence 제약 제거 56.2%, TC+SC+PT 제거 48.3%, **DP 제거(greedy) 15.7%**.
  - 주관평가(전문가 5명, 10곡/338쌍): 멜로디 Emotion 3.53 vs 2.40, Rhythm 2.87 vs 2.33, Quality 2.93 vs 2.33.
- **한계**: 정렬 정확도 자체가 62.6%로 여전히 낮음; alignment 제약이 PPL을 약간 악화(각주); 제어 불가; 조성 정규화.
- **판소리 관점 시사점**
  - 차용: **unpaired 사전학습**은 판소리처럼 paired 데이터가 극히 적을 때 첫 번째 선택지. 판소리 사설(가사) 텍스트와 (정렬 없는) 판소리 채보 멜로디를 각각 모아 사전학습 가능.
  - 차용: [SEP] 기반 sentence-level 마스크는 판소리 **사설 구절(장단 단위 프레이즈)** 대응에 그대로 쓸 수 있음. DP 정렬은 1음절→다음표뿐 아니라 many-to-one도 허용.
  - 비이전: attention에서 정렬을 "추론"하는 방식은 정확도 한계가 뚜렷(이후 SongGLM이 직접 인코딩으로 대체). DiffSinger 입력은 정렬이 100% 결정적이어야 하므로 soft 정렬은 부적합.

### 4. TeleMelody: Template-Based Two-Stage L2M — EMNLP 2022 (arXiv 2021.09)
`2022_ju_telemelody-lyric-to-melody.md`

- **문제 설정 / 동기**: end-to-end 모델은 (1) paired 데이터 부족, (2) 생성 멜로디 제어 불가. SongMASS의 unpaired 사전학습은 각 모달리티 이해는 돕지만 "가사–멜로디 상관 학습"에는 효과가 작다고 지적.
- **핵심 방법**
  - **Template** = 곡 앞 tonality 토큰 1개 + 음표마다 (chord, rhythm pattern, cadence) 3토큰. tonality는 C major/A minor만, chord 84종(12 root × 7 quality), rhythm pattern은 마디 내 beat-level onset(0–3), cadence는 no/half/authentic.
  - **Template→melody**: Transformer(4+4층, 256d), 멜로디에서 규칙으로 template을 추출해 **self-supervised** 학습. 멜로디는 음표당 (bar, position[1/16], pitch, duration) 4토큰.
  - **Alignment regularization**: template 요소와 멜로디 토큰 간 encoder-decoder attention을 음악 지식 기반 정렬 행렬에 가깝게(tonality↔모든 pitch, chord↔pitch, rhythm↔position, cadence↔duration·pitch·다음음 onset). λ=0.05.
  - **Lyric→template**: rhythm은 lyric-to-rhythm Transformer(크롤링한 가사–오디오에서 Spleeter·Phonemizer·MFA·librosa로 추출한 데이터 학습), cadence는 구두점 매핑(쉼표=half, 마침표=authentic), tonality·chord는 사용자 지정/사전 지식.
  - 정렬: template이 음표당 하나씩이고 영어는 음절, 중국어는 글자 하나가 음표 하나에 대응 — 본문상 **사실상 1음절-1음**(멜리스마 처리 언급 없음).
- **데이터셋**: lyric–rhythm 영어 9,761 / **중국어 74,328** 샘플; template–melody는 LMD-matched 45,129 MIDI에서 157,702 샘플. 4/4·고정 템포만.
- **주요 결과**
  - Table 1: EN PD 43.86 / DD 52.06 / MD 2.40 (SongMASS 34.32 / 47.88 / 2.61); ZH 49.76 / 51.48 / 2.80 (SongMASS 26.36 / 50.09 / 3.29). 주관 Quality EN 3.3 vs SongMASS 2.2, ZH 3.2 vs 1.7(10명).
  - 제어성(Table 2, Template+AR): TA 77.41%, CA 62.62%(GT 62.10%), RA 99.99%, AA 99.98%.
  - 데이터 효율(Table 3): 크롤링 데이터 50%만 써도 SongMASS 상회. rhythm 모델을 규칙으로 대체(데이터 0)하면 ZH PD 30.22로 크게 하락.
- **한계**: 생성 다양성 부족(저자 명시), tonality 2종 고정, 4/4 고정, 두 단계 오류 누적(이후 ROC가 지적).
- **판소리 관점 시사점**
  - 차용(핵심): template의 tonality 토큰 자리를 **mode 토큰(계면조/우조/평조/경드름/설렁제)** 으로, chord 자리를 **mode 내 음 기능(주음·떠는음·꺾는음 등)** 으로, rhythm pattern을 **장단 내 박 위치(각/박/분박)** 로, cadence를 **종지형**으로 치환하면 판소리용 "mode-aware template"이 된다. template-to-melody는 정렬 없는 판소리 채보만으로 self-supervised 학습 가능.
  - 차용: TA/CA/RA/AA처럼 "**조건과 생성 결과의 일치율**"을 제어성 지표로 두는 방식 → mode 일치율, 장단 위치 일치율로 확장.
  - 차용: 가사–오디오 → forced alignment로 rhythm 데이터를 만드는 파이프라인(Spleeter, MFA)은 판소리 완창 음원에도 적용 가능(단, 한국어 MFA 모델과 판소리 발성 차이 검증 필요).
  - 비이전: 1음절-1음 template, chord 기반 화성 개념(판소리는 단선율), 4/4 마디 구조.

### 5. ReLyMe: Incorporating Lyric-Melody Relationships — ACM MM 2022 (arXiv 2022.07)
`2022_zhang_relyme-lyric-to-melody.md`

- **문제 설정 / 동기**: 신경망은 가사–멜로디의 "엄격하지만 미묘한" 관계를 포착하지 못해, 성조 불일치로 의미가 오해되는 등 부조화가 발생.
- **핵심 방법**
  - 음악학·언어학 원리를 3축으로 정식화하고 beam search 각 스텝 점수에 reward를 더하는 **constrained decoding**(재학습 불필요).
    - **Tone**: (a) 한 음절이 여러 음일 때 성조 모양과 음 흐름 일치(R=1/0), (b) 인접 성조 쌍별 음정 차의 조화도(excellent/good/fair/bad → reward 3/2/1/0, 표로 정의), (c) 문장 억양(예: 의문문↔상행). 영어처럼 비성조 언어는 (c)만 사용.
    - **Rhythm**: 강/약 위치(핵심어↔강박, 조사·허사↔약박), 쉼(쉼표·긴 음이 운율구 경계에만, 문장 끝에는 반드시).
    - **Structure**: 가사 구조가 같은 구절의 음정 차 패턴이 같으면 reward 2, 옥타브 차면 1.
  - TeleMelody에는 lyric-to-template에 rhythm, template-to-melody에 tone·structure를 적용; SongMASS에는 3개 모두.
- **데이터셋**: TeleMelody·SongMASS 각 파이프라인 학습 데이터(영어/중국어), 평가용 영어 100곡·중국어 100곡 별도.
- **주요 결과**
  - 객관(Table 2, 중국어, TeleMelody→+ReLyMe): transition 0.45→0.61, contour 0.26→0.30, 강약 일치 0.61→0.73, 쉼 일치 0.72→0.79, 반복부 MD 2.20→1.53. SongMASS(중국어) 강약 일치 0.29→0.65, MD 2.20→0.95.
  - 주관 평균(10명, 15샘플): ZH TeleMelody 2.85→3.16, SongMASS 2.80→3.01; EN TeleMelody 3.35→3.68, SongMASS 3.14→3.40.
  - 분석: **hard constraint**는 지각 품질을 망침; 조건부 학습은 intelligibility만 오르고 나머지 하락; re-ranking은 원본보다 낫지만 ReLyMe보다 못함.
- **한계**: 규칙이 중국어(성조)·영어(강세) 팝 관행에 맞춤; 세 관계가 서로 간섭(예: tone이 structure 점수에 영향); 하이퍼파라미터 λ 수동 조정.
- **판소리 관점 시사점**
  - 차용(핵심): **soft reward를 decoding에 더하는 방식**은 mode 제약 주입의 가장 현실적인 수단. 예: mode 구성음 밖 음 감점, mode별 종지음 가점, 장단 강박에 핵심 음절 배치 가점. 재학습이 필요 없어 소량 데이터 환경에 유리.
  - 차용: "hard constraint는 품질을 망친다"는 실험 결과는 mode 제약을 **마스킹이 아닌 가중 reward로** 넣어야 한다는 근거.
  - 차용: 한 음절이 여러 음일 때 "음절 내 pitch shape" 개념은 시김새(음절 내 꺾음·떨림 모양)를 평가하는 틀로 확장 가능.
  - 비이전: 표준 한국어는 성조 언어가 아니므로 tone 표를 그대로 쓸 수 없음. 대신 한국어 운율(강세구 억양 패턴, 장단음 등)이나 판소리 고유의 사설–선율 관계를 새로 정식화해야 함(이 논문 범위 밖).

### 6. Re-creation of Creations (ROC) — IJCAI 2024 (arXiv 2022.08)
`2024_lv_re-creation-of-creations.md`

- **문제 설정 / 동기**: paired 데이터 부족과, 신경망 출력이 사람이 흔히 따르는 작곡 가이드라인을 지키지 않아 "사람이 만든 것 같지 않다"는 문제. TeleMelody는 두 단계 모두 신경망이라 가이드라인 주입이 어렵고 오류가 누적된다고 지적.
- **핵심 방법**
  - **Creation**: OctupleMIDI 기반 4층 decoder-only melody LM이 "앞 2마디 → 다음 2마디"를 생성(긴 시퀀스 품질 문제 회피). 원곡과 동일한 조각은 폐기(표절 방지). 조각을 Length(음표 수)·Structure(verse/chorus, self-similarity matrix)·Chords(Viterbi)·Tonality로 인덱싱해 DB 저장.
  - **Re-creation**: 사용자 가사 + chord progression → 문장별 특징 추론. Length=음절 수, Tonality=가사 감성(긍정→major, 부정→minor), Structure=**(K,L)-Repeat 알고리즘**(문장별 음절 수 문자열에서 가장 긴 반복을 chorus로, 반복 문장은 멜로디 공유).
  - 검색 후 필터(첫 음 G3–F4, 이전 마지막 음과 8반음 미만), melody LM 점수로 재순위, 연결. 긴 가사는 분할 검색.
  - 정렬: 기본 1음절-1음, **일정 확률로 음절 수보다 음표가 많은 조각을 검색해 무작위로 연결 음 결정**(one-to-many 지원).
- **데이터셋**: LMD-matched 45,129 MIDI(C major/A minor 정규화)로 DB 139,678 레코드. 테스트는 영어·중국어 20곡. paired 데이터 사용 안 함.
- **주요 결과**
  - Table 1: EN Dist-2 6.81 (TeleMelody 4.61, SongMASS 4.32), Struc 4.50 (3.20 / 2.80), HL(human-composed likelihood) 3.60 (3.10 / 2.40); ZH Struc 4.50 (3.20 / 2.30), HL 3.40 (3.00 / 2.50). 평가자 10명.
  - 구조 인식 제거 시 Struc 4.50→2.20, LMC 4.20→2.10. DB를 20%로 줄여도 품질은 대체로 유지되나 조건 맞는 후보가 없을 때가 생김. 곡당 3.99초(20%)→10.17초(100%).
  - 저자 주장: GT 유사도 지표는 창의성을 평가하지 못하므로 주관평가를 주로 신뢰.
- **한계**: 2마디 조각 단위 연결의 경계 품질, tonality를 감성 2분류로 결정, DB에 맞는 조각이 없으면 타협(예: tonic chord 대체), one-to-many를 무작위로 처리.
- **판소리 관점 시사점**
  - 차용(핵심): 판소리는 **더늠·관용 선율형(정형화된 프레이즈)** 이 많아 retrieval 패러다임과 잘 맞는다. mode·장단·종지형으로 인덱싱한 "판소리 선율 조각 DB"를 만들고, 사설 특징으로 검색·재순위하면 데이터가 적어도 mode 관용구를 보존할 수 있다.
  - 차용: 사설 반복 구조 탐지(K,L-Repeat)는 판소리 사설의 대구·반복 처리에 응용 가능.
  - 비이전: verse/chorus 구조, 감성→major/minor 매핑은 판소리에 없다. 무작위 one-to-many 연결은 시김새의 의도된 위치(어느 음절에서 꺾고 떠는지)를 무시하므로 DiffSinger용 정렬로는 부적합.

### 7. Modeling the Rhythm from Lyrics for Melody Generation of Pop Song — ISMIR 2022 (arXiv 2023.01)
`2022_zhang_modeling-rhythm-from-lyrics.md`

- **문제 설정 / 동기**: end-to-end는 막대한 paired 데이터가 필요. rhythm을 중간 표현으로 택하면(멜리스마를 무시할 때 음절↔onset↔pitch가 1:1) 각 단계별 데이터가 충분하다.
- **핵심 방법**
  - **Lyric-to-rhythm**: Transformer encoder-decoder(6+6층, 8 head), decoder는 relative attention + **Compound Word**(음표당 bar_shift, onset, duration, onset_shift 4토큰, 1/4박 단위). 입력은 문자 대신 **POS 태그+단어 내 음절 index** 토큰(Jieba 56태그 → 123개 토큰; 원문자 5,368개 대비 축소). POS가 같은 구절은 비슷한 리듬을 학습하도록 의도.
  - **Rhythm-to-melody**: Chord-conditioned Melody Transformer(CMT)를 사용자 chord와 함께 사용, 8마디 단위·4마디 sliding window로 pitch 생성.
  - 정렬: **각 음절 = 한 음표로 단순화**(멜리스마는 미래 과제). 해결책으로 "음절 시작/지속 상태 토큰"을 CP에 추가하는 방안을 결론에서 제시.
- **데이터셋**: 중국어 팝 45K곡의 가사–오디오(Spleeter, Phonemizer, MFA, Madmom 대응 사내 도구로 자동 정렬), 그 중 **330곡을 수동 보정해 fine-tuning**. 4/4(약 90%)만 사용. Rhythm-to-melody는 POP909(약 30K 마디) + Lead-Sheet-Dataset(약 40K 마디), C major/A minor.
- **주요 결과**
  - 객관: 데이터셋과의 분포 비교(duration, IOI, 마디 내 위치, contour 등)는 **그림으로만 제시**. 16분음표 과다 생성, fine-tuning 전 마디 내 위치가 거의 균일 분포라는 관찰.
  - 주관(20명, 10곡): Rhythm/Harmony/Melody/Overall — Pop-melody 3.84/3.87/3.64/3.68, TeleMelody 3.58/3.69/3.38/3.57, POS 미사용 Baseline 3.42/3.67/3.46/3.42. Pop vs Tele의 Rhythm p=0.0006(Wilcoxon).
- **한계**: 1음절-1음, 4/4 전용, 사용자 chord 필요, 자동 정렬 오류(그래서 330곡 수동 보정), rhythm과 pitch 독립 가정.
- **판소리 관점 시사점**
  - 차용: **rhythm 먼저, pitch 나중** 분해는 판소리에 특히 적합하다. 장단(진양·중모리·중중모리·자진모리 등)은 사설 배자(가사를 장단에 붙이는 방식)가 먼저 결정되고, 선율은 mode가 정한다. lyric→장단 배자 → (mode 조건) pitch 순서가 자연스럽다.
  - 차용: POS 토큰화로 어휘 크기를 줄여 소량 데이터에서 리듬 일반화. 한국어 형태소 분석(조사·어미 구분)은 사설 배자 규칙 학습에 유용할 것.
  - 차용: "자동 정렬 + 소량 수동 보정 후 fine-tuning" 전략은 판소리 데이터 구축의 현실적 모델.
  - 비이전: 4/4 bar 기반 CP 토큰(bar_shift 등)은 장단 주기(예: 12박, 24박, 3분박)에 맞게 재설계 필요. 1음절-1음 가정은 저자가 제시한 syllable-state 토큰으로 확장해야 함.

### 8. Controllable Lyrics-to-Melody Generation (ConL2M) — Neural Computing and Applications 35, 2023 (arXiv 2023.06)
`2023_zhang_controllable-lyrics-to-melody.md`

- **문제 설정 / 동기**: 기존 방법은 생성 품질이 낮고 제어가 불가. 같은 가사에 스타일이 다른 무수한 멜로디가 가능하므로 "정답"보다 **원하는 스타일**의 멜로디를 내는 것이 중요하다는 관점.
- **핵심 방법**
  - LSTM-GAN 기반(TBC-LSTM-GAN의 후속). 음표 = [pitch(MIDI), duration, rest] triplet(4분음표 단위), 가사는 skip-gram 단어+음절 임베딩.
  - **Memofu**: pitch/duration/rest 3개 branch의 2층 LSTM에서 첫 층(fusion layer)의 memory cell이 다른 branch의 이전 hidden을 참조, 출력층은 독립.
  - **RSE(Reference Style Embedding)**: 각 속성의 range/average/variance(총 9개)를 k-bin 이산화한 one-hot을 매 스텝 입력에 concat(generator·discriminator 모두). 추론 시 사용자가 [0,1] 정규화 값으로 지정.
  - **SeqLoss**: Gumbel-softmax로 미분 가능한 예측 분포에서 시퀀스 평균·분산을 계산해 GT와의 MSE. RSGAN loss와 함께 사용(CE 사전학습 40 epoch 후 adversarial 120 epoch).
  - 정렬: Yu et al. 데이터 그대로 **20음절=20음(1:1)**.
- **데이터셋**: Yu et al.의 영어 13,251쌍을 인간 가창 범위 기준으로 필터링해 10,768쌍, 8:1:1.
- **주요 결과**
  - Table 3(테스트 805개): ConL2M MIDI span 10.75(GT 10.38), 2-MIDI reps 5.86(GT 7.33), 3-MIDI reps 2.23(GT 3.72), unique MIDI 6.61(GT 5.91), restless notes 15.61(GT 15.82), avg rest 0.52(GT 0.54), song length 37.32(GT 37.39). 반복 관련 지표는 C-Hybrid-GAN이 더 좋음(저자 언급).
  - 제어성 주관평가(7명, 순위 맞추기, 5점 환산): pitch distribution 4.92, melody contour 3.63, tempo speed 4.76, rhythm pattern 3.52.
  - 생성 품질 주관평가·RSE 제어 boxplot·Self-BLEU는 **그림으로만 제시**.
- **한계**: 20음 고정·1:1 정렬, 통계 특징은 서로 상관(저자 언급), contour·rhythm pattern 같은 간접 특징은 제어 인지도가 낮음, 평가 인원 소규모.
- **판소리 관점 시사점**
  - 차용: RSE처럼 **해석 가능한 전역 통계**를 조건으로 넣는 방식은 "소리꾼 음역(성부)", "곡의 빠르기", "시김새 밀도(음절당 평균 음 수)" 같은 제어에 쉽게 응용 가능. 특히 pitch range/average 제어는 DiffSinger 화자(가수) 음역 맞춤에 직접 유용.
  - 차용: SeqLoss의 "토큰 일치 대신 시퀀스 통계 일치" 아이디어는 정답 선율이 하나가 아닌 판소리(같은 사설도 바디·명창마다 다름) 학습에 적합.
  - 비이전: 1:1 정렬과 고정 길이 GAN 구조는 멜리스마 중심 판소리와 맞지 않음. 전역 통계 제어만으로는 mode(음 기능 체계)를 표현할 수 없음.

### 9. SongComposer: An LLM for Lyric and Melody Generation — ACL 2025 (arXiv 2024.02)
`2025_ding_songcomposer-lyric-melody-generation.md`

- **문제 설정 / 동기**: 가사 생성·L2M·M2L 등 하위 과제별 모델은 있으나 지시문을 따르는 **통합 작곡 모델**이 없음. LLM으로 이를 통합하려면 (1) 가사–음 속성의 효율적 정렬 포맷, (2) motif/phrase 구조 이해, (3) 정밀 정렬 데이터셋이 필요.
- **핵심 방법**
  - Base: **InternLM2-7B**, 최대 5,120 토큰, 전체 파라미터 학습(16×A100, 약 2일).
  - **Word-level tuple 포맷**: `<p>, d, w | <rest>, r | …` — pitch는 MIDI 48–83(C3–B5)을 새 특수 토큰으로, duration·rest는 1/16 beat 단위 정수[1,256]. r<8이면 rest tuple 생략. **한 단어가 여러 음이면 단어에 숫자 접미사**를 붙여 몇 번째 음인지 표시. 곡 앞에 언어, bpm, 줄 수를 텍스트로 명시.
  - **Pitch 토큰 scalar 초기화**: 중앙 pitch `<66>`을 Gaussian 초기화하고 나머지를 그 배수로 설정해 pitch 간 순서 관계를 사전 주입.
  - **3단계 학습**: motif-level 멜로디(반복 빈도 threshold 10 이상 짧은 음열) → 순수 가사·순수 멜로디 곡 단위 학습 → phrase 토큰(intro/verse/chorus/bridge/outro/other)을 넣은 paired 학습. 이후 SFT.
- **데이터셋(SongCompose)**: 순수 가사 283K곡(영어 150K, 중국어 133K), 순수 멜로디 약 20K(LMD-matched 45K + 크롤링 약 80K에서 필터링), **paired 8K(중국어 약 4K, 영어 약 4K)** — 웹 음원에서 UVR 음원 분리 → 사내 가창 채보 모델 → MFA 단어 경계 → **DTW로 단어–음 정렬**. 약 10%의 단어가 2음 이상. SFT 데이터는 과제별 3K QA + GPT-4로 만든 text-to-song 1K.
- **주요 결과**
  - L2M(Table 1, 검증 100곡): PD 50.75, DD 57.71, MD 2.20 — TeleMelody 46.81/51.77/2.60, SongMASS 30.34/48.98/2.95, GPT-4 36.43/42.94/2.87, 단순 fine-tuning한 InternLM2 24.78/38.96/4.03.
  - 주관(30명, 음악 전공 배경): L2M Harmony 3.82, Melody–Lyric Compatibility 3.76 vs GPT-4 2.82/2.79.
  - Ablation: 정렬 입도 MD — **word-level 2.12 < line-level 2.42 < song-level 3.71**; pitch 초기화 MD — scalar 2.33 vs average 3.07; phrase 토큰 제거 시 continuation MD 2.12→2.58.
- **한계**: 음향 품질은 외부 SVS 의존, 음색·가창 기법은 범위 밖(저자 명시). 멜리스마 비율이 약 10%로 낮은 팝 데이터. 숫자 접미사 방식은 토큰 효율이 낮음.
- **판소리 관점 시사점**
  - 차용(핵심): 텍스트 tuple 포맷은 **DiffSinger 입력으로 거의 1:1 변환 가능**(pitch→`note_seq`, duration→`note_dur`(bpm으로 초 환산), 접미사 2번째 이후 음→`slur`=1). 한국어에서는 단어보다 **음절 단위 tuple**이 자연스럽다.
  - 차용: 곡 앞 메타 텍스트("Chinese song. bpm is …")처럼 **"계면조, 중모리, …"를 프롬프트 메타로** 넣는 방식은 LLM에서 mode 조건화의 가장 간단한 경로. phrase 토큰처럼 장단·mode 전환 구간을 특수 토큰으로 감쌀 수 있다.
  - 차용: motif-level 사전학습은 판소리 관용 선율형(시김새 패턴) 학습에 대응. 음원→채보→MFA→DTW 파이프라인은 판소리 paired 데이터 구축 템플릿.
  - 비이전: 7B 모델과 8K paired 규모는 판소리에서 확보 불가 → 소형 LLM(아래 Meng은 0.5B 사용) + 데이터 증강이 현실적. 채보 모델이 시김새를 어떻게 음표화하는지가 품질의 병목이 될 것.

### 10. CSL-L2M: Controllable Song-Level L2M — AAAI 2025 (arXiv 2024.12)
`2025_chai_csl-l2m-song-level-lyric-to-melody.md`

- **문제 설정 / 동기**: 기존 방법은 문장 단위 생성을 이어붙여 곡 구조(반복, verse–chorus)가 깨지고, 제어는 소수의 거친(coarse) 속성뿐이며, 대부분 1:1 정렬만 고려.
- **핵심 방법**
  - **REMI-Aligned**: REMI에서 tempo·chord·velocity를 제거하고, 문장 경계 `SEQ`와 **음절 경계 `ALIGN` 토큰**(한 음절의 음표들 뒤에 ALIGN)을 삽입. 위치 해상도를 4분음표당 16 sub-beat로 상향(64분음표까지 정확히 양자화). 4/4 고정.
  - 아키텍처: 문장별 bidirectional Transformer encoder(semantic embedding) + **in-attention**(MuseMorphose) 조건부 autoregressive Transformer decoder(12층, 512d). 조건 벡터를 모든 self-attention 층 hidden에 더해 긴 시퀀스에서도 조건이 희석되지 않게 함.
  - **가사 제어**: 음절 단위 성조(tone) embedding, 단어 단위 POS(Jieba) embedding, 문장 단위 semantic embedding → 음절 단위로 복제·합산.
  - **음악 제어**: 사람 라벨 key(24)·emotion(3)·structure(5: verse/chorus/insertion/bridge/outro), 문장 단위 통계 속성 12종(pitch mean/variance/range, 선율 진행 방향, arpeggiation, chromatic motion, duration 통계, note density, **Align = 음절 수 대비 음표 수 비율**)을 64-class로 양자화, 사전학습 VQ-VAE(latent group 64, codebook 2048)의 학습 특징.
- **데이터셋**: 자체 구축 **중국어 팝 10,170곡**(4/4, key·emotion·structure·BPM 수작업 주석). 80% 이상이 1:1, **약 20%가 one-to-many**. 9:0.5:0.5 분할.
- **주요 결과**
  - Table 1(테스트 약 500곡, 곡 단위 평가): PD 86.35, DD 93.50, MD 1.27 vs TeleMelody 40.02/49.82/2.93, SongComposer 33.37/44.98/3.12. 주관(70명: 아마추어 50, 전문가 20) Quality 3.94 vs 2.72 / 2.47, Structure 4.20 vs 2.45 / 2.33.
  - 제어 ablation(Table 2): learned 특징 추가 시 97.98/98.62/0.25, 음악 제어 전부 제거 시 49.20/59.13/2.26.
  - 제어성: Spearman ρ(사용자 지정 PM ↔ 생성 PM) = 0.98, 무관 속성 간 ρ(Align→PM) = 0.09.
- **한계**: 음악 통계 제어가 성능 향상의 큰 부분을 차지하는데, **본문에 테스트 시 통계 속성을 어디서 가져왔는지 명시되지 않음**(GT 멜로디에서 추출했다면 baseline과의 PD/DD 비교는 정보 누설 효과가 섞였을 수 있음). 중국어 팝·4/4·고정 템포 전용.
- **판소리 관점 시사점**
  - 차용(핵심): **ALIGN 토큰** 방식은 1음절-다음표를 명시적으로 표현하는 가장 깔끔한 방법 중 하나이며, ALIGN 사이 첫 음 이후를 `slur`=1로 바꾸면 DiffSinger 입력이 된다.
  - 차용: in-attention으로 **mode·장단을 time-varying 조건**으로 넣을 수 있다. 판소리 한 대목 안에서도 조(mode)·장단이 바뀌므로(예: 계면조→우조 전환) 전역 조건이 아닌 구간별 조건이 필수.
  - 차용: "Align"(음절당 음 수) 같은 통계 속성은 **시김새/멜리스마 밀도 제어 노브**로 그대로 쓸 수 있다. 성조 embedding 자리에 한국어 운율 특징을 넣는 확장도 자연스럽다.
  - 비이전: key 24종은 12평균율 장단조 체계. 판소리 mode는 음계 + 음 기능(떠는음, 꺾는음 등) + 종지형의 결합이라 key 토큰만으로 부족.

### 11. SongGLM: 2D Alignment Encoding and Multi-Task Pre-Training — AAAI 2025 (arXiv 2024.12)
`2025_yu_songglm-lyric-to-melody.md`

- **문제 설정 / 동기**: (1) 정렬 모델링 — 대부분 1:1로 단순화하고, one-to-many를 다룬 Songwriter·SongMASS는 간접적 방식이라 정확도가 낮음. (2) harmony 모델링 — template·규칙(TeleMelody, ROC, ReLyMe)에 크게 의존해 표현력·다양성을 제한.
- **핵심 방법**
  - **통합 기호 표현**(OctupleMIDI 영감): Word/Note/Special 토큰, 각 토큰은 compound token. Note 속성 = bar, position(**3연음 격자 포함**), pitch, duration(69 classes), tempo(7구간); Word 속성 = text(CMU 사전 단어 23,648개).
  - **2D alignment encoding**: 모든 Word·Note에 **Word ID**(Note는 대응 단어의 ID)와 **Phrase ID**를 embedding으로 부여 → 정렬을 attention이 추론하지 않고 **표현에 직접 기입**.
  - **Harmonized n-gram 추출**: 음절 강세(CMU 사전), melodic peak, rhythm skeleton 특징으로 두 관계(SMR: 강세↔선율 정점, SRR: 강세↔리듬 골격)를 정의하고, t-statistic + 관계 집중도로 점수를 매겨 상위 25%를 n-gram lexicon으로 사용.
  - **GLM 다중 과제 blank infilling**: word-level(harmonized n-gram, 노트 시퀀스의 15%), phrase-level(가사 구두점·긴 음/쉼 기반 프레이즈 경계 알고리즘, 50%), song-level(단일 long span, 50%). Fine-tuning/추론은 causal LM.
- **데이터셋**: MelodyNet 약 160만 raw MIDI에서 가공한 **영어 206,884곡(4,921.79시간)**. 4/4·고정 템포, C3–C5로 옥타브 조정, 16/32/64분음표와 3연음으로 양자화. 단어 시작을 가장 가까운 음에 정렬(같은 음에 여러 단어면 하나만 유지). **약 20%의 단어가 다음표**. small(57M, 4만 곡 사전학습)·base(200M) 두 버전.
- **주요 결과**
  - Table 5: SongGLM_base DA(정렬 분포 유사도) 96.83, DP 96.50, DD 96.48, DIOI 94.10, MD 3.85. 비교: ReLyMe(in TeleMelody) DP 92.19, DD 87.52, DIOI 84.80, MD 5.90; SongMASS DP 87.25, MD 8.48.
  - Ablation: CLM 사전학습 DA 90.20 → **2D alignment encoding 제거 시 83.57**; scratch(사전학습 없음) DA 84.15. SMR은 pitch 조화(DP), SRR은 리듬 조화(DD, DIOI)에 기여.
  - 주관(10점 척도, 10명, 15샘플, ACE Studio 합성): Overall base 7.79, small 7.60 vs ReLyMe(in TeleMelody) 6.95, TeleMelody 6.45.
- **한계**: 영어 전용(중국어 확장은 미래 과제), 4/4·고정 템포, 데이터 정렬이 MIDI 가사 이벤트 기반 휴리스틱(같은 음에 여러 단어면 하나만 유지)이라 정렬 노이즈 가능. 단어 단위 ID(음절 단위 아님).
- **판소리 관점 시사점**
  - 차용(핵심): **Word ID → 음절 ID, Phrase ID → 장단 구절 ID**로 바꾸면 한국어 음절–다음표 정렬을 결정적으로 보장하는 표현이 된다. "정렬은 표현에 박아 넣는다"는 원칙은 DiffSinger처럼 정렬 오류를 허용하지 않는 하류 모델에 가장 중요한 교훈.
  - 차용: 3연음 격자를 포함한 position 어휘는 판소리 **3분박 장단**(중중모리·자진모리 등) 표현의 출발점.
  - 차용: 관계 기반 n-gram masking에서 "강세↔선율 정점" 대신 "**mode 핵심음↔장단 강박**", "사설 의미 강조↔시김새" 같은 판소리 관계를 정의해 harmonized n-gram을 뽑을 수 있다. phrase/long-span infilling은 판소리 대목 보완(phrase completion) 과제로 그대로 이식 가능.
  - 비이전: 20만 곡 규모 사전학습은 판소리에서 불가. 영어 CMU 강세 체계는 한국어에 해당 없음.

### 12. Aligning Language Models for L2M with Rule-Based Musical Constraints — ICASSP 2026 (arXiv 2026.04)
`2026_meng_aligning-language-models-lyric-to-melody.md`

- **문제 설정 / 동기**: SFT된 LLM은 데이터 통계를 모방할 뿐 음악 원칙을 지키지 않아 단조로운 음 반복, 어색한 길이, 부적절한 음역, 가사 정렬 실패 같은 **"constraint violation"** 을 낸다. RLHF는 비싸고 인간 라벨이 병목.
- **핵심 방법**
  - Base: **Qwen2.5-0.5B**, SFT 500,000 step.
  - 표현: 음표 = `(l, p, d)` tuple을 `|`로 구분. l은 가사 음절 또는 **멜리스마를 뜻하는 `-`**, p는 MIDI pitch, **d는 밀리초 단위 길이**.
  - **5개 규칙**: (1) Format(파싱 가능), (2) Lyric(출력 가사 토큰이 입력 가사의 올바른 분절인지), (3) Note(연속 동일 pitch 비율 ≤ τ), (4) Duration(각 음 길이 범위 + 프레이즈 끝음은 더 긴 범위), (5) Register(모든 pitch가 지정 음역, 예: C4–C6).
  - **선호 데이터 자동 생성**: SFT 모델로 프롬프트당 k개 후보 생성 → 규칙 통과(winner)/위반(loser) 쌍은 **DPO**, 통과 후보가 하나도 없는 프롬프트의 위반 출력은 unpaired 부정 샘플로 **KTO**. DPO→KTO 순차 적용(β=0.1, lr 1e-6).
- **데이터셋**: SFT에 문장 단위 paired 약 **중국어 800k + 영어 500k**(SongComposer 데이터 + 비공개 데이터). 선호 데이터는 미학습 가사 20k로 생성(약 90% paired, 10% unpaired). 테스트는 GTSinger에서 1,000문장(중·영 각 500).
- **주요 결과**
  - Table 1: EN PD 32.37 / DD 37.11 / MD 2.63, ZH 33.94 / 43.44 / 2.58. SongComposer EN 31.58/31.44/3.31, ZH 30.79/33.68/3.11. EN MD는 SongMASS(1.87)가 최저이나 DD 19.61로 낮아 DTW 산물일 수 있다고 저자 해석.
  - Ablation(Table 3): SFT만 EN 30.42/36.46/2.95, ZH 27.00/40.02/3.12 → DPO·KTO 각각 개선, 순차 결합이 PD·MD에서 최선(DD는 KTO 단독이 EN 37.96으로 최고).
  - MOS(10명, 20클립, TechSinger 구조 기반 사내 vocoder 합성): Proposed 3.42, GT 3.50, TeleMelody(ReLyMe) 3.26, Step-Audio-TTS 3.19, SongMASS 3.18, SongComposer 2.92.
  - 규칙 위반 빈도 감소는 **그림으로만 제시**(SFT에서 Duration·Register 위반이 특히 많았다는 서술).
- **한계**: 규칙이 기초적(화성·구조 규칙은 미래 과제), τ·d_min·d_max 구체값은 본문에 없음(음역만 C4–C6 예시), PD/DD를 **cosine similarity + 상대 정규화**로 정의해 SongMASS 계열(overlap area)과 수치 비교 불가, 박자/마디 개념 없이 ms 길이 사용.
- **판소리 관점 시사점**
  - 차용(핵심): 판소리처럼 **정답 데이터는 적지만 이론(mode 구성음, 종지음, 장단 배자, 음역)은 명확한** 도메인에 가장 잘 맞는 후처리 학습법. 예: "mode 구성음 비율 ≥ x", "프레이즈 끝음이 mode 주음", "장단 주기 길이 합 일치", "소리꾼 음역 내" 같은 규칙으로 DPO/KTO 선호 데이터를 무라벨 생성.
  - 차용: `-` 멜리스마 토큰 + ms 길이 tuple은 **DiffSinger 입력과 가장 가까운 표현**(`-` → `slur`=1, d → `note_dur`(초)). 0.5B 소형 LLM으로도 동작한다는 점은 판소리 규모에 현실적.
  - 주의: "Note constraint(연속 동일음 억제)"는 판소리의 의도적 지속음·떠는 소리와 충돌할 수 있으므로 장르별 규칙 재정의 필요. ms 길이만 쓰면 장단 박 구조가 소실되므로 박 단위 표현 병행 필요.

---

## 발전 흐름 분석

**1) 문제 정의의 이동: "음표 시퀀스 예측" → "정렬된 악보 생성"**
초기(Songwriter, LSTM-GAN)는 L2M을 seq2seq 또는 조건부 생성으로 보고 pitch·duration을 맞히는 데 집중했다. 그러나 정렬을 어떻게 다루느냐가 곧 성능·실용성을 좌우한다는 것이 점점 분명해졌다. 정렬 처리는 다음 단계를 거쳤다.
- **경계 label 예측**(Songwriter, 0/1 label + 포인터) →
- **attention에서 정렬 추론 + DP**(SongMASS; 정확도 62.6%, DP 없으면 15.7%) →
- **1:1로 단순화하고 다른 문제에 집중**(TeleMelody, pop-melody, ConL2M, ROC 기본값) →
- **표현에 정렬을 명시**(CSL-L2M의 `ALIGN` 토큰, SongComposer의 단어 접미사, SongGLM의 Word/Phrase ID, Meng의 `-` 멜리스마 토큰).

SongGLM ablation(2D encoding 제거 시 DA 90.20→83.57)과 SongComposer ablation(word-level MD 2.12 vs song-level 3.71)은 "**정렬은 학습시키는 것이 아니라 표현으로 보장하는 것**"이라는 결론을 수치로 뒷받침한다. 이 방향 전환은 결정적 정렬이 필요한 SVS(DiffSinger) 연동에 매우 유리하다.

**2) 데이터 부족에 대한 네 가지 해법**
- *Unpaired 사전학습*(SongMASS): 각 모달리티 이해는 개선되지만 상관 학습에는 한계가 있다고 TeleMelody가 비판.
- *중간 표현으로 분해*(TeleMelody의 template, pop-melody의 rhythm): 각 단계를 paired 없이 또는 더 구하기 쉬운 데이터(가사–오디오 forced alignment)로 학습. 분해 대가로 오류 누적과 다양성 저하.
- *Retrieval*(ROC): 학습은 멜로디 LM만 하고 조합은 규칙으로. DB 20%로도 품질 유지.
- *규모 확장 + 자동 데이터 파이프라인*(SongComposer 8K paired: 음원 분리→채보→MFA→DTW; SongGLM 20만 곡: MIDI 가사 이벤트; Meng 130만 문장): LLM 시대에는 "데이터를 어떻게 자동으로 만들 것인가"가 핵심 기여가 되었다.
판소리는 아직 첫 세 해법의 영역에 있으며, 마지막 해법의 "자동 파이프라인"만 선택적으로 빌려올 수 있다.

**3) 음악 지식 주입 위치의 변화: 입력 → 디코딩 → 사전학습 목적함수 → 후학습**
TeleMelody는 지식을 **template(입력)** 에, ReLyMe는 **decoding reward** 에, ROC는 **검색 필터·재순위** 에, SongGLM은 **사전학습 masking 전략(harmonized n-gram)** 에, Meng은 **선호 최적화(post-training)** 에 넣었다. 흥미롭게도 ReLyMe가 보인 "hard constraint는 품질을 망치고, 조건부 학습은 특정 지표만 올리며, soft 제약이 균형을 잡는다"는 관찰은 4년 뒤 Meng의 DPO/KTO(규칙 → 선호, 즉 soft한 정책 이동)로 이어진다. 즉 "규칙은 강제하지 말고 선호로 만든다"는 흐름이 일관된다.

**4) 제어(controllability)의 세분화**
제어는 없음(초기) → 전역·이산(TeleMelody의 tonality/chord, ConL2M의 전역 통계) → **시간에 따라 변하는 세밀한 제어**(CSL-L2M의 문장별 12개 속성 + in-attention, ρ=0.98) → **자연어 프롬프트 제어**(SongComposer의 text-to-song)로 발전했다. 다만 "mode"에 해당하는 개념은 시종 tonality(C major/A minor)나 key 24종에 머물러 있으며, 음 기능·선율형까지 포함한 선법 제어를 다룬 논문은 이 섹션에 없다.

**5) 해결되지 않고 지속되는 문제**
- *평가의 비교 불가능성*: PD/DD/MD가 사실상 표준이 되었지만 수치가 논문마다 크게 다르다. 같은 SongMASS의 PD가 자체 논문 57.00, TeleMelody 재현 34.32(EN), SongComposer 30.34, SongGLM 87.25, Meng 표 30.11로 보고된다. 데이터셋·문장/곡 단위·정의(overlap area vs cosine + 정규화)가 다르기 때문이다. ROC는 아예 GT 유사도 지표가 창의성을 못 잰다며 Dist/Ent와 주관평가를 택했다. 주관평가도 7~70명, 5점/10점 척도, 서로 다른 SVS(NiaoNiao, Synthesizer V, XStudioSinger, ACE Studio, 사내 vocoder)로 합성되어 **SVS 품질이 멜로디 평가에 섞인다**(LSTM-GAN 저자가 합성기의 고음 한계를 직접 언급).
- *멜리스마 데이터의 희소성*: 데이터상 one-to-many 비율은 약 10%(SongComposer)~20%(CSL-L2M, SongGLM)에 불과하다. 팝 기준에서도 소수 클래스이며, 멜리스마가 중심인 장르를 다룬 연구는 없다.
- *리듬 체계의 단일화*: TeleMelody, pop-melody, CSL-L2M, SongGLM 모두 **4/4·고정 템포**만 사용. 3연음을 넣은 SongGLM이 유일한 예외적 확장이다.
- *Pitch 체계의 단일화*: 모든 논문이 12평균율 MIDI 정수 pitch를 쓰고, 다수가 C major/A minor로 조옮김한다. 미분음·음 기능 표현은 전혀 없다.
- *언어 다양성*: 중국어(성조)와 영어(강세)뿐이다. ReLyMe·CSL-L2M·SongGLM의 운율–선율 관계는 언어별로 다시 정의해야 하며, 한국어를 다룬 논문은 없다.

---

## 우리 연구에 대한 시사점

**1) 출력 표현: DiffSinger 직결형 "음절 정렬 tuple"을 기본으로**
- 권장 형태(음절당 1개 이상의 note 이벤트):
  `(음절 or "-", pitch, 길이[장단 박 단위], 장단 위치, mode 기능 토큰[선택], 시김새 토큰[선택])`
  — Meng의 `-` 멜리스마 토큰, CSL-L2M의 `ALIGN`, SongGLM의 Word ID를 결합한 형태. 음절 ID·구절 ID를 별도 embedding으로 두면(2D alignment encoding) 정렬이 결정적으로 보장된다.
- DiffSinger 변환 규칙(예):
  - `note_seq`: 각 note의 pitch(쉼은 rest). `note_dur`: 박 단위 길이 × 장단 템포로 초 환산(SongComposer는 bpm, Meng은 ms를 직접 사용 — 두 방식 모두 장단 템포 정보가 필요).
  - `slur`: 같은 음절의 2번째 이후 note에 1(Songwriter의 경계 label, Meng의 `-`와 동일 정보).
  - `ph_seq`: 한국어 G2P로 음절을 초성/중성/종성 음소로 분해. **멜리스마에서 종성은 마지막 note에, 중성 모음은 slur note들에 걸쳐 유지**되도록 배치해야 한다. 이 규칙은 기존 L2M 논문 어디에도 없으므로 우리가 정의해야 한다.
  - 쉼표: Songwriter처럼 "쉼은 다음 음절에 귀속"으로 두고 SP/AP로 매핑. 판소리의 숨자리(호흡)는 AP로 구분할 가치가 있다.

**2) Mode 조건화: 세 층위를 동시에 쓰는 것이 바람직**
- *입력 조건*: TeleMelody식 template 토큰 또는 CSL-L2M식 in-attention의 **구간별(time-varying) mode·장단 조건**. 한 대목 안에서도 mode가 바뀌므로 전역 토큰(key 24종 방식)만으로는 부족하다.
- *디코딩 제약*: ReLyMe식 soft reward(mode 구성음, 종지음, 금지 진행). hard masking은 품질 저하 위험(ReLyMe 실험 결과).
- *후학습*: Meng식 규칙 기반 DPO/KTO로 "mode 위반·장단 길이 불일치·음역 이탈"을 줄인다. 인간 라벨 없이 선호 데이터를 만들 수 있다는 점이 판소리 규모에 결정적으로 중요하다.
- 공통 한계: 모든 선행연구의 "조성"은 pitch-class 집합 수준이다. 판소리 mode는 **음계 + 음별 기능(떠는음·꺾는음·평으로 내는 음 등) + 종지형 + 관용 선율형**의 결합이므로, "mode 기능 토큰"을 음표 속성으로 두는 것이 이 분야에 없는 새 기여가 될 수 있다.

**3) 시김새/멜리스마: note로 쓸 것인가, f0로 넘길 것인가**
- 선행 L2M은 모두 "멜리스마 = 여러 개의 이산 note"로 본다. 판소리 시김새 중 일부(꺾는 음, 미끄러지는 음)는 note로 쓸 수 있지만, 떠는 음(농음)이나 미분음 굴곡은 note로 쓰면 토큰이 폭증하거나 12평균율에 왜곡된다.
- 제안: **골격음(structural note) + 시김새 라벨**로 L2M 출력을 만들고, 실제 f0 굴곡은 DiffSinger의 pitch/variance 예측기가 시김새 라벨을 조건으로 렌더링하도록 역할을 나눈다. 이렇게 하면 L2M은 12평균율 MIDI 정수로도 충분하고, 미분음은 음향 단계에서 처리된다. DiffSinger 쪽 조건 입력 확장 여부는 별도 검토가 필요하다(이 섹션 논문들의 범위 밖).
- CSL-L2M의 "Align(음절당 음 수)" 같은 통계 노브로 **시김새 밀도**를 제어할 수 있게 하자. 평가는 SongGLM의 DA(음절당 음 수 분포 유사도)를 그대로 쓰되, 판소리에서는 분포가 팝(10~20% 멜리스마)과 크게 다를 것이므로 기준을 다시 잡아야 한다.

**4) 리듬: 4/4 마디 대신 장단 주기 좌표계**
- 모든 선행연구의 bar/position 토큰은 4/4를 가정한다. 판소리는 장단 주기(예: 진양조의 긴 주기, 중모리·중중모리의 12박, 자진모리의 3분박 4박 등) 안에서 사설을 배자하므로, **position = (장단 종류, 주기 내 박, 분박)** 으로 재정의해야 한다. SongGLM의 3연음 position 어휘가 가장 가까운 선례다.
- pop-melody식 **lyric→장단 배자(rhythm) → mode 조건 pitch** 2단계 분해를 1차 baseline으로 권장한다. 배자는 한국어 형태소·어절 경계(pop-melody의 POS 토큰 아이디어)와 강하게 연관될 것이다.

**5) 데이터 전략(판소리 규모 가정)**
- Paired(사설–채보 정렬) 데이터는 소량이라고 가정하고, (a) 사설 텍스트·무정렬 채보로 unpaired 사전학습(SongMASS), (b) 채보만으로 template/rhythm→melody를 self-supervised 학습(TeleMelody), (c) 관용 선율형 DB 검색(ROC), (d) 규칙 기반 선호 정렬(Meng)을 조합한다.
- 음원 → 음원 분리 → 가창 채보 → 한국어 forced alignment(MFA) → DTW 정렬(SongComposer 파이프라인)으로 완창 음원에서 데이터를 만들 수 있다. 다만 판소리 발성·시김새가 채보와 forced alignment 정확도를 크게 떨어뜨릴 가능성이 높으므로, pop-melody처럼 **자동 정렬 + 소량 수동 보정 후 fine-tuning** 체계를 처음부터 계획하자.
- 소형 LLM(0.5B, Meng) + 텍스트 tuple 포맷 + 메타 프롬프트("계면조, 중모리")가 구현 비용 대비 가장 현실적이다.

**6) 평가 설계**
- 선행연구의 PD/DD/MD는 논문 간 비교가 불가하므로 **우리 데이터에서 baseline을 직접 재현**해 비교해야 한다.
- 추가할 지표: mode 일치율(학습된 mode 분류기 또는 규칙 기반 판정; TeleMelody TA의 확장), 장단 주기 길이·배자 일치율(RA/AA 확장), 음절당 음 수 분포(DA), 규칙 위반 빈도(Meng), Spearman ρ 기반 제어성(CSL-L2M).
- 주관평가는 반드시 **동일한 DiffSinger 모델로 렌더링**해 SVS 품질 변수를 고정하고, 판소리 전공자(소리꾼·고수)를 평가자로 포함해야 한다. 선행연구의 평가자는 대부분 팝 음악 배경이다.

**7) 열린 문제(이 섹션에서 다뤄지지 않은 것)**
- 선법(mode)을 음 기능·선율형 수준에서 모델링한 L2M: 없음.
- 멜리스마/장식음이 다수인 장르의 L2M과 그 평가 기준: 없음.
- 비서구 리듬 주기(장단)와 비평균율 pitch 표현: 없음.
- 한국어 가사의 운율–선율 관계 정식화(ReLyMe의 tone·SongGLM의 stress에 대응하는 것): 없음.
- L2M 출력과 SVS 입력(음소 배치, 종성 처리, slur)의 형식적 인터페이스 정의: 모든 논문이 외부 SVS에 맡기고 다루지 않음. **우리 연구의 기여 지점이 될 수 있다.**
