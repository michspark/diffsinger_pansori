# D. Singing Voice Synthesis (SVS) 모델·SVS 데이터셋·SVS용 MIDI/Note Transcription 요약

이 섹션은 판소리 mode-aware lyrics-to-MIDI(L2M) 모델의 **하류(downstream) 소비자**인 SVS 시스템이 "무엇을 입력으로 기대하는가"를 정리한다. 모델 측면에서는 2019년 한국어 end-to-end SVS(Lee et al.)에서 출발해 diffusion acoustic model(DiffSinger), VITS 기반 완전 end-to-end(VISinger/VISinger 2), 실제 악보(realistic music score)를 직접 받는 RMSSinger까지, **입력 score의 표현 단위가 frame → phoneme → word/note-type 수준으로 이동**하는 흐름을 보인다. 데이터셋 측면에서는 한국어 포함 소규모 단일 가수 corpus(CSD)에서 phoneme 경계·slur 표기를 갖춘 Opencpop, 다가수·SATB의 M4Singer, 9개 언어·6개 가창 기법(technique) 라벨·realistic score를 갖춘 GTSinger로 확장되었다. 마지막으로 ROSVOT은 사람이 하던 note annotation을 자동 transcription으로 대체해 "녹음 → MIDI → SVS 학습" 파이프라인을 닫았으며, 이는 판소리 MIDI 데이터 부트스트래핑에 직접적인 템플릿이 된다.

> 주의: 아래 수치는 모두 각 논문 본문(.md 변환본)에 실제로 등장한 값만 사용했다. 변환 과정에서 수식은 대부분 소실되었고(DiffSinger, Lee 2019, VISinger 등), 일부 표(M4Singer Table 1의 체크 표시, ROSVOT Table 1 헤더, GTSinger 그림/표 레이아웃)는 깨져 있어 해당 부분은 본문 서술로 보완했다.

---

## 연도별 발전 타임라인

| 연도 (최초 공개) | 논문 (모델/데이터셋) | 학회 | 핵심 기여 | 이전 연구 대비 개선점 |
|---|---|---|---|---|
| 2019 (arXiv 1908.01919) | Adversarially Trained End-to-end **Korean SVS** (Lee et al.) | Interspeech 2019 | DCTTS 기반 mel-synthesis + super-resolution(mel→linear) 구조, phonetic enhancement masking, 텍스트·피치 local conditioning, conditional adversarial training | vocoder feature(WORLD 등) 예측 방식의 vocoder 상한 한계를 벗어나 linear spectrogram을 직접 생성; 약 2시간의 적은 한국어 데이터로 학습 |
| 2020 | **CSD** (Children's Song Dataset) | ISMIR 2020 LBD | 한국어 50곡 + 영어 50곡, 각 2개 key, MIDI·가사의 수동 시간 정렬 | 기존 공개 데이터(NUS-48E, Kara1k)에 없던 가사 시간 정보·멜로디 제공; 한국어를 포함한 공개 SVS 데이터 |
| 2021 (arXiv 2105.02446) | **DiffSinger** | AAAI 2022 | 최초의 diffusion 기반 SVS acoustic model, shallow diffusion mechanism + boundary predictor | L1/L2 손실의 over-smoothing, GAN의 학습 불안정 문제 해소; naive diffusion 대비 45.1% 추론 가속 |
| 2021 (arXiv 2110.08813) | **VISinger** | ICASSP 2022 | VITS 기반 완전 end-to-end SVS, frame prior network + F0 predictor, note-normalized duration predictor | acoustic model–vocoder 2단계 간 train/inference mismatch 제거; 2단계 시스템보다 작은 모델로 더 높은 음질 MOS |
| 2022 (arXiv 2201.07429) | **Opencpop** | Interspeech 2022 | 100곡 5.2시간 중국어 corpus, note pitch/경계, phoneme·syllable·word 경계, **slur indicator** 수동 주석 | OpenSinger/PopCS처럼 F0에서 대략 추출한 pitch가 아닌, 수동 정렬된 musical score 제공; melisma를 phoneme 반복 + slur 플래그로 명시 |
| 2022 | **M4Singer** | NeurIPS 2022 D&B | 20명(SATB) 700곡 29.77시간, 수동 정렬 + 수동 작곡된 score, SVS/CSV/SVC/AMT 4개 벤치마크 | Opencpop(단일 가수)의 규모·다양성 한계 극복; score–F0 간 큰 괴리를 실험으로 정량화 |
| 2022 (arXiv 2211.02903) | **VISinger 2** | Interspeech 2023 | DDSP식 harmonic + noise synthesizer를 decoder에 통합, 44.1kHz 생성 | VISinger의 text-to-phase 문제, glitch artefact, 24kHz 제약 해결; 파라미터 약 30% 감소(25.7M) |
| 2023 | **RMSSinger** | Findings of ACL 2023 | realistic music score(grace/slur/rest note type) 직접 입력, word-level 모델링, 최초의 diffusion 기반 pitch 모델(P-DDPM) | phoneme duration 수동 주석과 phoneme-level mel-note 정렬 불필요; 작곡가가 쓰는 "규칙적인" 악보로 합성 가능 |
| 2024 | **ROSVOT** | ACL 2024 | 강건한 note-level AST(U-Net + Conformer, attention pitch decoder, word boundary 조건), annotation→SVS 학습 파이프라인 | 기존 AST 대비 COnPOff F1 대폭 향상(clean 77.4 vs 65.8); 자동 주석만으로 SVS 학습 가능함을 실증 |
| 2024 (arXiv 2409.13832) | **GTSinger** | NeurIPS 2024 D&B | 9개 언어(한국어 포함), 20명, 80.59시간, 6개 technique의 phoneme-level 라벨 + 통제 비교(control/technique group), realistic score(musicxml), paired speech | 다국어·technique 제어·realistic score를 동시에 갖춘 최초 규모의 corpus; ROSVOT을 score 작성 파이프라인에 활용 |

---

## 논문별 핵심 정리

### 1. Adversarially Trained End-to-end Korean Singing Voice Synthesis System (2019, Interspeech 2019) — `2019_lee_korean-singing-voice-synthesis.md`

- **문제 설정 / 동기**
  - 기존 DNN/LSTM/WaveNet 기반 SVS는 vocoder feature를 예측하므로 vocoder 성능이 상한이 된다. linear spectrogram을 직접 생성하는 end-to-end 구조가 바람직하지만 모델 복잡도와 데이터 요구량이 커진다.
  - 공개 한국어 가창 데이터셋이 없어 적은 데이터(약 2시간)로 학습 가능한 구조가 필요했다.
- **핵심 방법**
  - 구조: (1) DCTTS를 개조한 **autoregressive mel-synthesis network**(text encoder + pitch encoder, pitch는 local conditioning), (2) mel → linear spectrogram **super-resolution network**, (3) projection discriminator와 R1 regularization을 쓰는 conditional GAN. 파형은 Griffin-Lim으로 복원한다.
  - **Phonetic enhancement masking**: 텍스트만 입력받는 mask decoder가 formant 형태의 mask를 만들고, mel decoder 출력에 element-wise로 곱한다. 논문 분석상 mask는 spectral envelope(filter), 나머지는 harmonic/F0(source)를 담당하도록 비지도로 분리된다.
  - **입력 score 형식(중요)**: MIDI note 1개당 음절 1개를 **수동 정렬**한다. 텍스트는 **frame-level** 배열로 만든다. 한국어 음절을 초성(onset)·중성(nucleus)·종성(coda)으로 분해한 뒤, **초성은 note의 첫 frame, 종성은 마지막 frame, 나머지 전부는 중성**에 할당한다. 실제 phoneme 타이밍을 반영하지 않으며, 넓은 receptive field의 conv가 이를 처리한다고 경험적으로 주장한다. 피치는 frame마다 MIDI pitch number를 할당한다. 별도 F0 입력, slur 개념은 없다.
  - 데이터: 한국 가요 60곡을 여성 전문 보컬 1인이 반주에 맞춰 불렀고, MIDI를 녹음에 맞춰 수동 재정렬했다. 무음 제외 약 2시간이며 train/val/test는 49/1/10곡이다. 22,050Hz를 사용했다.
- **주요 결과**
  - 생성음에서 WORLD로 F0를 추출해 입력 pitch와 frame 단위로 비교: 전체 기법 적용 model5의 F1 **0.846**(precision 0.872, recall 0.821). 실제 녹음(Ground)은 0.798이다.
  - MOS(한국어 원어민 19명, 20샘플): model5 발음 정확도 **3.23**, 음질 **3.37**, 자연성 **3.07**. baseline(model1)은 2.29/2.32/2.11, Ground는 4.90/4.74/4.85다.
  - 발음 정확도는 model2–3 비교를 제외한 모든 비교에서 유의미하게 향상되었다. 음질은 adversarial training(method 3)에서만 유의미하게 향상되었다.
- **한계**
  - 단일 가수, 약 2시간, 가요 장르에 한정된다. Griffin-Lim 복원으로 음질 상한이 낮다(MOS 3점대).
  - 음소 타이밍을 규칙(초성 = 첫 frame, 종성 = 마지막 frame)으로 고정해 실제 발음 타이밍과 어긋난다.
  - 한 음절이 여러 음높이에 걸치는 경우(melisma) 처리 방식은 논문에 기술되지 않았다.
- **판소리 mode-aware L2M → DiffSinger 관점 시사점**
  - **한국어 음절 → 초/중/종성 분해 후 "중성이 note 대부분을 차지"한다는 가정**은 판소리의 긴 melisma(한 음절의 모음을 길게 끌며 여러 음을 오가는 방식)에서도 유효한 출발점이다. 종성을 마지막 note 끝에 두는 규칙은 Opencpop식 "모음 phoneme 반복 + slur"와 결합할 수 있다.
  - frame-level pitch ID만으로 조건화하는 방식은 시김새(떠는 소리·꺾는 소리 등)를 표현할 수 없다. L2M 출력에는 note 이상의 정보(ornament 또는 F0)가 필요하다.

---

### 2. Children's Song Dataset for Singing Voice Research (2020, ISMIR 2020 LBD) — `2020_choi_childrens-song-dataset.md`

- **문제 설정 / 동기**
  - 딥러닝 SVS에는 멜로디·가사와 정렬된 녹음이 필요하지만 저작권 문제로 공개 데이터가 드물다.
  - NUS-48E, Kara1k에는 가사 시간 정보와 멜로디가 없고, Sinsy는 일본어 전용이다. 저작권을 피하려고 동요를 선택했다.
- **핵심 방법 (데이터셋 사양)**
  - **규모**: 한국어 50곡 + 영어 50곡. 각 곡을 3–5 반음 차이의 **2개 key**로 녹음해 총 **200개 녹음**이다. 25곡은 두 언어 모두로 녹음했다(같은 서양 멜로디에 한국어 가사).
  - **가수**: 한국인 여성 전문 팝 가수 1명. 의도적으로 "plain" 스타일로 불러 표현 기법을 억제했다.
  - **포맷**: WAV 44.1kHz/16bit, 음역 F3–F5.
    - MIDI: **monophonic MIDI**로, expression·control change를 포함하지 않는다.
    - 가사: **grapheme 수준 plain text**. 영어 가사는 grapheme + phoneme 수준이다. 한국어 곡 속 영어 단어는 한글 음절로 표기했다.
  - **주석 규칙("1 음절 = 1 note" 가정)**
    - note 시작부의 상승 피치는 해당 note에 포함한다.
    - 음절의 끝을 note offset으로 둔다.
    - 짧은 쉼의 숨소리는 note 경계로 보지 않는다.
    - vibrato는 하나의 지속 note로 처리한다.
    - 한 음절이 여러 음높이로 불리면 **별도 note로 나누고, 음절을 복제해 note마다 음절 1개를 맞춘다**.
  - 별도 phonetic alignment는 넣지 않았다. note onset/offset을 음절 타이밍으로 쓴다.
  - 참고로 header의 relevance_note에 있는 "timing CSV"와 "한국어 phoneme 주석"은 본문에서 확인되지 않는다(본문 기준으로 한국어는 grapheme 수준만 있다).
- **주요 결과**
  - 데이터셋 소개 LBD라 정량 실험은 없다.
  - 응용으로 이 데이터의 한국어 세트로 학습한 auto-regressive BEGAN 기반 한국어 SVS(ICASSP 2020)를 언급하며, "note, onset/offset, 가사 텍스트가 가창 모델링의 최소 요건"이라고 가정한다.
  - 총 시간은 CSD 본문에 없다. GTSinger Table 1은 CSD를 4.86시간, 2개 언어, 1명으로 기재한다.
- **한계**
  - 단일 가수, 동요 장르, 표현 기법을 억제한 창법이다.
  - 한국어 phoneme 수준 정렬이 없고 expression 정보가 없다.
- **판소리 L2M 관점 시사점**
  - **"음절이 여러 음높이에 걸치면 note를 나누고 음절을 복제한다"**는 규칙은 판소리 melisma를 MIDI로 옮길 때 가장 단순한 기준선이다. 다만 복제 방식은 "같은 음절의 연속"과 "같은 글자의 새 음절"을 구분하지 못하므로, slur 플래그(Opencpop)나 note type(RMSSinger)을 함께 써야 한다.
  - "vibrato = 단일 note", "시작부 상승 피치 = note 내부"라는 규칙은 **떠는 소리·밀어 올리는 소리 같은 시김새를 note 수준에서 지우는 결정**이다. 판소리에서는 이 정보를 별도 층(ornament 라벨 또는 F0)으로 보존해야 한다.
  - 공개 한국어 SVS 데이터 중 하나로, 한국어 G2P/phoneme 정렬 파이프라인을 사전 검증하는 데 쓸 수 있다.

---

### 3. DiffSinger: Singing Voice Synthesis via Shallow Diffusion Mechanism (2021 arXiv / AAAI 2022) — `2022_liu_diffsinger.md`

- **문제 설정 / 동기**
  - 기존 singing acoustic model은 L1/L2 손실로 학습해 단봉 분포 가정 때문에 over-smoothing이 생긴다. GAN 방식(Lee 2019, HiFiSinger 등)은 discriminator가 불안정하다.
  - 저자들은 diffusion model로 안정적 학습과 사실적인 mel 생성을 동시에 노린다.
- **핵심 방법**
  - **구조**: score encoder → (보조) auxiliary decoder(FastSpeech 2식 FFT decoder, L1 학습) + **denoiser**(non-causal WaveNet 구조, dilation 없는 conv 20층, C = 256). diffusion 단계 수 T = 100이다.
  - **Shallow diffusion**: auxiliary decoder가 만든 흐린 mel(M̃)을 diffusion step k까지 noise화한 뒤, 거기서부터 k 단계만 역확산한다. 충분히 큰 step에서 GT mel과 M̃의 diffusion 궤적이 교차한다는 관찰에 근거한다. k는 **boundary predictor**(M_t와 M̃_t를 구분하는 ResNet 분류기)로 자동 결정되며 k = 54다.
  - **입력 score 형식(중요, 논문 기준)**: 각주에 따르면 "A music score consists of lyrics, pitch and duration". encoder는 다음 세 부분으로 이루어진다.
    - lyrics encoder: **phoneme ID** 임베딩 + Transformer.
    - length regulator: **duration 정보**로 phoneme 시퀀스를 mel 길이까지 확장.
    - pitch encoder: **pitch ID** 임베딩(lookup table 크기 300).
    - 둘을 더해 condition E_m을 만든다.
  - 실제 PopCS 실험에서 duration은 **MFA로 얻은 phoneme-level 정렬**, pitch는 **Parselmouth로 원 파형에서 추출한 F0**다(부록 Fig. 6 encoder 그림의 입력도 "F0", "Duration", "Lyrics"). 즉 논문의 주 실험은 **GT F0와 GT phoneme duration을 조건으로 받는 설정**이며, MIDI note pitch나 slur 입력은 논문 본문에 없다.
  - 저장소에 "MIDI-to-Mel(F0 예측/조건 없는 버전 포함)" 추가 코드가 있다고만 언급한다.
  - **데이터 PopCS**: 여성 가수 1인, 중국 팝 117곡, 약 5.89시간, 24kHz/16bit. 공개 시 1,651개 조각(대부분 10–13초)으로 재분할했다. pypinyin으로 phoneme을 만들며 phoneme vocab은 61개다.
  - **Vocoder**: F0 기반 source excitation을 추가 조건으로 받도록 수정한 Parallel WaveGAN이다.
- **주요 결과 (PopCS, MOS 18명)**
  - DiffSinger **3.85±0.11**. GAN-Singer 3.74, FFT-Singer 3.67, DiffSinger Naive 3.71, FFT-NPSS(WORLD) 1.75, GT(Mel+PWG) 4.04, GT 4.30.
  - Shallow diffusion: RTF 0.191 vs 0.348(**45.1% 가속**). 제거 시 CMOS −0.500. k = 25 사용 시 −0.053. 층 수 L = 10/30이면 −0.293/−0.445.
  - TTS 확장(DiffSpeech, LJSpeech): MOS 3.92로 FastSpeech 2(3.68), Glow-TTS(3.69)보다 높다.
  - 파라미터 26.744M(SVS)다.
- **한계**
  - 단일 가수·단일 언어(중국어) 평가에 그친다.
  - 주 실험이 GT F0·GT duration 조건이어서 **score만으로 prosody를 생성하는 능력은 이 논문에서 평가되지 않았다**. 이후 M4Singer 벤치마크에서 DiffSinger의 F0 오차가 크다는 점이 드러난다(아래 M4Singer 참조).
  - vocoder가 별도로 필요하다(저자들은 vocoder 없는 직접 합성을 future work로 든다).
- **판소리 L2M → DiffSinger 관점 시사점**
  - **DiffSinger 논문판 인터페이스는 "phoneme 시퀀스 + phoneme duration + frame-level pitch(F0)"**다. 따라서 L2M이 note만 출력하면 (a) note → phoneme duration 분배와 (b) note → F0 곡선 생성(pitch 모델)이라는 두 단계가 추가로 필요하다. 시김새를 F0에 실어 보내기에는 F0 조건 방식이 오히려 유리하다(note 양자화 손실이 없다).
  - 실제로 사용할 DiffSinger 구현(원 저장소의 MIDI 버전 또는 다른 포크)의 정확한 입력 필드는 **이 논문에 기술되어 있지 않으므로 코드에서 확인해야 한다**. 아래 Opencpop 형식이 이 섹션에서 가장 구체적인 note-level 사양이다.

---

### 4. VISinger: Variational Inference with Adversarial Learning for End-to-End SVS (2021 arXiv / ICASSP 2022) — `2022_zhang_visinger.md`

- **문제 설정 / 동기**
  - 2단계(acoustic model + neural vocoder) 시스템에서는 vocoder가 GT mel로 학습되고 추론 시에는 예측 mel을 받는 **train/inference mismatch**가 생긴다.
  - VITS를 그대로 가창에 쓰면 phoneme-level prior로는 가창의 풍부한 frame 변화를 표현하지 못해 발음 오류가 발생한다.
- **핵심 방법**
  - **구조**: VITS를 따르는 CVAE 구성으로, posterior encoder(linear spectrum → z), prior encoder, HiFi-GAN식 decoder + MPD/MSD discriminator로 이루어진다. CTC 손실을 쓰는 phoneme predictor를 추가했다.
  - **Prior encoder 개선**
    1. Length Regulator + **frame prior network**로 frame-level 평균/분산을 만든다.
    2. **F0 predictor**(FFT 6블록, LF0 손실)가 frame prior를 유도한다.
    3. **note normalization**: duration predictor가 phoneme 길이 자체가 아니라 *phoneme duration / note duration 비율 r*을 예측하고, r × d_N으로 frame 수를 구한다.
  - **입력 score 형식(중요)**: score를 가사·note duration·note pitch로 정의한다.
    - 가사 → **phoneme 시퀀스**.
    - **note duration = 각 note의 frame 수**.
    - **note pitch = MIDI 표준 Pitch ID**.
    - note duration과 note pitch 시퀀스를 **phoneme 시퀀스 길이로 확장**해 phoneme-level의 3개 시퀀스를 text encoder(FFT 6블록)에 넣는다.
    - 학습 시 LR에는 GT phoneme duration(전문가 수동 주석)을 쓴다. F0 predictor 학습에는 GT F0가 필요하다.
    - slur 표기는 논문에 언급되지 않는다.
  - **데이터**: 여성 가수 1인, 100곡, 4.7시간, 48kHz → 24kHz. phoneme duration은 수동 라벨이며 약 5초 단위 2,616개 조각이다(2,496/16/104 분할). 논문은 이 데이터셋을 Opencpop으로 명명하지 않는다.
- **주요 결과 (MOS 10명, 30샘플)**
  - VISinger: 음질 **3.93**, 자연성 **3.76**, F0 MAE **13.69**, Dur MAE **4.73**, 36.50M 파라미터.
  - FastSpeech+WaveRNN(fine-tuned)은 3.82/3.79/13.89/9.94(41.58M), FastSpeech+HiFiGAN(fine-tuned)은 3.85/3.75. 원본 VITS는 3.41/3.10/15.34/6.55, Recording은 4.38/4.32.
  - Ablation: frame prior network 제거 시 3.30/2.78, F0 predictor 제거 시 3.80/3.58. VITS flow 4→8층으로는 3.52/3.19에 그쳐 frame prior network가 필요함을 보였다.
  - note normalization이 phoneme duration 편차 분포를 좁힌다(Fig. 3, 정성).
- **한계**
  - 단일 가수·중국어이며 24kHz다.
  - 후속 VISinger 2가 지적하듯 text-to-phase 학습과 glitch 문제가 있다.
  - 자연성은 2단계 시스템과 비슷한 수준이다.
- **판소리 L2M 관점 시사점**
  - **"note duration을 phoneme들에 비율로 분배"하는 note normalization**은 L2M이 note-level duration만 출력해도 SVS 쪽에서 phoneme 길이를 안정적으로 복원할 수 있다는 근거다. 다만 판소리의 긴 melisma 음절에서는 자음/모음 비율 분포가 가요와 크게 다를 것이므로 재학습이 필요하다.
  - 입력이 MIDI 정수 Pitch ID이므로 **12평균율 밖의 판소리 음높이(미분음)를 note 입력만으로는 전달할 수 없다**. F0 predictor 또는 외부 F0 조건이 필요하다.

---

### 5. Opencpop: A High-Quality Open Source Chinese Popular Song Corpus for SVS (2022, Interspeech 2022) — `2022_wang_opencpop.md`

- **문제 설정 / 동기**
  - OpenSinger·PopCS 같은 중국어 가창 데이터에는 정확한 musical score가 없어 F0에서 대략적인 pitch를 계산해야 했다.
  - 가수가 악보와 정확히 일치하게 부르지 않으므로 녹음 기준으로 score를 재주석해야 한다.
- **핵심 방법 (데이터셋 사양)**
  - **규모**: 중국 팝 100곡, 여성 전문 가수 1명, 44.1kHz/24bit, 약 **5.2시간**. 최종 **3,756 utterance**이며 train은 95곡 3,550개, test는 5곡 206개다. 8초를 넘는 utterance는 SP 경계나 prosodic 경계에서 재분할했다.
  - **선곡**: 중국어 외 문자가 있는 곡을 제외하고, 드문 BPM과 드문 phoneme을 우선 선택했다. BPM은 40–130이며 모든 중국어 phoneme을 포함한다(최소 빈도 "iong"이 25회).
  - **주석 파이프라인**
    1. Logic Pro로 오디오에서 예비 MIDI를 자동 생성한 뒤 전문 주석자가 수정했다.
    2. MFA 예비 정렬 후 Praat에서 phoneme 경계를 수동 확정했다.
    3. **note 경계를 syllable 경계에 맞춰 재조정**했다(1 syllable 경계 = pitch 경계).
  - **주석 항목**: note pitch, note 경계, phoneme·syllable·word·utterance 경계, **slur 여부 indicator**, 숨소리(AP)·무음(SP).
  - **Score 표현(Fig. 2, 사실상 note-level SVS 입력의 표준 예시)**: 각 행은 (a) 한자, (b) 음절(pinyin), (c) note(B3, G#4, rest 등), (d) duration(초), (e) phoneme, (f) is_slur(1 = slur)다. **slur 때문에 phoneme이 반복된다**. 예를 들어 "wang"의 모음 "ang"이 두 번째 note에 한 번 더 나타나고 그 note의 is_slur = 1이다. "rest" note는 SP/AP에 대응한다.
  - **Baseline SVS 입력**: FastSpeech 2를 수정했다(energy/pitch 예측 없음).
    - encoder 입력은 **phoneme embedding + note embedding의 concat**이다.
    - duration predictor 입력은 phoneme embedding에 **note duration, slur indicator, note 내 phoneme 위치, note 내 phoneme 수**를 concat한 것이다.
    - phoneme-level 손실에 note-level duration 손실을 추가했다.
    - CpopSing = Conformer 블록 + sub-frequency·multi-length adversarial loss, vocoder는 HiFi-GAN(22,050Hz, 80 mel, 12.5ms shift)이다.
- **주요 결과 (Table 1)**
  - CpopSing: F0-RMSE **27.58**, F0-PCC **0.904**, duracc **0.879**, MOS **3.70**(예측 duration) / **3.76**(GT duration).
  - CFSing: 26.72 / 0.903 / 0.884 / 3.67 / 3.73. TFSing: 29.99 / 0.893 / 0.885 / 3.45 / 3.51. Ground Truth MOS 4.51.
  - 저자들은 학습 분포의 꼬리(long-tail) 음높이를 baseline이 잘 처리하지 못함을 관찰했다.
- **한계**
  - 단일 여성 가수, 중국 팝이다.
  - 수동 주석 비용이 크다(전문가 MIDI 수정 + Praat 경계).
  - note를 syllable 경계에 강제로 맞추면서 악보 원래의 규칙적인 duration이 훼손된다(이 점은 RMSSinger와 GTSinger가 비판한다).
  - technique·스타일 라벨이 없다.
- **판소리 L2M 관점 시사점**
  - **L2M 출력의 1차 목표 포맷으로 가장 구체적인 사양**이다. 최소한 `[음절/글자, phoneme 시퀀스, note pitch(MIDI), note duration(초), is_slur, rest(SP/AP)]`를 note 단위로 낼 수 있어야 한다.
  - 판소리 melisma는 "같은 음절의 마지막 모음 phoneme을 note 수만큼 반복 + 두 번째 note부터 is_slur = 1"로 그대로 대응된다.
  - duration predictor가 "note 내 phoneme 위치·수"를 쓰므로, 한국어 종성(받침)이 melisma의 어느 note에 붙는지(마지막 note 끝) 규칙을 L2M 출력 단계에서 일관되게 정해야 한다.
  - long-tail pitch 문제는 판소리처럼 음역과 선법 분포가 가요와 다른 데이터에서 더 심해질 수 있다.

---

### 6. M4Singer: A Multi-Style, Multi-Singer and Musical Score Provided Mandarin Singing Corpus (2022, NeurIPS 2022 D&B) — `2022_zhang_m4singer.md`

- **문제 설정 / 동기**
  - 중국어 SVS corpus는 저품질(DeepSinger 크롤링), 소규모(PopCS, Opencpop: 단일 가수), score 부재(OpenSinger) 가운데 하나의 문제를 안고 있다.
  - 고품질, 다가수, 다스타일, 풍부한 score 정보를 모두 갖춘 corpus가 필요하다.
- **핵심 방법 (데이터셋 사양)**
  - **규모**: **20명**(남 10, 여 10; Soprano 3, Alto 7, Tenor 7, Bass 3), **700곡**, **29.77시간**, **20,942 utterance**(대부분 3–10초), 44.1kHz/24bit, 무반주다. 가수들은 vibrato·portamento 등 기법과 감정을 넣어 불렀다.
  - **음역**: MIDI 35(B1)–78(F#5). 남성은 주로 40–60, 여성은 55–75다.
  - **정렬**: pypinyin + MFA로 coarse 정렬(TextGrid)한 뒤 Praat로 수동 보정했다. 보정 항목은 경계, 오가사, 다음자(polyphonic) 발음, 숨/무음, "noise"다. 성모 21개를 모두 포함하고, 운모는 35개 중 34개("ueng" 결여)다.
  - **Score 작성**: Parselmouth F0를 word 경계 내에서 평균해 rough MIDI를 만들고, F0 곡선을 따른 **fine-grained MIDI**를 참조용으로 함께 생성했다. 전문 주석자 20명이 자체 개발 소프트웨어로 pitch를 확정하고 **glissando를 주석**했으며, 한 단어 안에서 key가 바뀌면 **note를 분할**했다. 추가 전문가 5명이 25%를 검수했다.
  - **동기 실험(Fig. 2)**: note pitch와 실제 F0 사이에 vibrato·가창 기법 때문에 큰 차이가 있음을 보이고, score를 녹음에 맞춰 수동 작곡해야 하는 이유로 제시했다.
  - **접근**: CC BY-NC-SA 4.0이며, 생체정보 위험 때문에 사설 서버에 두고 신청 심사를 거친다.
- **주요 결과 (벤치마크)**
  - **Score-based SVS**(4명 8곡 test, HiFi-GAN):
    - DiffSinger MOS-Q **3.92**, MOS-P **3.72**, F0-MAE **8.9990**, V/UV Acc 0.9406.
    - **w/ GT F0**: 3.97 / **4.02** / **1.7061** / 0.9856.
    - FFT-Singer 3.52 / 3.57 / 8.1011, GAN-Singer 3.68 / 3.62 / 8.5263. GT는 4.52 / 4.47이다.
    - 생성 모델이 음질은 크게 올리지만 과도한 떨림·음이탈("prosody oscillation")로 MOS-P가 기대보다 낮다. **GT F0를 주면 음질보다 prosody가 훨씬 크게 개선**된다. 저자들은 "coarse note → fine F0를 만드는 중간 prosody 모듈"을 제안한다.
  - **CSV**(PPG 기반 pitch 수정): Score-Based MOS-P 3.63, MOS-S 3.62. F0-Based는 3.51 / 3.58이다.
  - **SVC**(15분 적응): pitch shift를 적용하면 이성 간 변환 MOS-P가 3.12 → 3.67(여성 타깃, 남성 source score)로 개선된다.
  - **AMT**(VOCANO, 8시간 학습/2시간 test, onset tolerance 100ms): F1(onset) **0.7794**, F1(offset) 0.8206, F1(note) **0.5060**. bass 0.4338, soprano 0.5242로 극단 음역에서 낮다.
- **한계**
  - 저자 명시 사항: 주석자 청각의 주관성에 따른 duration/pitch 미세 편차, note pitch의 long-tail 분포, 생체정보 위험.
  - 중국어 단일 언어다. technique 라벨은 glissando 외에 없다.
  - 여전히 fine-grained score(경계에 맞춰 조정된 note)다.
- **판소리 L2M 관점 시사점**
  - **"note pitch ≠ F0" 문제가 prosody 품질의 병목**이라는 정량 근거를 제공한다(GT F0 사용 시 MOS-P 3.72 → 4.02, F0-MAE 8.9990 → 1.7061). 시김새가 핵심인 판소리에서는 이 간극이 훨씬 클 것이므로, **L2M(note) → ornament/F0 렌더러 → DiffSinger**의 중간 단계 설계가 정당화된다.
  - "긴 음절 안에서 key가 바뀌면 note를 분할한다"는 규칙과 glissando 주석은 판소리 melisma와 시김새 주석 지침의 직접적인 선례다.
  - 가수·음역(SATB)과 스타일을 분리한 설계는 판소리의 **명창(가수) / 바디(유파) / 조(mode)**를 분리된 조건으로 다루는 데 참고가 된다.
  - VOCANO 기반 AMT의 F1(note) 약 0.51은 2022년 시점 자동 채보로는 SVS용 주석이 불충분했음을 보여 준다(→ ROSVOT의 동기).

---

### 7. VISinger 2: High-Fidelity End-to-End SVS Enhanced by DSP Synthesizer (2022 arXiv / Interspeech 2023) — `2023_zhang_visinger2.md`

- **문제 설정 / 동기**: VISinger에는 세 가지 문제가 있다.
  1. **text-to-phase**: posterior z에 위상 정보가 섞여 prior가 텍스트로부터 위상을 예측해야 하고, 이것이 발음 오류로 이어진다.
  2. **glitch**: 유성 구간 harmonic의 급변 artefact.
  3. 24kHz 한계.
- **핵심 방법**
  - **Decoder**: DDSP식 **harmonic synthesizer**(F0의 정수배 사인파 합, 진폭 H_k)와 **noise synthesizer**(균일 위상 + 예측 진폭 스펙트럼 N의 iSTFT)가 z로부터 주기·비주기 신호를 만든다. 두 합성 신호를 downsample net을 거쳐 **HiFi-GAN의 조건**으로 넣는다. 두 synthesizer 모두 진폭만 받으므로 z에서 위상 정보가 제거된다.
  - Discriminator는 MRSD(UnivNet) + MPD/MSD다. 파라미터를 줄이려고 flow를 제거했다.
  - **Prior encoder / 입력**: FastSpeech 구조로 music score를 입력받는다. 별도 FastSpeech가 **F0와 mel을 예측**하고(auxiliary feature), 예측 mel이 frame-level prior를 유도한다.
  - **F0 처리**: 학습 시 harmonic synthesizer에는 **GT F0(Harvest 추출)**, 추론 시 **예측 F0**를 넣는다.
  - **Duration predictor**: XiaoiceSing 방식으로 **phoneme duration과 note duration을 동시에 예측**한다.
  - score 필드의 상세 정의(slur 처리 등)는 본문에 따로 기술되지 않았고, "Opencpop의 사전 정의 분할을 따른다"고만 되어 있다.
  - **데이터**: Opencpop(100곡 5.2시간, train 3,550 / test 206). 본문에는 녹음 사양이 44.1kHz/16bit로 기재되어 있다(Opencpop 논문은 24bit라고 함).
- **주요 결과 (MOS 10명, 30샘플)**
  - 44.1kHz: VISinger 2 MOS **3.81**, F0 RMSE 26.7, Dur RMSE **2.7**. RefineSinger는 2.85 / 39.1 / 2.8이다.
  - 22kHz: VISinger 2 **3.69**, F0 RMSE **26.0**. VISinger는 3.46 / 33.7, CpopSing은 2.97 / 28.5다.
  - 파라미터는 **25.7M**으로 VISinger 36.5M, CpopSing 137.5M보다 작다.
  - Ablation(44k): 전체 3.96, auxiliary mel 제거 3.85, **DSP synthesizer 제거 3.02**.
- **한계**
  - 단일 가수·중국어(Opencpop)에서만 평가했다. 추론 시 F0 예측 품질에 의존한다.
  - 표현 기법 제어는 다루지 않는다.
- **판소리 L2M 관점 시사점**
  - 명시적 **F0 → harmonic 신호** 경로가 있어 시김새를 F0 곡선으로 넘기면 harmonic synthesizer가 이를 직접 반영할 수 있는 구조다(F0 제어성이 높다).
  - 판소리 특유의 **거친 목(수리성)처럼 비주기 성분이 강한 음색**은 noise synthesizer가 분리해 모델링하기에 적합할 가능성이 있다(논문에서 검증되지 않은 추론).
  - DiffSinger와 비교할 대안 백엔드로서, "L2M 출력 → 예측 F0 → SVS" 인터페이스 설계를 공유할 수 있다.

---

### 8. RMSSinger: Realistic-Music-Score based Singing Voice Synthesis (2023, Findings of ACL 2023) — `2023_he_rmssinger.md`

- **문제 설정 / 동기**
  - 기존 SVS는 **fine-grained music score**를 요구한다. 이런 score는 (1) MFA + 수동 phoneme 경계 주석, (2) Logic Pro나 F0 평균으로 note를 만든 뒤 **note duration을 모음 phoneme 경계에 맞춰 수동 조정**, (3) SP/AP 주석을 거쳐야 한다.
  - 이 과정은 비용이 크고, note duration의 규칙성을 깨뜨려 작곡가가 쓰는 실제 악보와 달라진다("crushed" score).
  - 근본 원인은 두 가지다. phoneme-level hard alignment로 duration을 학습해야 하고, phoneme-level mel-note 정렬이 필요하다(**한 모음이 여러 note에 걸치면 phoneme을 반복**해야 해서 note 경계를 모음 경계에 맞춰야 함).
- **핵심 방법**
  - **입력 score 형식(중요)**: **realistic music score**를 그대로 쓴다.
    - Phoneme encoder: 가사 → phoneme 시퀀스(FFT 4블록). word-pooling으로 word-level feature도 만든다.
    - **Note encoder**: **note pitch 임베딩 + note type 임베딩(rest, slur, grace 등) + note duration 선형 투영**을 합산한다.
    - singer embedding.
    - 학습에는 **word duration**(외부 aligner + 가벼운 수동 보정)만 있으면 되고 phoneme duration은 필요 없다.
  - **Word-level learned Gaussian upsampler**: word 안의 note별 "실제 길이(actual length)"를 예측하고, 각 note 중심에 Gaussian을 두어 미분 가능하게 upsample한다. 같은 word 안의 note만 기여한다. 학습 시 GT word duration으로 제약하고, 추론 시 예측 note 길이의 합을 word duration으로 쓴다.
  - **Word-level positional attention**: word 안의 phoneme 위치 인코딩과 frame 위치 인코딩 사이의 attention으로 lyric feature를 frame에 정렬한다(phoneme duration 주석 불필요).
  - **P-DDPM**: 연속 F0는 Gaussian diffusion, 이산 UV는 multinomial diffusion으로 **하나의 모델**에서 생성한다(WaveNet denoiser, 100 step).
  - **Mel decoder**(FFT, L1) + **diffusion post-net**으로 coarse mel을 정제한다. 학습은 2단계다.
  - **데이터**: realistic score를 따라 전문 가수들이 부른 약 **12시간 중국어 corpus**(48kHz/24bit). 가수별로 1곡씩 test로 뺐으며, 가수 수는 본문에 명시되지 않았다. SP/AP는 별도로 주석했다.
- **주요 결과 (Table 1)**
  - RMSSinger: F0RMSE **12.2**, VDE **0.069**, MCD **3.42**, MOS-P **3.77**, MOS-Q **3.84**.
  - 같은 word-level 프레임워크를 이식한 DiffSinger는 12.4 / 0.077 / 3.43 / 3.63 / 3.79, FFTSinger는 14.0 / 0.092 / 3.52 / 3.57 / 3.46. GT(vocoder) MCD는 1.33이다.
  - Ablation: UV diffusion 제거 시 F0RMSE 12.6, VDE 0.080, CMOS-P −0.58. F0 diffusion 제거 시 12.8, 0.070, −0.50. post-net 제거 시 MCD 3.48, CMOS-Q −0.91.
  - 정성적으로 **vibrato 구간의 pitch 곡선이 더 자연스럽다**(Fig. 3, 4).
- **한계**
  - 저자 명시: 중국어 데이터에서만 검증했고, diffusion 다단계 추론이 느리다.
  - realistic score 자체를 갖춘 데이터가 필요하다(공개 데이터는 이후 GTSinger).
  - grace/slur note type의 개별 효과는 따로 분석되지 않았다.
- **판소리 L2M 관점 시사점**
  - 이 섹션에서 **판소리 L2M의 출력 표현에 가장 가까운 SVS 입력**이다. L2M이 **word(음절) 단위로 묶인 note 그룹 + note type(일반/slur/grace/rest)**을 출력하면 phoneme duration을 결정할 필요 없이 SVS가 정렬을 학습한다.
  - 판소리의 짧은 장식음(앞꾸밈음 성격의 시김새)은 grace note type으로, melisma는 slur로 대응시킬 수 있다.
  - P-DDPM처럼 **score → F0를 생성 모델로 푸는 pitch 모듈**은 "같은 note 열이라도 조(mode)·창자에 따라 다른 시김새 F0"를 샘플링하는 구조로 확장하기 좋다. mode 임베딩을 pitch decoder 조건에 추가하는 방식이다.
  - 다만 판소리에는 표준화된 "realistic score"가 없으므로(채보 관행 자체가 연구 대상), 어떤 수준의 양자화를 "realistic"으로 볼지 정의하는 일이 우리 연구의 설계 결정이 된다.

---

### 9. Robust Singing Voice Transcription Serves Synthesis — ROSVOT (2024, ACL 2024) — `2024_li_rosvot.md`

- **문제 설정 / 동기**: SVS 데이터 수집은 (a) phoneme/word 주석(ASR + MFA로 자동화 가능)과 (b) note 주석(아직 수동)으로 나뉜다. 기존 note-level AST(TONY, VOCANO, MusicYOLO, Yong et al. 2023)에는 세 가지 문제가 있다.
  1. 정확도가 부족해 수동 보정의 초안 수준에 그친다.
  2. 단어와 note가 비동기라 SVS용 후처리 정렬이 필요하다.
  3. 웹 크롤링 데이터의 잡음에 취약하다.
- **핵심 방법**
  - **문제 정식화**: note 경계를 frame-level 이진 시퀀스로 보는 **1D semantic segmentation**이다(무음 note 포함, 무음 pitch = 0). 이후 각 구간의 pitch를 분류한다.
  - **입력**
    - mel-spectrogram(80 bin 중 **저역 30 bin**만 사용, bottleneck 효과).
    - **F0 곡선**(RMVPE 추출, 256단계 양자화).
    - **word boundary** 시퀀스(MFA 등으로 확보). word boundary가 없을 때는 별도 학습한 word boundary extractor E_W를 쓴다(AISHELL-3로 사전학습 후 M4Singer·D1로 미세조정).
  - **구조**: **U-Net**(4단 down/up, 16배 downsampling)이 가운데의 **2층 Conformer**를 감싸는 multi-scale 구조로, 총 12M 파라미터다. 경계는 BCE + **focal loss**(양/음 비율 약 1:500)로 학습한다.
  - **Pitch decoder**: attention 가중 평균으로 note 구간 특징을 모은 뒤 **120개 MIDI pitch 클래스**를 CE 손실로 분류한다(기존의 weighted median F0 대신).
  - **Word–note 동기화**: "word 경계가 있으면 그 위치에 note 경계도 있다(역은 아님: **melisma**)". 예측 note 경계 중 word 경계에서 40ms 이내인 것을 제거해 정렬한다.
  - **강건성**: MUSAN 잡음(babble, music, noise, speech)을 SNR 6–20dB로 확률 0.8에 섞고, log-F0와 soft label에도 Gaussian 잡음을 넣는다. label smoothing 길이는 80ms다.
  - **Threshold μ**(기본 0.8)로 **note 세분화 정도를 조절**한다. μ가 낮으면 미세한 pitch 변화까지 note로 쪼갠다.
  - **SVS 파이프라인**: RMSSinger에서 word-level attention을 빼고 **fine-grained MIDI 입력**을 쓰도록 수정해 acoustic model로 쓰고, vocoder는 HiFi-GAN이다.
  - **데이터**: M4Singer(전처리 후 26.5시간) + D1(가수 12명, 20.9시간, 전문가 수동 주석). 각각 3%를 val/test로 썼다. 자동 주석 대상은 OpenSinger(84.8시간, 93명)와 영어 D2(6시간, 가수 8명; Whisper ASR + MFA + ROSVOT으로 완전 자동 주석)다.
- **주요 결과**
  - **AST(Table 1, F1×100, onset tol. 50ms, pitch tol. 50 cents)**
    - ROSVOT: COn **94.0**/93.8, COff **94.5**/94.4, **COnPOff 77.4/77.0**, AOR 97.0/97.1, RPA **87.6/87.4**(clean/noisy).
    - 기존 최고 Yong et al.(2023)은 COn 92.0/88.5, COnPOff 65.8/62.1, RPA 83.1/80.6이다. TONY는 COnPOff 43.9/28.4, VOCANO 50.2/43.4, MusicYOLO 58.9/51.5다.
    - 저자 요약: pitch transcription에서 기존 최고 대비 **17%**(잡음 입력 시 **23%**) 상대 향상.
  - **Ablation**
    - weighted median pitch 방식으로 바꾸면 COnPOff F1 70.5(clean)/63.2(noisy), AOR 92.6/86.6으로 떨어진다. 저자들은 portamento 같은 표현 기법 때문이라고 해석한다.
    - word boundary 조건 제거(w/o wbd) 시 clean COnPOff 70.2(Table 1)다.
    - E_W로 word boundary를 추출해도 77.1/77.0으로 거의 유지된다.
    - downsampling 16배가 최적이다(soft label 80ms와 일치).
  - **SVS 파이프라인(Table 3)**
    - D1을 99% pseudo-annotation으로 대체해도 RPA 감소는 약 **6%**에 그친다(저자 서술). 순수 pseudo 학습은 실주석 대비 pitch 정확도의 **91%**다(서론).
    - 데이터 확장: M4 + D1(pseudo) + OpenSinger(pseudo)로 총 pseudo 105.7시간을 쓴 S(large)는 MOS-Q **3.83**(real 입력)이다. M4만 썼을 때는 3.79다.
  - **교차 언어**
    - 영어 D2 미세조정 SVS는 RPA 45.2, MOS-P 3.36, MOS-Q 3.45다(GT 96.1/4.02/4.04).
    - flamenco 아카펠라 TONAS OOD에서 COnPOff 30.0, COn 55.7이다. Gu et al.(2023)은 24.1/64.4다. 저자들은 **appoggiatura 같은 풍부한 기법과 미학습 언어**를 성능 저하 원인으로 든다.
  - **저자원(부록 G)**: 학습 데이터 1%에서 기본 모델 COnPOff 68.4에 비해 XLSR-53 SSL 특징을 주입한 M(ssl)은 73.6이다.
- **한계**
  - 저자 명시: 교차 언어는 소규모 영어로만 검증했고, SVS 모델은 하나(RMSSinger)만 검증했다.
  - 데이터셋 간 주석 스타일 차이로 real/pseudo 분포 격차가 생긴다(Table 7 CMOS).
  - 출력이 12평균율 MIDI 정수(120 클래스)라 미분음 정보가 버려진다.
- **판소리 L2M 관점 시사점**
  - **판소리 MIDI 부트스트래핑의 직접 템플릿**이다: 판소리 녹음 → (한국어 ASR/사설 텍스트 + MFA로) 음절 경계 → ROSVOT(word boundary 조건) → 음절–note 동기화 MIDI → 전문가 보정. GTSinger가 실제로 "RMVPE + ROSVOT → 전문가 보정" 방식을 썼다.
  - **μ 조절로 note/시김새 경계 결정을 제어**할 수 있다. 높은 μ는 골격 선율(note-level), 낮은 μ는 시김새까지 쪼갠 세밀한 note를 준다. 두 결과의 차이 자체를 "ornament 층" 학습 신호로 쓸 수 있다.
  - TONAS(flamenco) 결과는 **장식이 많은 비서양 성악에서 성능이 크게 떨어진다**는 경고다. 판소리에 적용하려면 소량의 판소리 수동 채보로 미세조정해야 하며, 저자원 실험(SSL 특징)이 이 상황에 맞다.
  - MUSAN 잡음 강건성은 **고수의 북 반주·추임새가 섞인 판소리 녹음**에 유리할 수 있다. 다만 북 소리 같은 타악 잡음에 대한 효과는 검증되지 않았다.

---

### 10. GTSinger: A Global Multi-Technique Singing Corpus with Realistic Music Scores for All Singing Tasks (2024, NeurIPS 2024 D&B) — `2024_zhang_gtsinger.md`

- **문제 설정 / 동기**: 기존 가창 데이터셋에는 다섯 가지 한계가 있다.
  1. 저품질이다.
  2. 언어·가수 다양성이 부족하다.
  3. 여러 가창 기법의 통제 비교·주석이 없다.
  4. realistic score가 없다(Opencpop·M4Singer는 fine-grained score).
  5. 새 과제(technique 제어 SVS, technique 인식, style transfer, speech-to-singing)에 맞지 않는다.
- **핵심 방법 (데이터셋 사양)**
  - **규모**: 가창 **80.59시간** + paired speech **16.16시간**, **20명**(4개 음역 모두), **9개 언어**(중·영·일·**한**·러·스·프·독·이). **1,366곡**, 3,145 group, 가창 **29,261** utterance, speech **12,373** utterance(95% 이상이 5–20초). 48kHz/24bit WAV다.
  - **한국어 부분**(Table 2 / 부록 A.7)
    - 가수 3명: KO-Tenor-1 가창 4.61시간(speech 1.32), KO-Soprano-1 0.95시간(0.24), KO-Soprano-2 2.72시간(0.61). 표의 값을 합하면 한국어 가창은 약 8.28시간이다(논문에 명시된 합계는 아님).
    - phoneme은 **MFA 표준**을 따른다. realistic score의 note pitch는 MIDI 55–69이고 BPM은 80–150이다(110–150에 밀집, 팝 위주).
    - 최빈 phoneme이 "5"이고 14,393회로 표기되어 있는데, 영어 최빈 phoneme "N"과 같은 수치라 원문 오기 가능성이 있다.
  - **6개 technique**: mixed voice, falsetto, breathy, pharyngeal, vibrato, glissando.
    - **통제 비교**: 같은 곡을 같은 리듬·가사·key로 두 번 녹음한다. technique group은 해당 기법을 집중 사용하고, control group은 해당 기법 없이 자연스럽게 부른다. falsetto와 mixed voice는 하나의 control에 2개 technique group으로 묶었다.
    - **phoneme 단위 이진 라벨**(각 phoneme에 각 기법 유무)이다.
  - **Global style 라벨**: 창법(pop / bel canto), 감정(happy / sad), 빠르기(slow / moderate / fast), 음역(low / medium / high). 분포는 pop 74.37%, sad 78.22% 등이다.
  - **정렬**: MFA coarse 정렬 → Praat 수동 보정(TextGrid). 중국어는 pypinyin, 영어는 ARPA, 이탈리아어는 Epitran, 그 외(한국어 포함)는 MFA 사전을 쓴다.
  - **Realistic score**: **RMVPE F0 + ROSVOT으로 MIDI 초안**을 만든 뒤, 음악 전문가가 원 반주를 참고해 (1) tempo·음자리표·조성 결정, (2) 실제 pitch로 수정, (3) **규칙적인 악보 duration으로 수정**, (4) **note type(rest / lyric / slur) 주석**을 수행한다. 결과물은 **musicxml**이다.
  - **검수**: 언어별 전문가가 25%를 검수했다. 라이선스는 CC BY-NC-SA 4.0이며 HuggingFace로 공개했다.
- **주요 결과 (벤치마크, HiFi-GAN vocoder)**
  - **Technique-controllable SVS**: 각 모델에 phoneme-level technique embedding(6개 이진 시퀀스를 encode 후 concat)을 추가했다. parallel 기준 결과는 다음과 같다.

    | 모델 | FFE | MCD | MOS-Q | MOS-C |
    |---|---|---|---|---|
    | DiffSinger | 0.29 | 3.58 | 3.81 | 3.83 |
    | RMSSinger | 0.27 | 3.43 | 3.94 | 3.95 |
    | StyleSinger | **0.25** | **3.27** | **4.01** | **4.15** |
    | GT(vocoder) | 0.05 | 1.33 | 4.21 | 4.42 |

    - 저자 해석: DiffSinger는 기법 제어가 약하고(그림에서 vibrato 제어 실패), **diffusion으로 F0를 모델링하는 RMSSinger가 technique 표현을 개선**한다. 즉 pitch 모델링이 technique 표현의 핵심이다.
  - **Technique recognition**(ROSVOT 기반 모델; 입력 mel, pitch, phoneme 경계; 출력은 phoneme별 6개 기법 확률)
    - 전체 F1: mixed 0.78, falsetto 0.96, breathy 0.99, pharyngeal 0.85, **vibrato 0.70, glissando 0.70**.
    - 교차 언어(아시아 ↔ 유럽) F1은 0.72 / 0.94 / 0.96 / 0.84 / 0.66 / 0.64로 낮아진다.
  - **Style transfer**: StyleSinger FFE 0.26, MCD 3.29, Cos 0.93, MOS-Q 3.95, MOS-S 4.01. 교차 언어 MOS-Q는 3.89다.
  - **Speech-to-singing**: StyleSinger(realistic score 사용) MOS-Q 3.83, AlignSTS(GT 가창 F0 필요) 3.68.
- **한계**
  - 저자 명시: 아랍어 등 미포함 언어, vocal fry 등 미포함 기법이 있다. word 안의 phoneme duration 분할과 미세 기법 식별은 사람 귀로도 어렵다.
  - 한국어 분량이 작다(가수 3명, 약 8시간). 장르는 주로 현대 대중가요다.
  - 기법 체계가 서양 성악/팝 기준(6종)이다.
- **판소리 L2M 관점 시사점**
  - **"note type(rest / lyric / slur)이 있는 realistic score + phoneme-level 기법 라벨 + global style 라벨"**이라는 3층 주석 구조가 판소리 데이터 설계의 거의 그대로 된 템플릿이다. 대응은 다음과 같다.
    - global style → **조(mode: 계면조·우조·평조·경드름·설렁제)·장단·바디**.
    - phoneme-level technique → **시김새 유형**(예: 떠는 소리 ≈ vibrato 계열, 흘리는/미는 소리 ≈ glissando 계열, 꺾는 소리는 대응 범주 없음).
    - realistic score → 골격 선율.
  - 한국어 가창 데이터(약 8시간)가 MFA 한국어 phoneme 체계로 이미 정렬되어 있으므로, **한국어 SVS 사전학습 / 판소리 미세조정**의 출발 데이터로 적합하다.
  - technique control 벤치마크는 "phoneme-level 이진 시퀀스를 encoder에 추가"하는 아주 단순한 방식으로도 제어가 가능함을 보여 준다. 이는 DiffSinger 입력에 **시김새 라벨 채널을 추가**하는 최소 구현의 근거가 된다. 다만 DiffSinger는 이 방식에서 가장 약했으므로 pitch 모델 강화가 필요하다.

---

## 발전 흐름 분석

### 1) 2단계(acoustic model + vocoder) → end-to-end → 다시 "명시적 F0/DSP를 품은" 하이브리드
- Lee(2019)는 이미 mel → linear SR + GAN으로 vocoder feature 상한을 피하려 했지만, 파형 복원은 Griffin-Lim이었다.
- DiffSinger는 **acoustic model만 diffusion으로 교체**하고 vocoder(PWG)는 분리한 채 유지했다. 품질 향상의 핵심을 "mel 분포 모델링"에 두었다.
- VISinger는 VITS로 2단계 mismatch를 없앴다. 그러나 VISinger 2는 순수 end-to-end가 **위상까지 텍스트에서 학습하는 문제**를 드러냈고, F0 기반 harmonic/noise DSP라는 **명시적 신호 모델**을 다시 들여왔다.
- 결과적으로 최신 흐름은 **"생성 모델 + 명시적 F0 경로"**다. F0가 시스템 내부의 1급 변수가 되었다는 점이 L2M 설계에 중요하다.

### 2) Fine-grained score → realistic/coarse score
- CSD, Opencpop, M4Singer는 **녹음에 맞춰 note 경계를 음절/모음 경계로 조정한 fine-grained score**를 썼다. Opencpop은 note 경계 = syllable 경계, slur 시 phoneme 반복 방식이다. 이 방식은 SVS 학습에는 편하지만 악보 duration의 규칙성을 깨고 주석 비용이 높다.
- RMSSinger는 **word-level 정렬 학습(Gaussian upsampler, positional attention)**으로 이 의존성을 끊고 **note type(grace / slur / rest)**을 입력에 넣었다. GTSinger는 이를 다국어 공개 데이터(musicxml, rest / lyric / slur)로 확장했다.
- 이 흐름은 SVS가 점점 **작곡가/생성 모델이 내놓는 "깨끗한" 기호 표현**을 받아들이는 방향으로 이동하고 있음을 뜻한다. L2M 같은 상류 기호 생성 모델과의 인터페이스가 쉬워진다.
- 한편 score와 실제 F0의 간극은 커지므로, 그 간극을 메우는 **pitch 생성 모델**(VISinger F0 predictor → RMSSinger P-DDPM)의 중요성이 커졌다. M4Singer의 GT F0 실험(MOS-P 3.72 → 4.02)이 이를 정량적으로 보여 준다.

### 3) 수동 주석 → 반자동 → 자동 transcription
- 주석 방식은 다음 순서로 바뀌었다.
  - Lee 2019, CSD: 수동 MIDI 재정렬 + 음절 할당.
  - Opencpop: Logic Pro 초안 + 수동.
  - M4Singer: F0 평균 MIDI 초안 + 전문가 20명.
  - RMSSinger: word duration만 수동 보정.
  - ROSVOT: note 주석 자동화(COnPOff F1 77.4).
  - GTSinger: ROSVOT 초안 + 전문가 보정.
- 각 단계에서 **자동화된 것은 "경계"와 "정수 pitch"**이고, 사람이 여전히 맡는 부분은 **악보적 해석(조성, 규칙적 duration, note type)**과 **기법 라벨**이다. 판소리에서도 자동화할 부분(경계, 골격 pitch)과 전문가 판단이 필요한 부분(조 판정, 시김새 유형, 장단 위치)을 같은 방식으로 나눌 수 있다.

### 4) 단일 언어·단일 가수 → 다가수·다국어·technique 제어
- 단일 여성 가수 데이터(Lee 2019, CSD, PopCS, VISinger, Opencpop)에서 다가수 SATB(M4Singer), 그리고 **9개 언어 × 6개 technique × global style**(GTSinger)로 확장되었다.
- SVS 조건도 phoneme + pitch에서 **singer embedding**(RMSSinger)과 **phoneme-level technique embedding / global style**(GTSinger 벤치마크)로 늘었다.
- 다만 technique 체계는 여전히 서양 팝·벨칸토 중심이다. **선법(mode)이라는 조건 축은 이 섹션의 어떤 모델·데이터에도 존재하지 않는다**.

### 5) 평가 지표의 변화
- 지표는 MOS 중심에서 출발해 다음으로 세분화되었다.
  - F0 계열: F0-RMSE/MAE, F0-PCC, VDE, FFE.
  - 음질: MCD.
  - 평가 축 분리: MOS-P(prosody) / MOS-Q(quality) / MOS-C(control) / MOS-S(similarity).
  - transcription: COn / COff / COnP / COnPOff, AOR, RPA.
- 판소리 평가에도 **선율 정확도(COnPOff, RPA)와 시김새·조 적합성(MOS-C 유사 지표)**을 분리해 측정하는 구조를 그대로 차용할 수 있다.

---

## 우리 연구에 대한 시사점

### 1. L2M이 DiffSinger-ready가 되려면 무엇을 출력해야 하나
- **최소 출력(Opencpop식 note-level 사양)**: 음절별로 다음 항목을 출력한다. 이 형식은 VISinger(phoneme 길이로 확장된 note pitch/duration)와 Opencpop baseline(duration predictor의 slur, phoneme 위치·수 입력)이 요구하는 정보를 모두 덮는다.
  - `글자/음절`
  - `phoneme 시퀀스`
  - `note pitch(MIDI)`
  - `note duration(초 또는 frame)`
  - `is_slur`
  - `rest(SP / AP)`
- **권장 출력(RMSSinger/GTSinger식 상위 표현)**: 음절(word) 단위로 묶인 note 그룹을 출력한다. 각 note에는 `pitch, 규칙적 duration(장단 기준 박 단위), note type ∈ {lyric, slur, grace, rest}`를 붙인다. 위의 최소 형식은 이 표현에서 **결정론적으로 변환**해 만들 수 있다(slur note에는 직전 음절의 모음 phoneme을 반복하고, 종성은 마지막 note에 둔다). 따라서 L2M은 상위 표현을 내고 변환기를 별도로 두는 것이 유연하다.
- **F0 문제**: DiffSinger 논문판은 실제로 **F0와 phoneme duration을 조건**으로 받는다. MIDI-only 버전이라도 내부에서 F0를 예측해야 하며, M4Singer 결과상 score만으로 만든 F0가 prosody 병목이다. 따라서 파이프라인은 **L2M(note + 시김새 라벨 + mode) → pitch renderer(F0 생성, P-DDPM류) → DiffSinger(acoustic) → vocoder**의 3단계가 현실적이다. 사용할 DiffSinger 구현의 정확한 입력 필드(F0 입력 여부, slur 필드명, phoneme duration 필요 여부)는 논문이 아니라 **코드에서 확인해야 한다**.

### 2. Melisma/slur와 시김새의 표현: note-level vs F0-level
- **Melisma(한 음절에 여러 음)는 note-level에서 처리**한다. 이 섹션의 모든 데이터·모델이 합의한 방식이 있다. CSD는 note를 분할하고 음절을 복제하며, Opencpop은 phoneme을 반복하고 slur = 1을 둔다. M4Singer는 긴 음절 안에서 key가 바뀌면 분할한다. RMSSinger/GTSinger는 note type slur를 쓰고, ROSVOT은 "word 경계 ⊂ note 경계" 원칙을 둔다. 판소리 L2M도 음절당 가변 개수 note를 출력하는 구조(음절 → note 그룹)를 가져야 한다.
- **시김새는 2층 표현을 권장**한다.
  - (a) **Note-level 기호층**: 시김새가 "음 하나를 더하는" 경우(짧은 꾸밈음, 꺾는 소리의 도착음)는 grace / slur note로 표현한다. 시김새 유형은 GTSinger처럼 **note 또는 phoneme 단위 범주 라벨**로 단다(예: 떠는 소리, 꺾는 소리, 미는 소리, 흘리는 소리 등; 구체적 범주 체계는 국악 이론에 기반해 별도로 정의해야 함).
  - (b) **F0-level 연속층**: 떠는 소리의 폭과 속도, 미분음적 음높이, 음 사이 portamento는 note로 양자화하면 사라진다. CSD는 vibrato를 단일 note로 처리하고, ROSVOT은 120 MIDI 클래스와 50 cents 허용 오차를 쓴다. 이런 정보는 **pitch renderer가 (note, 시김새 라벨, mode) 조건에서 생성하는 F0**로 넘긴다.
  - ROSVOT의 threshold μ를 바꿔 얻는 "거친 note열 vs 세밀한 note열"의 차이를, (a)와 (b)의 경계를 데이터 기반으로 정하는 도구로 쓸 수 있다.
- **Mode는 global 또는 구간 조건**으로 둔다. GTSinger의 global style 라벨(group 단위)과 RMSSinger의 singer embedding처럼 조건 임베딩으로 넣되, 판소리는 한 곡 안에서 조가 바뀌므로 **구간(segment) 단위 라벨**이 필요하다. mode는 L2M(어떤 pitch class와 시김새를 고를지)과 pitch renderer(시김새를 어떻게 실현할지) **양쪽에** 조건으로 주어야 한다.

### 3. ROSVOT식 transcription으로 판소리 MIDI 부트스트래핑
- **파이프라인**: 판소리 음원 → (필요 시 보컬/북 분리) → 사설 텍스트(완창본 사설 활용)와 한국어 MFA로 음절 경계 → RMVPE F0 → **ROSVOT(word boundary 조건)**으로 음절–note 동기화 MIDI → 소수 전문가 보정(조 판정, 시김새 라벨, 장단 위치) → 재학습. GTSinger의 "RMVPE + ROSVOT → 전문가 보정 → musicxml" 절차가 이 방식의 선례다.
- **위험과 대응**
  - (i) 장식이 많은 비서양 성악에서 성능이 크게 떨어진다. TONAS COnPOff 30.0이 그 예다. 소량 판소리 정답 채보로 미세조정하고, 저자원 SSL 특징 주입(1% 데이터에서 68.4 → 73.6)을 활용한다.
  - (ii) Mandarin으로 학습한 word boundary extractor는 한국어에 맞지 않을 수 있다. 한국어는 MFA 정렬을 직접 쓰는 편이 낫다(ROSVOT도 MFA가 있으면 E_W를 빼고 쓴다).
  - (iii) 북 소리, 추임새, 오래된 녹음 잡음이 있다. MUSAN 기반 강건성이 도움이 될 수 있으나 검증되지 않았다.
  - (iv) 12평균율 MIDI 양자화로 판소리 음높이 정보가 손실된다. MIDI와 함께 **note별 cent offset 또는 원 F0**를 저장한다.
- **Pseudo-label의 유용성**: ROSVOT 실험에서 pseudo 99% 혼합 시 RPA 감소는 약 6%였고, 대규모 pseudo 데이터로 MOS-Q가 소폭 향상되었다(3.79 → 3.83). 판소리 데이터가 적은 상황에서 "소량 정밀 채보 + 대량 자동 채보" 혼합이 합리적임을 시사한다. 단, 데이터셋 간 주석 스타일 차이로 인한 분포 격차(Table 7)에 유의해야 한다.

### 4. 한국어 phonemization 이슈
- **음절 구조**: Lee(2019)의 초성 / 중성 / 종성 분해 + "중성이 note 대부분" 가정은 판소리의 긴 모음 지속과 맞는다. slur note에는 **중성(모음)을 반복**하고, **종성은 음절의 마지막 note 끝**에 붙이는 규칙을 고정해야 한다. 종성이 비음(ㄴ, ㅁ, ㅇ)일 때 판소리에서는 비음으로 길게 끄는 경우가 있을 수 있으므로, 실제 녹음 정렬로 검증할 필요가 있다.
- **phoneme 체계**: GTSinger 한국어는 **MFA 표준 사전**을 쓴다. CSD 한국어는 grapheme만 있고 phoneme 정렬이 없다. 같은 MFA 한국어 phoneme 세트를 쓰면 GTSinger 한국어 약 8시간을 사전학습에 그대로 활용할 수 있다.
- **판소리 고유 문제(이 섹션 논문들에서 다루지 않음)**: 사설의 고어·한자어·전라 방언 발음, 연음 / 경음화 / 비음화 같은 음운 규칙의 가창 시 적용 여부, 추임새("얼씨구" 등) 처리가 있다. 표준 G2P 결과와 실제 창자 발음이 다를 수 있으므로, M4Singer·GTSinger처럼 **"들리는 대로" phoneme을 수정하는 수동 보정 단계**가 필요하다.

### 5. 열린 과제(이 섹션 기준 공백)
1. **Mode-aware SVS·데이터 부재**: 어떤 모델이나 데이터셋도 선법이나 조를 조건으로 다루지 않는다. global style 라벨(GTSinger)이 가장 가까운 선례다.
2. **비서양 기법 체계 부재**: GTSinger의 6개 기법(mixed voice, falsetto, breathy, pharyngeal, vibrato, glissando)에는 꺾는 소리 같은 판소리 시김새가 대응되지 않는다. 판소리 시김새 분류 체계와 phoneme/note-level 라벨링 지침을 새로 만들어야 한다.
3. **12평균율 가정**: 모든 SVS 입력(MIDI Pitch ID)과 AST 출력(120 MIDI 클래스)이 반음 양자화를 가정한다. 판소리 음높이는 note + cent 또는 F0 층으로 보완해야 한다.
4. **리듬 표현**: realistic score는 BPM과 규칙적 duration을 가정한다. 판소리는 장단(진양, 중모리, 중중모리, 자진모리 등)과 rubato가 있어 "규칙적 duration"의 기준을 장단 박 구조로 재정의해야 한다. 이 섹션에서는 다루지 않은 문제다.
5. **음색**: 판소리의 수리성·탁성은 학습 데이터의 팝·벨칸토 음색과 거리가 멀다. VISinger 2의 noise synthesizer, GTSinger의 breathy/pharyngeal 라벨이 부분적 출발점이다.
6. **평가**: 선율 정확도(COnPOff, RPA)와 별개로 **조 적합성·시김새 적합성**을 판정할 전문가 MOS(MOS-C류)와 자동 지표(예: mode classifier, 시김새 인식기; GTSinger의 ROSVOT 기반 technique recognizer 구조 차용)를 설계해야 한다.
7. **긴 구간 정렬**: 판소리 소리 대목은 가요 utterance(Opencpop 최대 8초, GTSinger 5–20초)보다 훨씬 긴 프레이즈를 포함할 수 있다. 분절 기준(숨, 장단 단위)을 정의해야 한다.
