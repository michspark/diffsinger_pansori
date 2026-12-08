# B. Symbolic Melody Generation에서의 Key / Mode / Scale / Style / Emotion Conditioning 요약

이 섹션은 symbolic melody(또는 multi-track MIDI) 생성 모델에 화성·조성·스타일·감정·테마·텍스트 같은 **외부 조건(condition)을 주입해 생성 결과를 제어하는 방법**을 다룬다. 핵심 난제는 세 가지다. (1) 조건을 *어디에, 어떤 형태로* 넣어야 긴 시퀀스 끝까지 효과가 유지되는가(prefix token vs. 매 step embedding vs. cross-attention vs. 계층적 중간 표현), (2) 레이블이 붙은 데이터가 적을 때 조건-음악 쌍을 어떻게 만드는가(규칙 기반 attribute 추출, 약한 레이블, 합성 텍스트, pseudo caption), (3) 생성 결과가 조건을 *실제로* 따랐는지 어떻게 측정하는가(classifier/regressor, rule 기반 key 추출, embedding 거리, 청취 평가)이다. 판소리 관점에서 특히 눈여겨볼 점이 있다. 리뷰한 모든 논문에서 **key/tonality는 tempo·박자보다 제어가 훨씬 어려운 attribute**였다. 그리고 모든 논문이 12-TET MIDI pitch를 전제로 한다.

---

## 연도별 발전 타임라인

정렬 기준은 **최초 공개일(arXiv 기준)**이다. 파일명이나 header의 연도와 다른 경우 괄호에 함께 적었다.

| 연도 (최초 공개) | 논문 (모델명) | 학회 | 핵심 기여 | 이전 연구 대비 개선점 |
|---|---|---|---|---|
| 2019.07 | Explicitly Conditioned Melody Generation (Genchel et al.; 별도 모델명 없음, pitch/duration 이중 LSTM) | arXiv preprint | chord, next chord, bar position, pitch↔duration 상호조건을 **독립 변수로 분리해** 13개 조합으로 체계적으로 비교 | 이전 연구는 chord·bar-position conditioning을 성능 향상용 부속으로만 붙였다. 이 논문은 각 조건이 pitch/rhythm 학습에 주는 효과를 따로 분리해 분석했다 |
| 2021.09 | MusicFrameworks (Dai et al.) | ISMIR 2021 | section/phrase 구조 → basic melody·basic rhythm form → 실제 melody로 이어지는 **계층적 중간 표현을 control interface로 사용** | VAE latent 같은 해석 불가능한 연속 벡터 대신, 사람이 편집할 수 있는 추상 표현으로 contour·rhythm을 직접 제어한다. 데이터가 적어도 학습된다 |
| 2021.11 (IEEE TMM 2022) | Theme Transformer (Shih et al.) | IEEE Transactions on Multimedia | 조건을 prompt(prefix)가 아니라 **별도 encoder + gated parallel cross-attention + theme-aligned PE**로 주입. contrastive learning + DBSCAN으로 theme을 자동 추출 | prompt-based conditioning은 생성이 길어질수록 조건에서 멀어진다(drift). 이 문제를 구조적으로 해결해 theme 재등장과 변주를 학습한다 |
| 2022.03 (IEEE Access 2022) | Continuous-valued Emotion Conditioning (Sulun et al.) | IEEE Access (header 표기는 arXiv preprint) | valence/arousal **연속값 조건**을 사용하고 discrete-token / continuous-token / continuous-concatenated 주입 방식을 비교. 34,791곡 Lakh-Spotify 약레이블 데이터셋 구축 | 소수의 범주형 감정 레이블과 작은 데이터셋(수백 곡)에서 벗어났다. 매 token에 조건을 concat하면 sliding window 추론 중에도 조건이 사라지지 않는다 |
| 2023.05 | MuseCoco (Lu et al.) | arXiv preprint | **text→attribute(BERT 분류) / attribute→music(prefix token)의 2단계 분리**. attribute를 규칙으로 추출해 self-supervised로 학습하고, NA token으로 attribute를 선택적으로 지정 | 텍스트-음악 paired data 없이 약 95만 MIDI를 학습에 활용했다. attribute별 control accuracy라는 명시적 평가 체계를 제시하고, 제어 방식(prefix / embedding / conditional LayerNorm)을 직접 비교했다 |
| 2023.09 (IEEE TASLP 2026) | MelodyGLM (Wu et al.) | IEEE TASLP (header 2026) / arXiv 2023 | melodic n-gram(pitch/rhythm/combined) + long-span **blank-infilling multi-task pre-training**. 44만 곡 규모의 MelodyNet 구축 | 무작위 masking 기반 MusicBERT/MRBERT 대비 melody의 국소·전역 구조를 함께 학습한다. *명시적 조건 제어는 없고* backbone을 사전학습하는 접근이다 |
| 2024.12 (AAAI 2025) | Text2midi (Bhandari et al.) | AAAI 2025 | frozen **FLAN-T5 encoder + cross-attention decoder**로 자유 형식 caption에서 MIDI를 end-to-end 생성. SymphonyNet pseudo-caption으로 사전학습 | MuseCoco의 2단계 파이프라인을 단일 모델로 통합했다. key/tempo 일치율과 CLAP score에서 MuseCoco보다 높고 추론도 빠르다 |

---

## 논문별 핵심 정리

### 1. Explicitly Conditioned Melody Generation: A Case Study with Interdependent RNNs (2019, arXiv preprint)
파일: `2019_genchel_explicitly-conditioned-melody.md`

- **문제 설정 / 동기**
  - 기존 melody 모델은 harmony·meter·rhythm 같은 추상 개념을 raw data에서 스스로 배우도록 맡겨 둔다.
  - chord나 bar position을 조건으로 쓰는 연구도 있었지만 "성능 향상용 부가 입력"으로만 다뤘고, 각 조건이 무엇에 영향을 주는지는 독립적으로 검증하지 않았다.
- **핵심 방법**
  - 단선율을 pitch sequence(88 piano pitch + rest)와 duration sequence(19종)로 나누고, 각각 2-layer LSTM(Pitch network, Duration network)으로 모델링한다.
  - 조건 입력은 4종이다.
    - (I) inter-conditioning: pitch↔duration을 서로 입력
    - (C) 현재 note의 chord
    - (N) next chord
    - (B) bar 내 상대 위치. 박당 24분할, 96 token으로 셋잇단 표현이 가능하다.
  - **Chord 표현**: root token은 embedding으로, chord type은 활성 pitch class를 나타내는 12차원 binary vector를 FC layer로 인코딩한다. 둘을 concat한 뒤 다시 FC를 거쳐 chord embedding을 만든다.
  - 모든 조건 embedding을 note마다 pitch/duration embedding과 **feature 차원으로 concat**해 매 time step 입력 I_t로 사용한다. 조건은 note 단위로 시간에 따라 변한다.
  - No-Cond부터 CNIB까지 13개 구성을 학습한다.
- **데이터셋**
  - FolkDB: Scottish/Irish folk, 4/4이면서 chord가 있는 254곡.
  - BebopDB: 저자들이 새로 구축. 61명 작곡가, 147개 lead sheet.
  - 모든 곡을 12 key로 transpose해 각각 3,042곡과 1,617곡으로 늘렸다.
- **주요 결과**
  - **Validation NLL**: 조건이 늘수록 개선됐다. FolkDB Pitch는 No-Cond 0.373에서 CNIB 0.206으로, BebopDB Pitch는 0.381에서 0.190으로 떨어졌다. Duration은 Folk 0.143→0.047, Bebop 0.136→0.045였다.
  - Pitch에는 bar position(B)이, Duration에는 inter-conditioning(I)이 특히 효과적이었다.
  - 그런데 **MGEval(KL-divergence)과 BLEU는 NLL 추세와 일치하지 않았다.**
    - Duration BLEU는 No-Cond가 가장 높았다(Folk 0.874, Bebop 0.875).
    - Pitch BLEU 상위권은 chord가 포함된 구성(CN, CNI, CNB)이 차지했다.
  - 비공식 청취 평가
    - chord 조건이 없는 Bebop 생성은 결국 key를 이탈해 돌아오지 못했다.
    - Folk는 chord 조건 없이도 key를 유지했다.
    - CNIB와 CIB가 가장 좋게 들렸다.
- **한계**
  - 데이터가 매우 작고, 4/4만 다룬다.
  - 주관 평가가 비공식이며, 장기 구조를 고려하지 않는다.
  - 저자들도 "학습 지표가 좋아져도 생성물의 음악적 통계는 반드시 개선되지 않는다"고 인정한다.
- **판소리 mode-aware L2M → DiffSinger 관점 시사점**
  - *차용할 점*
    - chord를 "root token + pitch-class set vector"로 분해한 방식은 판소리 조를 **"중심음(주음) token + 조별 구성음 집합 vector"**로 표현하는 데 거의 그대로 대응한다. 다만 판소리에서는 12차원 binary vector가 아니라 미분음까지 담을 수 있는 해상도가 필요하다.
    - 조건을 note마다 concat하므로 **대목 중간에 조가 바뀌는 경우**처럼 시간에 따라 변하는 mode label을 자연스럽게 넣을 수 있다.
    - pitch/duration을 서로 조건화하는 구조는 가사 음절 길이(duration)와 음고를 분리해 모델링하는 L2M 설계와 맞는다.
  - *주의할 점*
    - NLL 개선이 조건 준수(adherence)를 보장하지 않는다는 결과는, mode 준수를 **별도 지표로 직접 측정해야 한다**는 근거다.

### 2. Controllable Deep Melody Generation via Hierarchical Music Structure Representation — MusicFrameworks (2021, ISMIR 2021)
파일: `2021_dai_controllable-deep-melody-generation.md`

- **문제 설정 / 동기**
  - 세 가지 문제를 겨냥한다. (1) 다층 반복 구조를 갖춘 전곡 생성, (2) contour·rhythm·style의 사용자 제어, (3) 특정 스타일 데이터의 희소성.
  - VAE/GAN latent는 해석하기 어렵고 전곡 길이를 표현하기도 어렵다.
- **핵심 방법**
  - **music framework**는 다음 계층으로 구성된다.
    - 상위: section/phrase 구조(예: AABBB)
    - phrase 내부: *basic melody*(2박마다 가장 빈번한 pitch를 반음표로 표현한 골격 선율)와 *basic rhythm form*(마디별 리듬 유사 레이블 + 복잡도 = note 수/16)
  - 생성은 phrase마다 3단계로 진행된다. 각 단계는 별도의 Transformer-encoder(2층) + LSTM-decoder 모델이다.
    1. basic melody 생성
    2. 2박 단위 rhythm pattern(256종) 생성
    3. basic melody, rhythm, chord, 위치 feature를 조건으로 실제 melody 생성
  - 반복 phrase의 basic melody는 DTW 기반 contour 유사도가 0.7 이상인 것만 채택한다.
  - **음악 표현**
    - 장조곡을 모두 C major로 transpose하고, pitch를 **scale degree 1–15**(C3–C5, 0은 rest)로 표현한다.
    - chord는 장조 diatonic triad 1–7, duration은 16분음표 단위다.
  - **제어 방식**: 조건 token을 붙이는 대신, 사람이 framework(구조, basic melody, rhythm form)를 편집하거나 여러 곡에서 섞어 쓴다.
- **데이터셋**: POP909의 cleaned version 중 장조곡 528곡에서 4,188 phrase를 추출하고, 90/10으로 분할했다.
- **주요 결과**
  - **Validation accuracy (Transformer-LSTM)**
    - basic melody 38.7%, rhythm 50.1%, melody 55.2%.
    - framework 없이(No M.F.)는 rhythm 33.1%, melody 37.4%였다.
    - full Transformer는 overfitting으로 성능이 낮았다.
  - **제어성 검증**(500 phrase 생성 후 재분석)
    - basic melody 일치 92.27%
    - rhythm similarity label 일치 94.63%
    - rhythmic complexity 일치(±0.2 이내) 81.79%
  - **종지 통계**: 생성물의 tonic 출현 확률은 phrase 끝 48.28%, section 끝 87.63%였다. 학습 데이터는 각각 49.01%, 86.57%로 거의 같다.
  - **청취 평가**
    - 196명에게서 1,212 쌍의 평점을 얻었다.
    - basic melody와 rhythm form을 사용한 조건이 유의하게 선호됐다.
    - 약 절반의 경우 생성곡이 인간 작곡 POP909 곡과 같거나 더 낫다고 평가됐다.
- **한계**
  - 장조곡만 다루고 triad만 쓴다. chord는 입력 곡에서 그대로 복사한다.
  - 샘플링 때문에 잘못된 음이 나올 수 있고, 반복 phrase가 정확히 반복되지 않는다.
  - 짧은 phrase에서는 basic melody의 이점이 작다.
- **판소리 관점 시사점**
  - *차용할 점*
    - **"골격선율(basic melody) → 실현 선율"의 2단계 분해**는 판소리의 *골격음/주요음 진행 → 시김새·melisma 실현* 구조와 매우 잘 맞는다. mode 조건은 골격 단계에서 강하게 걸고, 실현 단계는 골격과 mode를 함께 조건으로 받게 설계할 수 있다.
    - **scale-degree pitch 표현**은 key를 표현 자체에 하드코딩하는 방식으로, 사실상 가장 강한 "mode conditioning"이다. 판소리에 적용하면 "조별 음 위계 degree + 미분음 offset" 형태가 된다.
    - **종지음 통계(phrase/section 끝 tonic 확률)**는 mode 준수를 측정하는 지표로 그대로 가져올 수 있다. 예를 들어 조별 종지음이나 주요음이 phrase 끝에 나타나는 비율을 비교할 수 있다.
  - *전이되지 않는 점*
    - 서양 장조 diatonic chord 조건은 판소리에 그대로 쓸 수 없다.
    - 2박 단위 rhythm pattern은 판소리 장단(진양, 중모리 등)의 단위로 다시 정의해야 한다.

### 3. Theme Transformer: Symbolic Music Generation with Theme-Conditioned Transformer (arXiv 2021.11, IEEE TMM 2022)
파일: `2022_shih_theme-transformer.md`

- **문제 설정 / 동기**
  - prompt-based conditioning(조건 시퀀스를 prefix로 넣고 이어서 생성)은 조건이 재등장하거나 발전한다는 보장이 없다.
  - 생성이 길어질수록 첫 fragment와의 melody embedding 거리가 커진다(drift).
- **핵심 방법**
  - **Theme 자동 추출**
    - 곡을 2마디 fragment로 자르고, melody만 BERT 유사 encoder(6층, 3M param)로 embedding한다.
    - contrastive loss로 학습한다. data augmentation은 음계 위 pitch shift, 마지막 음 길이 변경, 음 분할/병합이다.
    - DBSCAN(ε=0.13)으로 군집화하고, 가장 큰 cluster에서 가장 먼저 나오는 fragment를 theme 조건으로 쓴다.
  - **조건 주입**
    - theme을 별도 Transformer encoder에 넣는다.
    - decoder 시퀀스에는 THEME-START/THEME-END token으로 theme 구간을 표시한다.
    - **Gated parallel attention**: self-attention과 cross-attention을 병렬로 둔다. theme 구간 밖에서는 self-attention만 쓰고, theme 구간 안에서는 상위 절반 layer에서 cross-attention만 쓴다(XOR gating).
    - **Theme-aligned positional encoding**: THEME-START 이후 cross-attention용 PE를 PE(1)부터 다시 시작해 condition의 PE와 정렬한다. PE는 모든 layer에 주입한다.
  - **표현**: REMI 계열 event token(NOTE-PITCH/DURATION/VELOCITY를 melody와 accompaniment로 분리, BAR, SUBBEAT 16, TEMPO, THEME). piano vocabulary는 730개다.
- **데이터셋**: POP909에서 4/4이고 곡 중 전조가 없는 713곡을 골랐고, 그중 29곡이 test다.
- **주요 결과** (Table II; baseline / seq2seq / Theme Transformer / original 순)
  - melody inconsistency↓: .33 / .46 / **.13** / .09
  - theme inconsistency↓: — / 1.01 / **0.27** / 0.05
  - theme uncontrollability↓: — / 1.10 / **0.24** / 0.04
  - theme gap(마디): — / 6.02 / 9.48 / 12.24
  - pitch class consistency는 모두 .59–.65로 비슷했다. grooving consistency는 모든 모델이 원곡(.74)보다 높아 리듬 다양성이 부족했다.
  - **Ablation**
    - 시퀀스 길이를 1,024로 늘리면 melody inconsistency가 .07로 낮아지고 theme gap이 13.70으로 원곡에 가까워졌다.
    - separate PE 대신 segment embedding을 쓰면 theme uncontrollability가 1.07로 크게 나빠졌다.
    - baseline을 12층으로 키워도 개선되지 않았다(.33).
  - **MOS**(33명 그룹): Theme controllability는 baseline 3.01, seq2seq 2.52, Theme Transformer 3.63이었다. 원곡을 포함한 17명 그룹에서는 Theme Transformer 3.49, 원곡 3.61이었다.
  - **Theme retrieval F1**: CL 0.378, CM 0.345, COSIATEC 0.297. 그러나 'CL w/o Note Dur.'와의 차이를 빼면 통계적으로 유의하지 않았다.
- **한계**
  - theme을 "발전"시키지 못하고 무작위로 변주한다.
  - 512 token(약 9마디)이라 두 theme 사이의 관계를 학습하지 못한다.
  - 2마디 고정 분할이라 theme 추출이 부정확할 수 있다.
  - theme은 하나만 지원한다.
- **판소리 관점 시사점**
  - *차용할 점*
    - 판소리 조는 음계만으로 정의되지 않고 **특징적 선율형과 시김새 패턴**으로 식별되는 면이 크다. 그래서 "조 이름 token"보다 **조별 대표 선율 fragment(exemplar)를 cross-attention으로 참조**하는 방식이 정체성을 더 강하게 전달할 수 있다.
    - contrastive melody embedding은 (a) 대목 안에서 반복되는 조 특유 선율형을 자동으로 찾는 도구, (b) 생성물과 조별 prototype 간 거리를 재는 **mode adherence 지표**(theme uncontrollability와 유사)로 재사용할 수 있다.
    - 판소리 대목은 길기 때문에 이 논문이 보인 **조건 drift** 문제와 cross-attention 기반 해결책이 그대로 관련된다.
  - *조정이 필요한 점*
    - augmentation의 "음계 위 pitch shift"는 서양 7음 음계를 전제로 한다. 조별 음 위계에 맞춰 다시 정의해야 한다.

### 4. Symbolic Music Generation Conditioned on Continuous-Valued Emotions (arXiv 2022.03, IEEE Access 2022)
파일: `2022_sulun_symbolic-music-emotion-conditioning.md`

- **문제 설정 / 동기**
  - 기존 감정 조건 생성은 4사분면 같은 소수의 범주형 레이블과 수백 곡 규모 데이터(VGMIDI 204, Panda et al. 193, EMOPIA 387)에 머물렀다.
  - Russell circumplex의 연속 valence/arousal로 미묘한 감정까지 제어하려는 것이 목표다.
- **핵심 방법**
  - **데이터**
    - LMD-matched를 MSD와 Spotify API로 연결해 audio feature를 얻었다(**Lakh-Spotify**, 34,791곡).
    - valence는 Spotify 값을 쓴다. arousal은 Spotify energy가 timbre에 민감해 MIDI에서 쓸모가 떨어졌기 때문에 **MIDI note density**로 대체했다.
    - 둘 다 [−1, 1]로 정규화했다.
  - **모델**: Music Transformer(relative PE, 20층, 768 dim, 약 145M param). LPD-5-full로 비조건 사전학습한 뒤 조건 모델로 fine-tune했다.
  - **조건 주입 3종 비교**
    - (a) **discrete-token**: 5개 bin으로 양자화한 control token을 시퀀스 앞에 prefix로 둔다. 학습 chunk가 마디 시작에서 잘린 경우에만 붙는다.
    - (b) **continuous-token**: 각 연속값을 linear layer로 embedding 크기로 만들어 시퀀스 앞에 붙인다.
    - (c) **continuous-concatenated**: 두 값을 하나의 192차원 vector로 만들어 **모든 token embedding(576차원)에 feature 차원으로 concat**한다.
  - 추론 중 조건값을 바꾸는 dynamic conditioning을 지원한다.
  - discrete-token은 sliding window 추론에서 입력이 앞에서부터 잘릴 때 control token도 함께 사라진다.
- **데이터셋**: 사전학습 LPD-5-full 96,119곡, 조건 fine-tune LPD-5-matched 27,361곡, test 1,437곡.
- **주요 결과**
  - **NLL / Top-1**: vanilla 0.7445 / 0.7784, discrete-token 0.7375 / 0.7885, continuous-token 0.7122 / 0.7895, **continuous-concatenated 0.7075 / 0.7913**.
  - **감정 준수**
    - 측정 방법: 별도 8층 Music Transformer regressor로 생성물의 V/A를 예측하고, 조건과의 normalized L1 오차를 계산한다. 조건은 25쌍이고 조건마다 8개를 생성했다.
    - 오차: discrete-token 0.2164, continuous-token 0.1951, continuous-concatenated 0.1948.
  - 저자들의 해석: 조건은 곡 전체에 영향을 주는 global 정보다. 따라서 local token과 같은 위치에 두기보다 모든 embedding에 섞는 편이 유리하다.
- **한계**
  - Spotify valence는 audio 기반의 **약한 레이블**이다.
  - MIDI로는 timbre를 표현할 수 없어 energy 같은 feature는 쓸 수 없었다.
  - 주관 청취 평가가 없다.
  - continuous-token과 continuous-concatenated의 오차 차이는 매우 작다(0.1951 vs 0.1948).
- **판소리 관점 시사점**
  - *차용할 점*
    - **조건을 모든 token embedding에 concat/add하는 방식**은 판소리처럼 긴 대목을 sliding window로 생성할 때 mode 정보가 사라지지 않게 하는 가장 단순한 방법이다.
    - dynamic conditioning은 대목 안의 조 전환이나 감정 강도 변화를 표현하는 데 쓸 수 있다.
    - **조(discrete) + 표현 강도/감정(continuous)을 분리**해 동시에 넣는 설계의 선례가 된다.
    - regressor/classifier 기반 adherence 평가 프레임은 **mode classifier 기반 평가**로 바로 옮길 수 있다.
    - audio에서 얻은 레이블을 MIDI에 붙인 방식은 판소리 음원에서 조 레이블을 얻어 symbolic 데이터에 약레이블로 붙이는 전략과 같은 구조다.
  - *경고*
    - "timbre에 민감한 속성은 MIDI 조건으로 학습되지 않는다"는 관찰은, 발성과 음색으로 정의되는 조의 측면(예: 경드름·설렁제의 창법적 특성)을 symbolic 단계만으로 담을 수 없다는 직접적 근거다. **mode label을 DiffSinger 단계까지 함께 전달해야 한다.**

### 5. MuseCoco: Generating Symbolic Music from Text (2023.05, arXiv preprint)
파일: `2023_lu_musecoco-text-to-symbolic-music.md`

- **문제 설정 / 동기**
  - text-to-audio 결과물은 편집하기 어렵다.
  - 기존 text-to-symbolic(BUTTER, Wu & Sun의 BART)은 텍스트-음악 paired data가 부족해 제어 정확도와 음악성이 낮다.
- **핵심 방법**
  - **2단계 분리**
    - (1) **Text-to-attribute**: BERT-large 입력에 attribute 수 m만큼 [CLS_i] token을 붙이고, attribute별 classification head로 값을 예측한다.
    - (2) **Attribute-to-music**: attribute 값을 **prefix token** s_1…s_m과 [SEP]로 음악 token 앞에 붙인다. prefix에는 position embedding을 쓰지 않는다.
  - **Attribute 12종**
    - 객관적 attribute: instrument, pitch range(옥타브 수), rhythm danceability, rhythm intensity, bar, time signature, **key(major/minor/NA만 존재)**, tempo, time. 모두 MIDI에서 규칙으로 추출하며, key는 "note pitch 기반 음악 규칙"으로 판정한다.
    - 주관적 attribute: artist, genre, emotion. 기존 레이블 데이터셋에서 가져온다.
  - 학습 시 일부 attribute를 **NA token으로 무작위 치환**해, 일부만 지정된 조합에도 대응하게 한다.
  - text-attribute 쌍은 attribute별 template을 조합하고 ChatGPT로 다듬어 합성한다.
  - **백본**: REMI 유사 표현, Linear Transformer 16층, 203M param, 최대 16마디. 1.2B 규모의 xlarge도 학습했다.
- **데이터셋**: MMD, MetaMidi, EMOPIA, POP909, Symphony, Emotion-gen(내부 데이터)을 필터링해 947,659 MIDI를 만들고, 각 MIDI에서 16마디 이내 clip 3개를 추출했다. text-to-attribute 학습에는 합성 샘플 1,125천 개를 썼다.
- **주요 결과**
  - **Baseline 대비 (Table 4, 1–5점; Musicality / Controllability / Overall / ASA)**
    - MuseCoco 4.06 / 4.15 / 4.13 / 77.59%
    - GPT-4 2.79 / 3.07 / 2.81 / 57.64%
    - BART-base 2.19 / 2.02 / 2.17 / 31.98%
    - 청취 평가자는 19명이다.
  - **Text-to-attribute**: head가 하나일 때 ASA 60.09%, multi-head는 99.96%. ChatGPT refine을 추가하면 75.88%에서 78.11%가 됐다.
  - **Attribute-to-music 제어 정확도**: 평균 80.42%.
    - time signature 99.14%, tempo 92.71%
    - **key 57.42%**, octave 61.56%
    - emotion 69.45%, genre 73.08%, artist 50.03%
  - **제어 방식 비교** (축소 모델; musicality / 평균 control accuracy)
    - Embedding(token embedding에 더함) 2.97 / 36.94%
    - Conditional LayerNorm 3.11 / 47.46%
    - **Prefix 3.15 / 67.40%**
  - **모델 크기**: 객관적 attribute 평균 정확도가 203M 모델 83.63%, 1.2B 모델 87.15%였다.
- **한계**
  - 긴 시퀀스를 고려하지 않는다(16마디).
  - attribute 집합이 제한적이고, key는 장/단 2값뿐이다.
  - text가 합성 데이터라 실제 사용자 입력 분포와 다를 수 있다.
  - 주관적 attribute 평가는 소규모 청취로만 이뤄졌다.
- **판소리 관점 시사점**
  - *차용할 점*
    - **"조 = 하나의 attribute prefix token"**, NA token을 이용한 attribute dropout, attribute별 control accuracy 보고 방식은 그대로 채택할 수 있다.
    - 객관적 attribute를 규칙으로 추출하는 self-supervised 방식은 판소리 symbolic 데이터에서 장단, 음역, 빠르기, 음절당 note 수(melisma 밀도) 같은 attribute를 자동으로 추출하는 데 응용할 수 있다.
  - *경고*
    - **binary key(장/단)조차 57.42%에 그쳤다**는 사실이 핵심이다. 조성처럼 전체 note 분포에서 "창발"하는 attribute는 prefix token 하나로는 잘 제어되지 않는다. 판소리의 5개 이상 조를 label만으로 구분하려면 더 강한 장치가 필요하다(아래 시사점 절 참고).
    - text-to-attribute 단계는 조 레이블을 이미 알고 있는 L2M 설정에서는 불필요하다.

### 6. MelodyGLM: Multi-task Pre-training for Symbolic Melody Generation (arXiv 2023.09; header상 IEEE TASLP 2026)
파일: `2026_wu_melodyglm-multi-task-pretraining.md`

- **문제 설정 / 동기**
  - NLP식 사전학습(BERT의 무작위 masking 등)은 melody의 다중 스케일(국소 motif와 전역 반복)과 다차원(pitch, rhythm, 둘의 상호작용) 구조를 잘 포착하지 못한다.
  - 대규모 공개 melody 데이터도 부족하다.
- **핵심 방법**
  - **GLM식 autoregressive blank infilling**을 쓴다. unified encoder-decoder로, prefix는 bidirectional, suffix는 autoregressive attention mask를 적용한다.
  - **Multi-task 목적함수**
    - (a) **melodic n-gram** infilling: pitch n-gram(상대 음정), rhythm n-gram(상대 onset), combined n-gram. 각각 길이의 15%를 mask한다. n은 12 이하이고, t-statistic 상위 25%로 lexicon을 만든다.
    - (b) **long span** infilling: 단일 span으로 길이의 50%를 mask한다.
  - **표현**: OctupleMIDI 유사 compound token(tempo 7구간, bar, position, pitch, duration). <SEG> token으로 규칙 기반 phrase 경계를 표시한다. positional encoding 대신 bar/position embedding을 쓴다.
  - **모델**: 4층 encoder/decoder, 약 53M param.
  - **명시적 조건 제어(key, mode, style 등)는 없다.** 저자들도 controllable generation을 future work로 남겼다.
- **데이터셋**: 약 160만 원시 데이터에서 정제·중복제거해 **MelodyNet 444,102 melody**를 구축했다(4/4, 단선율). fine-tune에는 Wikifonia 3,028곡을 9:1로 나눠 썼다.
- **주요 결과**
  - 초록 기준으로 melody continuation 주관 평가에서 consistency, rhythmicity, structure, overall이 평균 0.82, 0.87, 0.78, 0.94 개선됐다.
  - Table 6 (continuation, 1–10점): Multi-task overall 7.72, Human 8.34, Scratch 6.23.
  - Table 7 (inpainting): Multi-task overall 7.88, Human 8.10. "인간 수준에 근접"했다.
  - 객관 지표 종합 순위 1위(Total score 25)다. LMD로만 사전학습하면 4위(51), Scratch는 8위(85)로, 대규모 데이터의 효과를 보여 준다.
  - **Ablation**
    - melodic 4-gram이 8-gram과 12-gram보다 우수했다.
    - corruption ratio 조합은 long 50% / n-gram 15%가 최적이었다.
  - 청취 평가자는 10명이다.
- **한계**
  - 조건 제어가 없다.
  - 4/4 단선율로 제한되고, 서양 대중음악·민요 중심 데이터다.
  - 저자들 스스로 "객관 지표들이 서로 독립이 아니며, 특정 feature 유사도가 지각 품질을 보장하지 않는다"고 밝힌다.
- **판소리 관점 시사점**
  - *차용할 점*
    - 판소리 데이터는 극히 적다. 따라서 대규모 일반 melody로 **사전학습한 뒤 판소리로 fine-tune하는 전이 전략**의 근거가 된다.
    - **판소리 코퍼스에서 n-gram lexicon을 따로 구축**하면 시김새, 꺾는목, 종지형 같은 조 특유 패턴을 masking 단위로 쓰는 domain-specific 사전학습이 가능하다.
    - mode classification을 auxiliary task로 추가하는 multi-task 확장도 가능하다. 이는 이 논문에 없는 우리 쪽 제안이다.
    - 상대 음정 표현은 창자마다 다른 절대 음높이(청)를 정규화하는 데 유리하다.
  - *주의할 점*
    - 이 논문은 conditioning 기법 자체를 제공하지 않는다.
    - 상대 표현만 쓰면 "중심음 대비 위치"라는 mode 정보가 약해지므로, 중심음 기준 degree 정보를 따로 보존해야 한다.

### 7. Text2midi: Generating Symbolic Music from Captions (arXiv 2024.12, AAAI 2025)
파일: `2025_bhandari_text2midi-symbolic-music-captions.md`

- **문제 설정 / 동기**
  - MuseCoco의 2단계 파이프라인은 학습과 추론에 시간이 많이 든다.
  - MidiCaps(Lakh MIDI에 자유 형식 caption을 붙인 데이터셋)가 공개되면서 end-to-end text-to-MIDI가 가능해졌다.
- **핵심 방법**
  - **frozen FLAN-T5 encoder**로 caption을 embedding한다.
  - Transformer decoder(18층, 8 head, 272M param 중 159M 학습)가 **cross-attention**으로 이를 참조해 REMI+ token(MidiTok; program, time signature 포함)을 autoregressive하게 생성한다.
  - **사전학습**: SymphonyNet 46,359곡에서 music21로 time signature, key, BPM, 악기를 추출해 10종 template으로 pseudo caption을 만들었다.
  - **Fine-tune**: MidiCaps를 사용하고, 매 iteration 50% 확률로 caption 문장의 20–50%를 생략한다(sentence omission). 불완전한 사용자 입력에 대한 강건성을 높이기 위해서다.
  - 입력 길이는 2,048 token이다.
- **데이터셋**: SymphonyNet 46,359곡(사전학습), MidiCaps 168,401곡(약 90%를 학습에 사용). 평가는 MidiCaps test에서 100개 샘플로 했다.
- **주요 결과** (Table 2; text2midi / GT(MidiCaps) / MuseCoco)
  - Compression ratio 2.31 / 3.43 / 2.12 (p<0.0001)
  - CLAP 0.22 / 0.26 / 0.21
  - Tempo Bin 39.70% vs MuseCoco 21.71%, TBT 65.80% vs 54.63%. 두 차이 모두 p>0.1로 유의하지 않다.
  - **Correct Key 33.60% vs 13.70%, CKD 35.60% vs 14.59%** (p<0.0001)
  - **청취 평가**(11명, 1–7점; text2midi / MuseCoco / GT)
    - Key matching 3.64 / 3.36 / 4.61
    - Chord matching 2.50 / 2.00 / 3.20
    - Tempo matching 5.42 / 4.94 / 5.89
  - **추론 시간**: 40초 분량 MIDI 생성에 text2midi 약 55초, MuseCoco 약 120초.
- **한계**
  - key 일치율이 여전히 낮다(CK 33.6%).
  - caption 일부 지시(예: church organ)를 무시한다.
  - caption은 곡 전체를 설명하지만 학습은 앞부분만 사용한다.
  - 청취 평가 규모가 작다.
  - key 판정이 music21 key 추출(장/단 체계)에 의존한다.
- **판소리 관점 시사점**
  - *참고할 점*
    - frozen 사전학습 text encoder + cross-attention 구조는 가사(음절) 조건을 넣는 L2M encoder-decoder와 구조가 같다. 그래서 **가사 encoder 출력과 mode/스타일 조건을 같은 cross-attention memory에 함께 두는 설계**를 참고할 수 있다.
    - sentence omission은 조건 dropout 기법으로 쓸 수 있다.
  - *전이되지 않는 점*
    - 판소리 조 이름이나 시김새 용어는 FLAN-T5 사전학습 분포에 거의 없을 것이다. 판소리 caption 데이터도 존재하지 않는다. 따라서 **자유 텍스트 caption을 주 조건 경로로 쓰는 것은 부적합**하다.
    - CK 지표처럼 music21 key 추출에 의존하는 평가는 판소리 조에 쓸 수 없다.

---

## 발전 흐름 분석

**1. "조건을 무엇으로 보는가"의 변화: 국소 음악 문맥 → 추상 구조 → 전역 레이블 → 자연어**

- 2019년 Genchel은 조건을 *note마다 따라붙는 음악적 문맥*(현재/다음 chord, 마디 내 위치)으로 다뤘다.
- 2021년의 두 논문은 조건을 *음악 내용 자체의 추상화*로 바꿨다. Dai의 basic melody와 rhythm form, Shih의 theme fragment가 그렇다. 조건이 "레이블"이 아니라 "선율 재료"가 된 것이다.
- 2022–2023년에는 감정, 장르, key, 악기 같은 *전역 attribute 레이블*로 넘어갔다(Sulun, MuseCoco).
- 2024년 Text2midi는 이 attribute들을 다시 *자연어 caption* 안에 녹여, 조건 공간을 열린 형태로 만들었다.
- 이 흐름은 사용성(누가 조건을 줄 수 있는가) 면에서는 진보다. 그러나 **조건이 추상적·전역적일수록 준수율은 떨어지는 경향**이 수치로 드러난다.
  - Dai처럼 조건이 생성물과 같은 형식의 음악 표현이면 제어 정확도가 92–95%다.
  - MuseCoco의 key label은 57%, Text2midi caption의 key는 34%다.

**2. 주입 위치 논쟁: prefix vs. 매 step vs. cross-attention**

- 서로 다른 논문이 상반된 결론을 낸다.
  - MuseCoco는 prefix token(67.40%)이 embedding 합산(36.94%)이나 conditional LayerNorm(47.46%)보다 훨씬 우수하다고 보고했다.
  - Sulun은 prefix discrete token보다 **모든 token에 concat**한 방식이 NLL과 감정 오차 모두 우수하다고 보고했다.
- 두 결과는 실험 설정 차이로 설명된다.
  - MuseCoco는 16마디 clip이 context window 안에 다 들어가므로 prefix가 잘리지 않는다.
  - Sulun은 긴 곡을 sliding window로 생성하므로 prefix가 잘려 나가고, 매 step 주입이 유리해진다.
  - Theme Transformer는 같은 문제(조건 영향력의 시간적 감쇠)를 별도 encoder memory와 PE 재정렬로 풀었다.
- 공통 교훈: **생성 길이가 context보다 길어지면 조건은 매 step 또는 별도 memory로 주입해야 한다.** 판소리 대목은 길기 때문에 이 교훈이 직접 적용된다.
- 같은 "embedding" 계열이라도 *합산*(MuseCoco, 성능 나쁨)과 *concat*(Sulun, 성능 좋음)은 결과가 달랐다. 다만 두 실험의 과제와 지표가 달라 직접 비교할 수는 없다.

**3. 데이터 병목의 우회: 규칙 추출 → 약레이블 → 합성 텍스트 → pseudo caption → 대규모 사전학습**

- 조건-음악 쌍 데이터 부족은 모든 논문의 공통 문제였고, 해법은 점점 "레이블이 없는 데이터를 최대한 활용"하는 쪽으로 이동했다.
  - Genchel: 수작업 chord가 있는 수백 곡
  - Dai: 분석 알고리즘으로 framework 자동 추출
  - Shih: contrastive 학습과 군집화로 theme 자동 추출
  - Sulun: audio API에서 약레이블 차용
  - MuseCoco: 규칙 기반 attribute 추출 + LLM으로 합성한 텍스트
  - Text2midi: music21 pseudo caption 사전학습
  - MelodyGLM: 레이블 없는 44만 곡 사전학습
- 이 흐름은 판소리처럼 **레이블과 데이터가 모두 희소한 도메인**에 가장 직접적인 방법론을 제공한다.

**4. 해결된 것과 남은 것**

- **해결된 것**
  - 단일 token으로 표현되고 결정적으로 측정되는 attribute는 거의 해결됐다. MuseCoco에서 time signature 99.14%, tempo 92.71%였다.
  - theme 반복과 구조 유지는 Theme Transformer, MusicFrameworks, MelodyGLM에서 크게 개선됐다.
- **남은 것**
  - **조성(key/tonality) 제어**: MuseCoco 57.42%(장/단 2값), Text2midi CK 33.60%. 청취 평가 key matching도 GT 4.61 대비 3.64에 그친다.
  - **주관적 스타일**: MuseCoco에서 artist 50.03%, emotion 69.45%였다.
- **해석**: 조성은 특정 token 하나가 아니라 *전체 pitch 분포, 종지, 음 위계에서 창발하는 속성*이다. 그래서 레이블 하나로 "지시"하기 어렵다. 조성을 강하게 보장한 사례는 오히려 Dai처럼 **표현 자체를 scale degree로 바꿔 조성을 구조적으로 고정**한 경우였다.

**5. 평가 패러다임의 변화와 한계**

- 평가는 다음 순서로 발전했다.
  - 우도와 분포 통계(NLL, MGEval, BLEU; Genchel)
  - 조건-생성 일치 재분석(Dai의 basic melody 재추출, Shih의 embedding 거리)
  - 학습된 판별기(Sulun regressor, MuseCoco attribute accuracy)
  - cross-modal 유사도(Text2midi CLAP)
- 그러나 key 판정은 끝까지 서양 장/단조 규칙이나 music21 같은 *서양 조성 전제 도구*에 의존한다.
- Genchel과 MelodyGLM 모두 "학습 지표·객관 지표의 개선이 지각 품질 개선을 보장하지 않는다"고 경고한다.
- **모든 논문이 12-TET 정수 MIDI pitch를 사용**하며, 미분음, 연속 pitch, 시김새를 표현할 수단은 전혀 다루지 않는다.

---

## 우리 연구에 대한 시사점

### 1. 판소리 mode label 조건화 메커니즘 권고 (우선순위 순)

1. **표현 수준의 mode 구조화 (가장 강한 장치)** — Dai의 scale-degree 표현과 MelodyGLM의 상대 표현에서 착안
   - pitch를 "절대 MIDI 번호"가 아니라 **"조별 중심음 기준 degree + 음 위계 역할(주요음/경과음/꺾는음 등) + 미분음 offset"**으로 표현한다.
   - 판소리는 창자마다 청(절대 음높이)이 다르므로 중심음 기준 정규화가 자연스럽다.
   - 이렇게 하면 label만으로는 57% 수준에 그쳤던 조성 제어 문제를 표현 단계에서 상당 부분 우회할 수 있다.
   - 추가로, 조별로 허용되지 않는 degree를 decoding에서 masking하는 **constrained decoding**도 고려할 만하다. 이는 리뷰한 논문들에는 없는 우리 쪽 제안이다.
2. **이산 mode embedding을 매 token에 주입 + prefix token 병행** — Sulun과 MuseCoco의 결과를 종합
   - 판소리 대목은 길기 때문에 prefix 하나만으로는 sliding window 추론에서 조건이 사라질 위험이 있다.
   - 학습 가능한 mode embedding을 **모든 음절/note 위치의 embedding에 concat**하고, 동시에 시퀀스 앞에 mode prefix token을 둔다.
   - mode label은 **phrase(또는 음절) 단위의 시간 가변 시퀀스**로 설계해, 대목 안의 조 전환에 대응한다(Genchel의 note별 chord 조건, Sulun의 dynamic conditioning 참고).
   - MuseCoco식 **NA token(attribute dropout)**으로 mode 미지정 생성도 지원한다.
3. **조별 exemplar 선율 cross-attention** — Theme Transformer에서 착안
   - 조 이름만으로 전달하기 어려운 **특징적 선율형과 시김새 패턴**을 조별 대표 fragment 집합에서 retrieval해 encoder memory로 넣는다.
   - L2M이 이미 가사 encoder를 쓴다면, 가사 memory와 mode-exemplar memory를 병렬 cross-attention으로 두고 gating하는 구조가 자연스럽다.
4. **계층적 2단계 생성** — MusicFrameworks에서 착안
   - (a) 가사 음절과 mode 조건에서 **골격선율(주요음 진행)과 음절 duration**을 먼저 생성한다.
   - (b) 골격, mode, 장단을 조건으로 **melisma와 시김새 note를 실현**한다.
   - DiffSinger 입력과의 경계를 정하기도 쉽다. note 단위로 표현 가능한 것은 (a)·(b)에서 symbolic으로 처리하고, 떠는목처럼 연속 pitch로만 표현되는 것은 DiffSinger의 pitch 곡선 쪽에 맡긴다.
5. **사전학습 + 판소리 특화 auxiliary task** — MelodyGLM에서 착안
   - 일반 melody 코퍼스로 사전학습한 뒤 판소리로 fine-tune한다.
   - 판소리 코퍼스에서 추출한 n-gram(시김새·종지형) lexicon으로 infilling 목적함수를 구성한다.
   - **mode classification을 auxiliary loss**로 추가한다.
6. **비권장: 자유 텍스트 caption 경로**(Text2midi, MuseCoco stage 1)
   - 조 레이블은 이미 이산 값으로 주어진다.
   - 판소리 용어는 범용 text encoder에 잘 표현되지 않을 것이다.
   - 판소리 caption 데이터도 없다.

### 2. Mode adherence 측정 방법

리뷰한 논문들의 지표를 판소리용으로 바꾸면 다음 조합을 권장한다.

- **Mode classifier accuracy / confusion matrix** (Sulun regressor, MuseCoco attribute accuracy 방식)
  - 실제 판소리 symbolic 데이터로 조 분류기를 학습하고, 생성물에 대한 분류 정확도를 조건별로 보고한다.
  - 계면조와 평조처럼 구성음이 겹치는 쌍은 **혼동 행렬로 쌍별 판별력**을 함께 보고한다.
  - 분류기가 생성 모델과 같은 데이터로 학습되면 편향될 수 있으므로, 데이터를 분리해야 한다.
- **Degree histogram 및 음 위계 분포 거리** (MGEval PCH KL, MelodyGLM pitch similarity, Theme Transformer pitch class consistency의 변형)
  - 12-pitch-class histogram 대신 **중심음 기준 degree(미분음 bin 포함) histogram**을 조별 참조 분포와 비교한다(overlap 또는 KL).
- **종지·주요음 통계** (Dai의 phrase/section 끝 tonic 확률)
  - phrase와 대목 끝에서 조별 종지음이 나오는 비율을 실제 데이터 비율과 비교한다.
- **조 특유 n-gram/시김새 패턴 재현율** (MelodyGLM n-gram lexicon)
  - 조별로 유의한 interval/rhythm n-gram의 출현 빈도를 실제 데이터와 비교한다.
- **Embedding prototype 거리** (Theme Transformer의 uncontrollability)
  - contrastive melody embedding 공간에서 생성 phrase와 조별 prototype 사이의 거리를 측정한다.
- **전문가 청취 평가** (MuseCoco의 controllability, Text2midi의 key matching Likert)
  - 판소리 전공자가 "의도한 조로 들리는가"를 평가하고, 가능하면 조 식별 강제선택 과제로 구성한다.
  - DiffSinger로 합성한 음원과 symbolic 렌더링을 **둘 다 평가**한다. 그래야 symbolic 단계와 합성 단계 중 어디서 mode 정체성이 손실되는지 분리할 수 있다.
- **music21 같은 서양 key finder 기반 지표(Text2midi CK, MuseCoco key 규칙)는 사용하지 않는다.**

### 3. Open gaps (이 섹션 논문들이 다루지 않은 것)

- **비(非)12-TET pitch**: 7편 모두 정수 MIDI pitch(88건반 또는 0–127)로 양자화한다. 판소리의 미분음, 꺾는목의 음 꺾임, 떠는목의 농현성 떨림을 symbolic 단계에서 어떻게 나눌지에 대한 선례가 없다. note + cents offset token, 시김새 유형 token, DiffSinger f0 모델에 위임하는 방식 등을 비교 실험해야 한다.
- **음계가 아니라 시김새·발성·음색으로 정의되는 조**
  - 경드름이나 설렁제처럼 창법과 선율형이 정체성의 큰 부분인 조는 pitch-class 기반 조건으로 충분히 구분되지 않을 가능성이 크다.
  - Sulun이 보고했듯 timbre에 민감한 속성은 MIDI로 학습되지 않는다.
  - 따라서 **mode label을 symbolic 생성기와 DiffSinger 모두에 전달하는 2-단 조건화**가 필요하다. 조별 시김새 패턴을 exemplar나 n-gram으로 명시하는 장치도 필요하다.
- **가사-선율 정렬과 melisma**: 이 섹션의 어떤 논문도 가사 음절 정렬, 음절당 다음(多音) 배분, 한국어 운율을 다루지 않는다. Genchel의 pitch/duration 상호조건과 Dai의 rhythm 선행 생성 정도만 간접 참고할 수 있다. 정렬 문제는 A 섹션(lyrics-to-melody) 기법과 결합해야 한다.
- **장단(리듬 주기) 조건**: 모든 논문이 4/4(또는 서양 박자표)를 전제로 한다. 진양, 중모리, 자진모리 같은 장단 단위의 위치 표현은 Genchel의 bar position, Dai의 박 단위 pattern, MelodyGLM의 bar/position embedding을 장단 주기로 재정의해 직접 설계해야 한다.
- **조 전환과 장기 구조**: 대목 안의 조 전환이나 대목 간 관계 같은 장기 구조를 조건과 함께 다룬 연구는 없다. Theme Transformer도 theme "발전"에는 실패했다.
- **평가 도구의 부재**: 판소리 조 분류기, 조별 참조 분포, 전문가 평가 프로토콜이 모두 새로 만들어야 하는 연구 기여 영역이다.
- **데이터 규모**: 감정 레이블 데이터가 수백 곡일 때 제어가 어려웠다는 점, 대규모 사전학습의 효과가 컸다는 점(MelodyGLM Scratch 8위 → Multi-task 1위)을 함께 보면, **일반 melody 사전학습 → 판소리 fine-tune과 약레이블(음원 기반 조 판별) 확장**이 현실적인 경로다.
