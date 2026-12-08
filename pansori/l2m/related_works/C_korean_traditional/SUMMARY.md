# C. 한국 전통음악 및 비서구 선법(modal) 음악의 계산적 연구 요약

이 섹션의 논문들은 서양 오선보·평균율·고정 박자(meter) 가정으로는 잘 표현되지 않는 한국 전통음악(민요, 시나위, 정악, 판소리)과 이란 radif를 컴퓨터로 **표현하고, 분석하고, 생성하는** 방법을 다룬다. 핵심 난제는 세 가지다. (1) 토리(tori)나 조(jo) 같은 선법 개념이 음계(pitch set)만이 아니라 시김새(sigimsae, 장식음), 관용 선율형, 음색까지 얽힌 다차원 개념이라 단일 레이블이나 pitch-class 분포로 환원되지 않는다. (2) 연속적인 pitch 움직임(요성, 꺾는 음, 퇴성)이 음악적 의미를 실어 나르기 때문에 note 단위 MIDI로 바꾸면 결정적인 정보가 사라진다. (3) 기호화된(symbolic) 데이터셋이 거의 없거나 규모가 작아서, 표현 설계(encoding)와 사전학습, 자기지도학습(self-supervised learning)으로 데이터 부족을 메워야 한다.

---

## 연도별 발전 타임라인

| 연도 | 논문(모델명) | 학회 | 핵심 기여 | 이전 연구 대비 개선점 |
|---|---|---|---|---|
| 2023 (4월) | Fantastic AI Sinawi (GRU 기반 선율 language model) | Journal of Digital Contents Society 24(4) (작품은 ISMIR 2022 Music Program에서 실연) | 남도시나위(육자배기토리 = 남도계면조) 악보를 직접 사보해 symbolic 데이터셋으로 만들고, 단선율 데이터 9,848곡으로 사전학습한 뒤 장단별로 fine-tuning한 생성 모델을 만들었다. 시김새는 가상악기 주법을 쓰는 규칙으로 렌더링했다. | 기존 국악 생성 연구(35곡 LSTM/Transformer 비교, 기하학적 구조 학습)와 달리 사전학습과 미세조정으로 데이터 부족을 해결했다. 장단(굿거리/자진모리)별로 모델을 분리했고, 꺾는 목과 떠는 목을 후처리 규칙으로 구현했다. |
| 2023 | Finding Tori (pitch contour CNN + triplet SSL) | ISMIR 2023 | 약 700시간 분량의 MBC 『한국민요대전』 F0 contour로 자기지도 임베딩을 학습했다. 218곡에 토리를 수동 레이블해 공개했다. | 전통적인 pitch histogram(nDCG 0.783, 정확도 0.744)과 지역 레이블 지도학습보다 SSL 임베딩(nDCG 0.853, 정확도 0.848)이 토리를 더 잘 포착했다. 음계뿐 아니라 장식음과 관용구까지 반영된 것으로 해석된다. |
| 2024 | Six Dragons Fly Again (JG-like encoding + beat counter, seq2seq Transformer, BERT-like MLM) | ISMIR 2024 | 최초의 기계 판독 가능한 정간보 데이터셋(85곡, 28,010 정간)을 OMR로 구축했다. 정간 내부 위치(0–15)로 리듬을 표현하는 JG-like encoding과 beat counter embedding을 제안했다. 이 시스템으로 15세기 치화평·취풍형을 6성부 합주로 복원해 국립국악원 정악단이 실연했다. | REMI-like와 ABC-like 인코딩보다 복잡한 대금 선율에서 F1이 높았다(0.614 vs 0.532/0.542). beat counter가 없으면 length match가 0.135 수준으로 붕괴했다. 시김새를 토큰으로 직접 포함했다. |
| 2024 | Towards Computational Analysis of Pansori Singing | ISMIR 2024 LBD | 판소리 적벽가의 음원(채수정)과 오선보 전사(박송희 바디, MusicXML)를 짝지어, F0 histogram과 note histogram으로 우조/계면조를 비교했다. n-gram 패턴별 F0 contour도 비교했다. | 판소리를 audio–score 쌍으로 다룬 첫 계산적 분석이다. 악보만 쓰던 기존 음악학 분석의 한계(요성, 포르타멘토 손실)를 F0로 보완했다. |
| 2025 | Radif Corpus | ISMIR 2025 | 이란 radif 전체 13 dastgāh/āvāz, 비정박(non-metric) 228 gūsheh(43,441 notes, 약 281분)를 CSV, MIDI(pitch bend로 quarter-tone 표현), MusicXML로 구축했다. 계층 구조는 bracket 표기로 담았다. | 기존 Mīrzā 'Abdollāh radif MIDI 연구나 Shour Corpus와 달리 radif 전체를 포괄한다. 미분음, 비정박 리듬(1/2/4/8 단위), 계층 구조, 통계 메타데이터를 함께 제공한다. |
| 2026 | Frame-Level Pansori Mode Classification (Mel/F0/MIDI/CultureMERT CRNN + ensemble) | ISMIR 2026 | 다섯 바탕 전체에 걸쳐 46시간 분량의 frame-level 판소리 조 레이블(7범주)을 박사급 전문가가 주석했다. 4가지 입력 표현을 Daemok-Shared/Work-level split으로 비교했다. | 처음으로 판소리 조(jo)를 frame 단위 sequence labeling으로 정식화했다. 표현별 강점이 음계(MIDI), 시김새(F0), 음색(Mel)으로 갈린다는 것을 정량·정성적으로 보였다. 작품을 통째로 hold-out해도 주요 3개 모드는 2.1–3.6 F1 포인트만 떨어졌다. |
| 2026 | Pitch Contour Tokenization using VQ-VAE | ISMIR 2026 | 약 280시간 분량의 판소리 F0에서 128-frame contour 조각을 256개 codebook으로 양자화하는 VQ-VAE tokenizer를 만들었다. 시간·음고 변환 중 최소 오차로 재구성 손실을 계산하는 transformation-minimized reconstruction loss를 제안했다. | autoencoder+UMAP+K-Means baseline보다 segmentation shift 일관성이 크게 좋아졌다(KLD 1.747→0.531, Acc 0.100→0.519). 레이블 없이 학습한 token만으로 시김새 분류 F1 0.331(vocal)을 얻었고, 우조/계면조를 가르는 장식 token을 발견했다. |

> 정렬 기준: 공개 시점. Sinawi는 2023년 4월 저널 게재(2023년 2월 접수)여서 Finding Tori(ISMIR 2023, arXiv 2023년 8월)보다 앞선다. Six Dragons(arXiv 2024년 8월)는 Pansori LBD(arXiv 2024년 10월)보다 앞선다. 2026년 두 논문은 arXiv 번호상 Mode Classification(2608.06633)이 Pitch Contour Tokenization(2608.10979)보다 앞서고, 후자가 전자를 [24]로 인용한다.

---

## 논문별 핵심 정리

### 1. Fantastic AI Sinawi: 심층신경망 기반 국악 선율 작곡을 활용한 시나위 창작 (2023, Journal of Digital Contents Society 24(4))
`2023_park_fantastic-ai-sinawi.md` (한국어 논문)

- **문제 설정 / 동기**
  - 심층신경망 언어 모델로 국악의 고유한 선율 특징을 학습해 새 시나위 선율을 만들고, 인간 해금 연주자와 AI 반주의 합주 작품을 완성하려 했다.
  - 국악 악보는 래스터 이미지로만 존재하고 OMR 정확도가 낮다. 공개된 국악 symbolic 데이터셋도 없다.
- **핵심 방법**
  - *표현*: 각 음표를 (음고, 길이) 쌍 토큰으로 나타내고, start/end 특수 토큰을 둔다. 음고와 길이를 각각 40차원으로 embedding한 뒤 이어 붙여 80차원 입력을 만든다. 출력은 음고 softmax와 길이 softmax를 따로 계산하고, NLL 손실을 합산해 학습한다.
  - *모델*: 5층 GRU 언어 모델이다. 데이터가 작아 Transformer 대신 RNN을 골랐다. Essen Folk(9,034곡), O'Neill's(750곡), ORCHESET(64곡) 등 총 9,848곡의 서양·중국 단선율로 사전학습했다. 이어 시나위 굿거리용과 자진모리용으로 장단별 미세조정을 따로 했다. 사전학습과 시나위 데이터는 공통 어휘를 쓴다.
  - *선법/시김새 처리*: 대상을 육자배기토리(남도계면조) 중심의 남도시나위로 좁혔고, 변청·변조 부분은 데이터에서 뺐다. 시김새는 **모델 밖에서** 다룬다.
    - 데이터 정제: 길이가 없는 앞·뒤꾸밈음은 지우거나, 본음 길이를 줄여 꾸밈음에 길이를 줬다. 꺾는 목 Eb–D는 전부 D로 바꿨고, F–Eb은 붓점 리듬으로 고쳤다.
    - 렌더링: 가상악기 '삼현육각'의 key switch와 pitch bend를 쓰는 규칙으로 떠는 목(G, 굵은 요성)과 꺾는 목(D를 반음 위에서 꺾어 내림)을 구현했다.
    - 악기마다 다른 중심음(C5/C4/C3)은 C4로 통일해 어휘를 줄였다.
- **데이터셋**: 국립국악원 『한국음악 제38집: 시나위』(2010) 남도시나위 파트보를 저자가 사보 프로그램으로 직접 옮겼다. 굿거리는 40개, 자진모리는 35개 악구로 나눴고, 둘 다 12/8박이다.
- **주요 결과**
  - 정량 지표는 보고하지 않았다. 별도 test set 없이 9:1 train/val로 학습했다.
  - 사전학습은 epoch 65, 굿거리 미세조정은 84, 자진모리는 93에서 early stopping됐다.
  - 생성한 선율 150개 중 굿거리·자진모리 각 20개 악구를 골라 곡을 구성했다(굿거리 46장단, 자진모리 45장단). 해금 즉흥 연주와 실시간 인터랙티브 시각화를 결합한 공연을 ISMIR 2022 Music Program에서 실연했다.
- **한계**
  - 정량 평가와 전문가 청취 평가가 없다.
  - 시김새와 농현을 모델이 직접 생성하지 않고 전처리·후처리 규칙에 의존한다. 저자들도 향후 과제로 명시했다.
  - 데이터 규모가 매우 작고, 서양 악보 체계로 옮긴 데이터다.
  - 작품 구성 과정에 사람의 선별과 편집이 크게 개입한다.
- **판소리 mode-aware L2M → DiffSinger 관점 시사점**
  - "**골격 음 MIDI 생성 + 규칙 기반 시김새 렌더링**"이라는 2단계 파이프라인의 가장 단순한 baseline이다. DiffSinger에 넣을 때도 MIDI에는 꺾는 음의 목표음(D)만 두고, 꺾임과 요성은 F0 곡선 쪽에서 처리하는 설계와 같은 구조다.
  - 육자배기토리에서 떠는 음(G)과 꺾는 음(D↔Eb)의 위치를 규칙으로 고정한 방식은 판소리 계면조의 시김새 위치 규칙(아래 Mode Classification 논문 참고)과 직접 대응한다. 계면조 conditioning의 사전지식으로 쓸 수 있다.
  - 장단별 모델 분리라는 설계는 판소리에서 장단과 조를 함께 conditioning할 필요가 있음을 시사한다.

### 2. Finding Tori: Self-Supervised Learning for Analyzing Korean Folk Song (2023, ISMIR 2023)
`2023_han_finding-tori-korean-folk-song.md`

- **문제 설정 / 동기**
  - 토리는 음계, 주요음, 장식음, 종지음, 관용 선율형을 포괄하는 분류 체계다. 학계에서도 정의 논쟁이 이어지고 있고, 수작업 채보는 음고와 리듬을 양자화해 버리며 대규모 분석이 불가능하다.
  - 대규모 현장 녹음에서 토리가 실제로 어떻게 드러나는지 계산적으로 검증하려 했다.
- **핵심 방법**
  - *표현*: 오디오 대신 **F0 contour**를 쓴다. 방언 같은 음색 요인을 배제하고 선율 특징에 집중하기 위해서다.
    - CREPE로 10ms 단위 F0를 뽑고, confidence 0.8 미만은 0으로 마스킹한다.
    - tonic은 가장 많이 등장하는 pitch로 잡는다(100 cent bin, 10 cent 단위 탐색).
    - 입력은 tonic-normalized MIDI pitch와 confidence의 2채널이고 20Hz로 샘플링한다(30초 = 600 step).
  - *모델*:
    - 1D CNN 4층(채널 64/128/256/256, max pooling) 위에 multi-head context attention을 얹어 256차원 song embedding을 만든다.
    - **같은 곡의 다른 구간은 가깝게 두는 triplet loss**(cosine similarity, margin 0.4, positive 1개와 negative 8개)로 자기지도 학습한다.
    - 비교군으로 지역(9개) 분류 지도학습 CNN과 pitch histogram(25 bin, 124 bin)을 뒀다.
    - 합창과 타악 반주가 섞인 곡은 PANNs 기반 sound event detection으로 걸렀다.
  - *토리 처리*: 학습에 토리 레이블을 전혀 쓰지 않았다. 평가할 때만 nDCG(유사도 검색)와 Random Forest 분류(75/25 split, 30회 반복)로 임베딩과 토리의 관계를 측정했다.
- **데이터셋**
  - MBC 『한국민요대전』(1989–1995 현장 녹음): 15,861곡, 약 700시간, 153개 시군과 1,010개 마을. 메타데이터에 제목, 기계 판독 가능한 가사, 지역, 녹음일, 가창자 이름과 나이가 있다.
  - 수동 토리 레이블 218곡: 경토리 65, 메나리토리 73, 육자배기토리 49, 기타 31. 링크와 레이블은 공개됐다.
- **주요 결과**

  | Embedding | nDCG | RF Accuracy |
  |---|---|---|
  | Hist. (25 bin) | 0.783 | 0.744±0.058 |
  | Hist. (124 bin) | 0.777 | 0.722±0.054 |
  | CNN (region) | 0.792 | 0.634±0.055 |
  | **CNN (SSL)** | **0.853** | **0.848±0.039** |

  - histogram 해상도를 높여도 성능이 오르지 않았다. 지역 레이블 지도학습은 분류 성능이 오히려 낮았다. 민요가 전국으로 퍼져 지역과 토리가 일치하지 않기 때문이다.
  - UMAP 분석 결과:
    - 어사용토리와 아라리가 메나리토리와 다른 군집을 이뤘다.
    - 제주 민요는 세 군집으로 갈렸다.
    - pitch histogram UMAP에서는 이런 군집이 보이지 않았다.
  - histogram 분석에서는 평균율에서 벗어난 음고가 관찰됐다. 경토리는 D5가 낮고 E5가 높았고, 육자배기토리는 Eb이 단3도보다 약간 높았다.
- **한계**
  - 곡 단위 임베딩이라 구간별 선법 변화(판소리의 대목 내 변조)를 다루지 못한다.
  - 비전문가 무반주 가창이 대부분이라 일반화 범위가 제한된다.
  - 수작업 레이블이 218곡뿐이고 수심가토리는 거의 없다.
  - 학습된 임베딩이 구체적으로 어떤 장식이나 선율형을 포착하는지는 직접 해석하기 어렵다.
- **판소리 mode-aware L2M → DiffSinger 관점 시사점**
  - "선법은 pitch-class 분포만으로 부족하다"는 것을 정량으로 보인 근거다(histogram 0.744 → contour SSL 0.848). 따라서 mode conditioning이나 평가에 note histogram만 쓰면 불충분하다.
  - tonic-normalized F0와 confidence 2채널 입력, tonic 추정 방법은 판소리 F0 전처리(DiffSinger의 f0 target, mode classifier 입력)에 그대로 재사용할 수 있다.
  - MBC 민요 데이터에 **기계 판독 가능한 가사**가 있다는 점이 중요하다. 한국어 가사–선율의 대규모 사전학습 자원이 될 수 있다. 다만 가사와 음의 정렬(alignment)은 제공되지 않는 것으로 보인다(본문에 언급 없음).

### 3. Six Dragons Fly Again: Reviving 15th-Century Korean Court Music with Transformers and Novel Encoding (2024, ISMIR 2024)
`2024_han_six-dragons-fly-again.md`

- **문제 설정 / 동기**
  - 국립국악원 의뢰로, 『세종실록악보』에 골격 선율만 남은 치화평(512각)과 취풍형(132각)을 현대 정악(여민락 스타일) 6성부 합주로 복원하는 프로젝트다.
  - 정악은 heterophony이고 지속음이 길며 음길이 편차가 커서 ABC/REMI류 인코딩과 소량 데이터로는 학습하기 어렵다.
- **핵심 방법**
  - *표현 — JG-like encoding*: 정간 경계는 `|`, 각(gak) 변경은 줄바꿈으로 표시한다.
    - 각 음은 **정간 내부 위치(0–15)** 토큰 다음에 음고 토큰이 오는 형태다. 길이를 위치로 표현하므로 리듬 관련 어휘가 16개로 제한된다.
    - 위치 토큰이 다음 위치의 가능성을 구조적으로 제약한다. 예를 들어 위치 0이 나오면 그 정간에는 더 이상 음이 없다.
    - **시김새**는 둘로 나눈다. 길이가 있는 시김새(예: 'ㄱ')는 음고처럼 다루고, 길이가 없는 시김새(예: '^')는 해당 음 뒤에 붙는 토큰으로 넣는다.
  - *Beat counter*: positional encoding 대신 (각 index, 박 index, 정간 내부 위치)를 embedding해 note embedding에 더한다.
  - *모델*:
    - Encoder-decoder Transformer(6층, 4 head, hidden 128): 다른 악기 선율 4각을 입력으로 받아 대상 악기 4각을 생성한다.
    - BERT-like MLM(12층): piano-roll-like encoding(정간당 6 frame, symbol과 ornament feature)을 쓰고, 7가지 masking을 적용한다. 15세기 단선율을 피리 선율로 변환하는 데 쓴다.
    - 생성 순서는 피리 → 거문고 → 가야금 → 아쟁 → 해금 → 대금이다. 이후 나머지 5성부를 입력으로 각 성부를 재생성하는 refinement 단계를 거친다.
- **데이터셋**: 국립국악원 정간보 PDF에 OMR(CNN + encoder-decoder Transformer, 규칙 기반 합성 이미지로 학습)을 적용해 85곡을 구축했다. 28,010 정간이고, 악기 파트를 따로 세면 141,820 정간이다. 75/5/5 split이며 MusicXML 변환본과 함께 공개됐다.
- **주요 결과**

  | Encoding | Piri→Geom. len-match | F1 | Every→Daeg. len-match | F1 |
  |---|---|---|---|---|
  | JG-like | 0.942 | 0.679 | 1.0 | **0.614** |
  | REMI-like | 0.923 | 0.567 | 1.0 | 0.532 |
  | ABC-like | 1.0 | **0.704** | 0.903 | 0.542 |
  | JG w/o Counter | 0.135 | 0.043 | 0.269 | 0.052 |

  - 단순한 거문고 선율에서는 ABC-like가 가장 좋았고, 복잡한 대금 선율에서는 JG-like가 가장 좋았다. beat counter를 빼면 모든 인코딩이 붕괴했다.
  - 국립국악원 직원 7명이 평가한 결과, refinement 전후 점수는 다음과 같다. Scale 4.0→4.0, Sigimsae 3.4→4.0, Rhythm 2.9→3.3, Harmony 2.9→3.3. 특히 시김새 점수가 개선됐다.
  - 2024년 5월 14일(경복궁)과 6월 2일(국립국악원)에 정악단이 실연했다. 연주자들은 일부 음계 이탈음과 음역 이탈음을 직접 수정했다.
- **한계**
  - 가사 조건이 없다. 원곡은 용비어천가 가사에 붙은 곡이지만 가사는 모델링하지 않았다.
  - 정악이라는 정형화된 기보 장르에 특화돼 있다.
  - 음계 이탈음과 음역 이탈음이 생성됐다.
  - 4각 단위 moving window로 생성한다.
  - 데이터가 85곡뿐이다.
- **판소리 mode-aware L2M → DiffSinger 관점 시사점**
  - **장단 구조를 따르는 위치 기반 인코딩과 beat counter**는 판소리 장단(중모리 12박 등)의 박 위치를 L2M 모델에 명시적으로 주는 설계에 직접 쓸 수 있다. beat counter가 빠졌을 때 붕괴하는 결과는 소량 데이터에서 metrical position embedding이 필수라는 근거다.
  - 시김새를 "길이 있는 토큰"과 "길이 없는 부가 토큰"으로 나누는 방식은 note-level MIDI에 시김새 레이블을 붙이는 판소리 symbolic 표현의 템플릿이 될 수 있다. DiffSinger 입력에서는 note 속성 또는 별도 ornament 채널에 해당한다.
  - refinement 단계에서 시김새 점수가 오른 것은 반복 정제나 bidirectional 문맥이 장식 품질에 유효하다는 신호다.

### 4. Towards Computational Analysis of Pansori Singing (2024, ISMIR 2024 Late-Breaking Demo)
`2024_park_computational-analysis-pansori.md`

- **문제 설정 / 동기**
  - 판소리는 구전되며, 음악학 연구는 서양 오선보 수작업 채보에 의존해 왔다. 오선보는 음계나 리듬의 정량 비교에는 필요하지만, 유연한 선율과 즉흥성, 요성을 담지 못한다.
  - 음원과 전사를 정렬해 함께 분석하는 계산적 접근을 제안한다.
- **핵심 방법**
  - *표현*: F0(CREPE, confidence 0.6 미만 제거, 350–1000Hz 범위 밖 제거)와 MusicXML 전사를 함께 쓴다.
  - *박 정렬*: madmom RNN beat tracker로 박을 잡고, 마디당 12박이 되도록 수동으로 보정했다. 엇박과 당김음이 많은 대목(예: 11-3)은 대부분 수동으로 보정해야 했다.
  - *분석*:
    - (1) F0 histogram과 MusicXML note-duration histogram을 비교한다. 우조(D-F-G-A-C)와 계면조 주요음(원문 표기 "D-FE-(G)-A-C")에 대조해 대목별 지배 모드를 판단한다.
    - (2) MusicXML note를 (음고, 길이) 단어로 바꿔 2/3/4/6-gram 패턴을 찾고, 같은 패턴의 F0 contour를 대목 간에 겹쳐 비교한다.
  - *모드 처리*: 레이블 분류가 아니라 histogram으로 해석한다. 계면조에서는 F–E가 울음과 슬픔의 표현에 자주 쓰인다고 서술한다.
- **데이터셋**
  - 적벽가: 채수정 음반(2024)과, 채수정이 출간한 스승 박송희 바디 적벽가 전체 오선보 전사를 짝지었다.
  - 30개 대목 중 중모리 장단 대목 8개를 골랐다. 12/4박 기준 총 166마디다.
  - 가사 포함 여부나 정렬 정보는 본문에 명시되지 않았다.
- **주요 결과**: 정량 지표는 없고 정성적 결과만 있다.
  - 대목 10(계면조)은 F0와 전사 양쪽에서 E 음이 많이 쓰여 대목 3(우조)과 구별됐다.
  - 중모리 공통 리듬형 안의 요성은 대목이 달라도 깊이와 속도가 비슷했다.
  - 같은 n-gram 패턴은 서로 다른 대목에서도 F0가 거의 겹쳤다.
  - 쉼표 뒤 긴 음에서 상행 portamento가 관찰됐다.
- **한계**
  - 단일 가창자에 8대목뿐이다.
  - beat 검출에 수작업이 필요하다.
  - 모드를 정량 분류하지 않았다.
  - LBD 형식이라 방법 기술이 짧다.
- **판소리 mode-aware L2M → DiffSinger 관점 시사점**
  - **MusicXML 전사와 음원의 쌍**이라는 데이터 형태는 DiffSinger 학습 데이터(note sequence와 F0와 audio)와 구조가 같다. 같은 계보의 전사본은 L2M의 note-level target 후보다.
  - "MusicXML은 골격, F0는 요성·포르타멘토"라는 역할 분담이 확인됐다. 따라서 L2M은 note를 생성하고, DiffSinger의 pitch/variance 모듈이 요성과 상행 portamento를 생성하도록 나누는 설계가 타당하다.
  - n-gram 관용구가 대목을 넘어 거의 동일하게 재현된다는 관찰은 판소리 선율 생성에서 관용구(formula) 단위 모델링이나 검색이 유효할 수 있음을 시사한다.

### 5. Radif Corpus: A Symbolic Dataset for Non-Metric Iranian Classical Music (2025, ISMIR 2025)
`2025_kanani_radif-corpus.md`

- **문제 설정 / 동기**
  - 이란 고전음악의 핵심 레퍼토리인 radif를 전부 포괄하는 symbolic 데이터셋이 없었다. 미분음(quarter-tone)과 비정박(non-metric) 리듬 때문에 표준 MIDI와 오선보로 표현하기도 어렵다.
  - 비정박은 자유리듬과 다르다. 음길이 사이의 비례 관계는 유지된다.
- **핵심 방법(표현 설계)**
  - *음고*:
    - Koron(1/4음 낮춤)과 Sori(1/4음 높임)를 포함한 18개 음을 쓴다.
    - MIDI에서는 pitch bend +2048(= quarter tone)으로 표현한다. Koron은 반음 아래 note에 +2048을 주고, Sori는 원음 note에 +2048을 준다.
    - 옥타브는 각 dastgāh 첫 gūsheh의 최저음을 기준으로 상대 표기한다(예: Ak+1).
    - 연속 음 사이의 quarter-tone 단위 interval 열도 제공한다.
  - *리듬*: 매우 짧음, 짧음, 김, 매우 김의 4단계를 1/2/4/8 단위로 표현한다(1 = 16분음표). MusicXML에서는 곡 전체 길이를 담는 유연한 박자표를 쓰는데, 이 때문에 342/8 같은 박자표가 생기는 문제가 있다.
  - *구조*: 원전의 계층 구조를 bracket 트리로 표기한다.
  - *제외한 것*: grace note와 ornament는 넣지 않았다. shāhed(초점음), ist, khatemeh(종지음) 같은 기능음도 원전에 없고 모호해서 주석하지 않았다.
- **데이터셋**: Dariush Talai 판 Mīrzā 'Abdollāh radif를 수작업으로 전사했다.
  - 7 dastgāh와 6 āvāz(bayāt-e-kord 포함)를 합쳐 13개, 비정박 gūsheh 228개, 43,441 notes, 약 16,825초(281분)다.
  - CSV, MIDI, MusicXML 형식이며 Zenodo에 CC-BY 4.0으로 공개됐다.
- **주요 결과(통계)**
  - gūsheh 수는 Māhūr가 34개로 가장 많고, Afshārī가 4개로 가장 적다.
  - 정규화 PAI(Pathway Assembly Index) 평균은 0.47이다. shur(pitch)가 0.51로 가장 높고 afshārī(pitch)가 0.36으로 가장 낮다. dastgāh 안에서 일관된 복잡도 경향은 없었다.
  - 정규화 Damerau-Levenshtein 유사도 행렬에서 대부분의 dastgāh는 대각 블록을 이뤘지만 homāyūn은 예외였다. māhūr와 rāstpanjgāh는 서로 유사했다.
- **한계**
  - 장식음을 뺐다.
  - 단일 판본이고 전사 기반이다(오디오 정렬이 없다).
  - 기능음 주석이 없다.
  - 표준 악보 소프트웨어가 미분음 재생과 비정박 표시를 제대로 지원하지 못한다.
  - 생성이나 분류 실험이 없는 데이터셋 논문이다.
- **판소리 mode-aware L2M → DiffSinger 관점 시사점**
  - 판소리에서도 계면조의 꺾는 음과 평균율에서 벗어난 음고(Finding Tori의 관찰)를 note 단위로 표현해야 한다면 **MIDI note와 cent/pitch-bend offset**이라는 Radif 방식이 직접 참고가 된다. DiffSinger는 F0 곡선으로 받으므로 note 단위 offset을 F0 target에 반영하기도 쉽다.
  - 4단계 상대 길이와 계층 bracket 구조는 장단이 느슨한 아니리, 창조, 엇박 대목을 위한 비정박 표현 설계의 사례다.
  - dastgāh/āvāz/gūsheh라는 위계 레이블은 판소리의 바탕/대목/조 위계 메타데이터 설계와 비교해 볼 만하다.
  - 장식음을 뺀 결정은 반면교사다. 판소리 L2M에서는 장식 정보가 mode identity의 핵심이므로(아래 논문 6, 7) 같은 결정을 하면 안 된다.

### 6. Frame-Level Pansori Mode Classification with Complementary Audio Representations (2026, ISMIR 2026)
`2026_park_pansori-mode-classification.md`

- **문제 설정 / 동기**
  - 판소리 조(jo)는 음계만으로 정의되지 않는다. pitch collection, 미분음 시김새, 관용 선율형, 음색, 극적 정서가 얽힌 다차원 개념이다. 한 대목 안에서도 여러 번 바뀐다.
  - 우조와 계면조는 "도레미식 음계"가 아니라 요성과 꺾는 음의 위치로 결정된다는 음악학 기술이 있다.
  - 마캄, 라가, 마캄(아랍)과 달리 판소리 조의 계산적 연구는 없었다.
- **핵심 방법**
  - *정식화*: frame-level sequence labeling이다. 30초 segment를 단위로 하고 모든 모델이 CRNN 계열이다.
  - *4가지 입력 표현*:
    - Mel spectrogram: 128-band, 16kHz. 원음과 Demucs 분리 보컬 두 가지로 학습하며, Conv2D 3층과 BiGRU 1층으로 구성된다.
    - **MIDI piano roll**: Demucs로 분리한 뒤 Li et al. singing voice transcription(*Robust singing voice transcription serves synthesis*)으로 note를 얻는다. 10fps, 128 bin이며 Conv2D 4층과 BiGRU 2층으로 구성된다.
    - **F0**: PESTO로 추출해 confidence filtering과 5-frame median smoothing을 거친다. tonic-normalized relative pitch(octave 단위)와 confidence의 2채널이며, Conv1D 3층과 BiGRU 3층으로 구성된다.
    - **CultureMERT**: 95M 모델이다. layer 8 출력을 쓰고 마지막 encoder layer와 MLP만 fine-tuning한다.
  - *Ensemble*: Mel-Sep(전체적·연행적 축), MIDI(음계 이론 축), PESTO(미세 음고 축)의 softmax 평균이다. 각 축의 이론적 의미를 미리 부여해 구성원 간 불일치를 음악학적으로 해석할 수 있게 했다.
  - *학습*: Focal Loss(γ=2)와 역빈도 class weight를 쓰고, 10,000 iteration 학습했다.
  - *모드 처리*: 7범주(계면조, 우조, 평조, 아니리, 창조, 설렁제, 경드름)로 주석하고 4클래스로 병합한다.
    - 평조, 설렁제, 경드름은 각각 5% 미만이고 우조와 5음 음계를 공유하므로 우조 계열로 묶는다.
    - 아니리(말)와 창조(아니리와 소리의 중간, 북 반주가 정체성의 핵심)는 비선법 범주로 따로 둔다.
  - *Split*: Daemok-Shared Split은 같은 대목의 다른 가창자 18곡을 test로 둔다. Work-level Split은 바탕 단위 10-fold이고, 단가는 train에만 넣는다. 두 split의 차이로 shortcut learning을 진단한다.
- **데이터셋**: 396 트랙(46시간 02분), 다섯 바탕과 단가·기타로 구성된다. 판소리 연행·이론 박사인 공저자가 frame 단위로 주석했다. frame 레이블, 앨범 메타데이터, 코드는 GitHub에 공개된다고 명시됐다.
  - 모드 분포: 계면조 26시간 45분(58.2%), 우조 8시간 44분(19.0%), 아니리 6시간 59분(15.2%), 평조 2시간 10분(4.7%), 창조 50분(1.8%), 설렁제 20분(0.8%), 경드름 6분(0.2%)
  - 바탕 분포: 심청가 15시간 36분(154 파일), 춘향가 11시간 26분(74), 적벽가 7시간 53분(67), 흥보가 4시간 41분(40), 수궁가 3시간 34분(27), 단가·기타 2시간 51분(34)
- **주요 결과**(masked macro-F1, Daemok-Shared / Work-level)

  | Modality | Daemok-Shared | Work-level | (Work-level) Ujo / Gmj / Anr / Cj |
  |---|---|---|---|
  | Mel-Original | **0.871** | **0.785** | 0.734 / 0.872 / 0.962 / 0.571 |
  | Mel-Sep | 0.821 | 0.762 | 0.714 / 0.864 / 0.968 / 0.504 |
  | F0 (PESTO) | 0.743 | 0.683 | 0.615 / 0.826 / 0.947 / 0.343 |
  | MIDI | 0.689 | 0.626 | 0.608 / 0.785 / 0.880 / 0.233 |
  | CultureMERT | 0.696 | 0.539 | 0.424 / 0.745 / 0.805 / 0.175 |
  | Ensemble | 0.862 | 0.748 | 0.730 / 0.873 / 0.965 / 0.428 |

  - 주요 3개 모드(우조, 계면조, 아니리)는 split 차이가 평균 2.1–3.6 F1 포인트에 그쳤다. 전체 macro-F1 차이(5.9–8.6 포인트)는 거의 창조 때문이다.
  - 모든 표현에서 계면조 F1이 우조 F1보다 높았다. 저자들은 우조가 "계면조 시김새의 부재"로 정의되는, 표지가 약한 범주이기 때문이라고 해석한다.
  - 음원 분리는 창조에서만 F1을 19.9 포인트 떨어뜨렸다. 북 반주라는 단서가 사라지기 때문이다.
  - CultureMERT는 split 차이가 가장 컸고(Changjo 37.6 포인트), 우조와 계면조 구분에 특히 실패했다.
  - Ensemble은 Mel-Original을 넘지 못했다. 그래서 저자들은 이를 분석 도구로 자리매김한다.
  - *정성 분석*:
    - 표현별 강점: MIDI는 음정 관계(우조의 도–레–미 상행, 계면조의 라–미 완전4도 하행)에서, F0는 시김새(고음 요성, 도–시 반음 꺾임)에서, Mel은 음색(우조의 열린 발성과 첫 음절 강세, 계면조의 좁힌 목과 하강 dynamics)에서 단독으로 맞췄다.
    - 공통 오류 Pattern A: 빠른 템포에서 시김새가 줄어든 계면조를 우조로 판정했다.
    - 공통 오류 Pattern B: 느린 하행 mi–sol–la 윤곽의 우조를 계면조로 판정했다.
    - 창작판소리 3곡에 적용한 결과, 정철호 작품 2곡에서는 출판된 악보 분석의 모든 조 전환을 해당 가사 위치에서 복원했다.
- **한계**
  - 소수 모드(평조, 설렁제, 경드름)를 우조로 병합해 개별 구분이 불가능하다. 창조 데이터는 1.8%로 매우 적다.
  - MIDI 경로는 전사 모델 오류에 의존한다.
  - 정성 분석은 전문가 1인의 판단에 기반한다.
  - Ensemble은 정확도 측면의 이득이 제한적이다.
  - 생성 과제는 다루지 않는다.
- **판소리 mode-aware L2M → DiffSinger 관점 시사점**
  - **우리 프로젝트에 가장 직결되는 논문이다.**
    - (1) 46시간 frame-level 조 레이블은 L2M 학습 데이터에 mode conditioning label을 붙이는 직접 자원이다.
    - (2) MIDI 경로에 쓴 Li et al. 전사 모델은 SVS용 note 전사 모델이므로, 같은 파이프라인으로 판소리 음원에서 DiffSinger 학습용 note 데이터와 L2M target을 만들 수 있다.
    - (3) MIDI만으로도 Work-level masked F1 0.626(계면조 0.785, 우조 0.608)이 나온다. 즉 note 수준 출력에도 조 정보가 상당 부분 남는다. 반대로 F0와 Mel이 더 높다는 것은 **계면조와 우조 정체성의 상당 부분이 MIDI 밖(시김새 F0와 음색)에 있다**는 뜻이다.
  - 따라서 mode-aware L2M의 MIDI 출력만으로는 모드 표현이 불완전하다. DiffSinger의 pitch와 variance(음색, energy, breathiness 등) 예측에도 mode condition을 넣어야 한다.
  - 학습된 분류기를 **생성 결과의 mode accuracy 평가자**로 쓸 수 있다. MIDI 분류기는 L2M 출력을, Mel 분류기는 합성 음성을 평가한다.
  - Pattern A는 조의 실현이 장단과 템포에 따라 달라진다는 것을 보여준다. 그래서 mode와 장단 및 템포를 함께 conditioning해야 한다.
  - 아니리는 노래가 아니라 말이고, 창조는 북 반주가 핵심이다. L2M과 SVS 대상에서 제외할지, 별도로 처리할지 결정해야 한다.

### 7. Pitch Contour Tokenization using VQ-VAE and Its Application on Korean Traditional Music Analysis (2026, ISMIR 2026)
`2026_ju_pitch-contour-tokenization-gugak.md`

- **문제 설정 / 동기**
  - 계산음악학은 이산 단위(note, chord)에 기대지만, 판소리처럼 연속적인 pitch 움직임이 핵심인 전통에서는 note 분할 자체가 모호하다.
  - 기존 접근은 전문가가 정의한 범주(svara-form, IDTAP)나 미리 정한 pitch grid에 의존한다.
  - 장식 contour의 이산 어휘를 데이터에서 **레이블 없이** 학습할 수 있는지를 묻는다.
- **핵심 방법**
  - *표현*: F0(CREPE, 10ms)를 MIDI 단위로 바꾸고 median을 정규화한다. 저신뢰 frame은 제거하고, 최대 2 frame 공백은 선형 보간한다. 무성 구간이 많은 segment는 버린다.
    - **receptive field 분리**: 128 frame(1.28초) 단위의 겹치지 않는 segment마다 token 1개가 1:1로 대응한다.
    - segment마다 median을 빼서 절대 음고를 지우므로 token이 진동이나 slide 같은 *모양*만 담는다.
  - *모델*: 1D CNN 6층 encoder와 decoder, codebook 256, commitment β=2.0, AdamW, 50K updates, batch 1024.
  - ***Transformation-minimized reconstruction loss***: decoder는 2L frame을 출력한다. 여러 변환 후보 중 MSE가 최소인 것으로만 역전파한다.
    - 시간 scale S={1, 1.08, 1.2}
    - 모든 유효한 시간 offset
    - pitch-range scale A={0.85, 1.0, 1.15}
    - pitch shift B={−0.1, 0, 0.1}
    - 이렇게 하면 위상이나 진폭이 다른 vibrato도 같은 token으로 모인다.
  - *Baseline*: autoencoder의 latent를 z-score, UMAP, K-Means로 tokenize한다(Nuttall et al. 방식을 비지도로 변형).
- **데이터셋**
  - 학습: in-house 판소리 녹음 약 280시간. HT-Demucs로 보컬을 분리했고 8:1:1로 나눴다.
  - 시김새 평가: NIA AI-Hub "Korean traditional music score and audio dataset"(No. 71470).
    - 전체 설정: 오디오 34.0시간, segment 42.3k개(9.3시간), 6클래스
    - vocal-only 설정: 오디오 10.0시간, segment 13.5k개(2.4시간), 5클래스
    - Figure 2에 나타나는 클래스명: southern-style descending flick, southern-style vibrato, western-style vibrato, soft vibrato, upward accent, descending slide
  - 모드 분석: 논문 6의 mode-annotated subset(계면조 26.7시간, 우조 8.7시간)을 썼다.
- **주요 결과**
  - Segmentation shift consistency(offset 0–60 / 0–124 frame):

    | Method | KLD↓ | Acc↑ |
    |---|---|---|
    | Autoencoder | 1.747 / 2.085 | 0.100 / 0.115 |
    | VQ-VAE | 0.657 / 0.859 | 0.462 / 0.488 |
    | + temporal align | **0.531 / 0.735** | **0.519 / 0.561** |
    | + all transformations | 0.652 / 0.881 | 0.456 / 0.495 |

  - 시김새 분류(per-token MAP probing, F1 macro All/Vocal; mAP All/Vocal):
    - Autoencoder 0.284/0.324; 0.265/0.290
    - VQ-VAE 0.266/0.319; 0.248/0.302
    - +temporal align 0.285/0.320; 0.272/0.317
    - **+all transformations 0.285/0.331; 0.278/0.324**
    - 지도학습 참고치 ED-TCN 0.463/0.541; 0.579/0.531
    - vocal 설정에서 token 하나가 지도학습 F1의 약 5분의 3을 회복한다고 저자들은 서술한다.
  - 시김새 6클래스가 서로 다른 6개 prototype token에 대응했다. autoencoder는 4개 클래스가 같은 token(196)에 몰렸다.
  - 판소리 모드 분석:
    - 계면조 쪽 대표 token: Token 87은 위로 도는 turn, Token 141은 하행 glide를 담는다.
    - 우조 쪽 대표 token: Token 171은 우조에서 자주 보이는 선율구를 담는다.
    - **Token 54**는 장2도 하행으로 tonic에 해결하는 동작이다. 두 모드가 공유하는 음 움직임이지만, 윗음에 넓은 요성이 걸린 형태라 주로 우조에서 나타난다. 같은 pitch sequence라도 장식으로 모드가 갈린다는 사례이며, note-level 전사로는 버려지는 정보다.
  - (참고: 이 파일의 Section 7 일부는 PDF 변환 과정에서 취소선 서식이 섞여 있으나 내용은 판독 가능하다.)
- **한계**
  - 1D CNN이 연속 contour를 가정하므로 무성 구간을 다루지 못한다. 그래서 곡 전체를 end-to-end로 tokenize할 수 없다.
  - 고정 길이 128 frame 단위라 시김새 길이의 다양성이 제한된다.
  - pitch-domain 변환은 segmentation 일관성을 오히려 떨어뜨리는 trade-off가 있다.
  - 모드 분석은 단일 사례의 정성 분석이다.
  - 생성에 쓰지 않았고, 분석용 token이다.
- **판소리 mode-aware L2M → DiffSinger 관점 시사점**
  - **시김새를 이산 어휘로 만든다**는 점이 L2M 출력 설계의 핵심 후보다. L2M이 note(음고, 길이, 음절)와 함께 note 또는 1.28초 구간별 contour token을 예측하게 하고, VQ-VAE decoder로 median-relative F0 곡선을 복원해 DiffSinger의 F0 입력이나 pitch predictor 조건으로 줄 수 있다.
  - 계면조와 우조의 차이가 token 분포에 나타나므로, mode-conditioned token prior나 mode 평가 지표(생성 F0를 tokenize해 P(mode|token) 분포와 비교)로 쓸 수 있다.
  - 다만 token이 median-normalized라 절대 음고가 없다. note 음고와의 결합 방식(note pitch를 median으로 쓰기 등)과 무성·자음 구간 처리는 우리가 설계해야 할 부분이다.

---

## 발전 흐름 분석

**1) 분석에서 생성으로, 그러나 두 흐름은 아직 합쳐지지 않았다.**
2023년에는 생성(Sinawi)과 분석(Finding Tori)이 거의 동시에 시작됐지만 서로 다른 데이터와 표현을 썼다.
- 생성 쪽: Sinawi(GRU) → Six Dragons(Transformer, MLM, 전문가 평가, 실연)로 이어지며 정교해졌다. 그러나 둘 다 **악보로 기보되는 기악 장르**(시나위 사보, 정간보)를 다뤘고, **가사 조건이 전혀 없다**.
- 분석 쪽: Finding Tori → Pansori LBD → Mode Classification → Pitch Contour Tokenization으로 이어지며 **성악**, 특히 판소리로 수렴했다. 그러나 분류와 해석에 머물러 있다.

결국 "판소리 성악 + 가사 + 생성 + 모드 조건"의 교차점은 비어 있다. 우리 연구가 이 지점을 겨냥한다.

**2) 악보 기반에서 오디오와 F0 기반으로.**
- 초기 생성 연구는 오선보(Sinawi)나 정간보(Six Dragons) 같은 symbolic 데이터를 전제했다. 연속 음고 현상은 데이터 정제 단계에서 지우고(Sinawi는 꾸밈음 제거, 꺾는 음을 본음으로 바꿈) 렌더링 규칙으로 되돌렸다. Six Dragons는 기보된 시김새 기호만 토큰화했다.
- 분석 쪽은 처음부터 F0를 1차 표현으로 삼았다(Finding Tori, CREPE). 판소리로 오면서 F0와 MusicXML 쌍(LBD), 다시 Mel, F0, MIDI, SSL을 병렬 비교하는 단계(Mode Classification)로 넘어갔다.
- Mode Classification은 "MIDI < F0 < Mel"이라는 성능 순서(Work-level 0.626 / 0.683 / 0.785)로 판소리 조에서 note 표현이 정보를 잃는다는 것을 정량으로 보였다.
- 그다음 단계(Pitch Contour Tokenization)는 F0와 note 사이의 **중간 표현**, 즉 학습된 contour 어휘를 만드는 쪽으로 갔다. 흐름은 "악보 → F0 → 학습된 이산 contour 단위"로 요약된다. 이는 Radif가 택한 note + pitch bend(미분음은 담되 장식은 빼는) 방식과 대비되는 한국 쪽의 해법이다.

**3) 선법 개념이 레이블에서 다차원 구성체로.**
- Finding Tori는 토리를 곡 단위 4범주 레이블로 다뤘지만, histogram보다 contour 임베딩이 낫다는 결과로 "음계 이상"임을 보였다.
- Pansori LBD는 조를 histogram 상의 음계 대조(우조와 계면조의 E 음 사용)로 읽었다.
- Mode Classification은 조를 **frame 단위로 변하는** 범주로 바꾸고, 그 정체성을 음계(MIDI), 시김새(F0), 음색(Mel)의 세 축으로 분해했다. 각 축이 단독으로 맞히는 사례와 축들이 충돌하는 사례(Pattern A/B)를 제시했다.
- Pitch Contour Tokenization은 같은 음 움직임이라도 장식(넓은 요성)으로 우조와 계면조가 갈리는 사례(Token 54)를 비지도로 찾아냈다.

정리하면 선법은 "음계 레이블 → 음계와 장식의 결합 → 음계·장식·음색·템포가 상호작용하는 구성체"로 재정의되어 왔다.

**4) 한국 고유의 표현 설계.**
- Six Dragons의 JG-like encoding은 서양 duration 토큰 대신 **정간 내부 위치**로 리듬을 표현해 어휘를 줄이고 구조적 제약을 걸었다. beat counter가 없으면 붕괴한다는 결과는 소량 데이터에서 "전통 기보법의 박 구조를 모델에 그대로 주는 것"이 결정적임을 보인다.
- 시김새를 길이가 있는 것과 없는 것으로 나눈 토큰화도 한국 기보 관습에서 나온 설계다.
- 오디오 쪽에서도 공통 관행이 반복된다. tonic 정규화, F0 confidence 마스킹, 보컬 분리(Demucs)다.
- Finding Tori, Sinawi, Mode Classification의 계면조(육자배기토리) 기술은 "**아래 음(떠는 음) – 중간 음(평음) – 위 음(꺾는 음)**"의 기능 구조로 서로 일관된다. 이 구조는 symbolic 규칙(Sinawi)과 F0 단서(Mode Classification의 PESTO 성공 사례)로 모두 확인된다.

**5) 데이터의 진화.**
데이터 규모와 주석 정밀도는 꾸준히 커졌다.
- 수작업 사보 75악구(Sinawi)
- 수동 레이블 218곡 / 비지도 700시간(Finding Tori)
- OMR로 만든 85곡 정간보(Six Dragons)
- audio–MusicXML 쌍 8대목(LBD)
- frame-level 조 레이블 46시간(Mode Classification)
- 비지도 판소리 280시간과 AI-Hub 시김새 레이블(Pitch Contour)

반면 **가사–음–음고 정렬 데이터**는 어느 논문에도 등장하지 않는다.

---

## 우리 연구에 대한 시사점

### (1) 재사용할 표현
- **Note 수준(L2M 출력)**: MIDI note(음고, 길이)와 음절을 기본으로 하고, 판소리 장단의 박 위치를 Six Dragons식 **beat counter**(장단 주기 index, 박 index, 박 내부 위치)로 embedding한다. 위치 기반 리듬 토큰(JG-like)은 12박 중모리나 12/8 계열 장단에 맞춰 어휘를 줄이는 데 유리하다.
- **Tonic-relative 음고**: Finding Tori와 Mode Classification처럼 tonic(청)을 기준으로 정규화한 상대 음고를 쓴다. 논문마다 음계 표기가 다르다(Pansori LBD는 우조를 D-F-G-A-C로, Mode Classification은 sol-la-do-re-mi로 적는다). 따라서 우리 데이터에서 청을 명시적으로 추정하고 상대 음고 체계로 통일해야 한다.
- **미분음**: 평균율에서 벗어난 음고(Finding Tori의 관찰)는 Radif처럼 note와 cent offset으로 표현하거나 DiffSinger F0 단계로 미룬다.
- **시김새(L2M과 DiffSinger 사이의 인터페이스)**: 세 가지 선택지가 있다.
  - (a) Sinawi식 규칙 기반 렌더링: 계면조에서는 떠는 음에 요성, 꺾는 음에 위에서 내리는 bend를 준다. 가장 단순한 baseline이다.
  - (b) Six Dragons식 시김새 토큰을 note에 부착한다. 길이가 있는 것과 없는 것을 구분한다.
  - (c) Pitch Contour VQ-VAE token을 note나 구간별로 예측하고, decoder로 F0를 복원해 DiffSinger에 준다.

  (c)는 레이블 없이 학습한 어휘를 쓰고, 우조와 계면조 차이가 token에 나타난다는 근거가 있어 가장 유망하다. 다만 절대 음고 결합과 무성 구간 처리를 우리가 풀어야 한다.

### (2) 재사용할 레이블과 데이터
- **Mode Classification 46시간 frame-level 조 레이블**(7범주, GitHub 공개): L2M과 DiffSinger 학습 데이터에 mode condition을 붙이는 1차 자원이다. 같은 논문의 **Demucs → Li et al. SVS용 singing transcription** 파이프라인은 판소리 음원에서 note 데이터를 대량으로 만드는 데 그대로 쓸 수 있다. 다만 전사 오류가 MIDI 분류 성능의 상한을 제한하므로 품질 검증이 필요하다.
- **채수정 적벽가 음원과 박송희 바디 MusicXML 전사**(LBD): 소규모지만 사람이 전사한 note target이다. 자동 전사의 품질 평가나 fine-tuning의 gold set으로 쓸 수 있다. 가사 정렬 여부는 확인이 필요하다.
- **In-house 판소리 약 280시간**(Pitch Contour): 비지도 contour와 F0 사전학습용이다.
- **AI-Hub No. 71470 "Korean traditional music score and audio dataset"**: 시김새 segment 레이블이 있다. 이름상 악보와 음원을 함께 담은 것으로 보이지만, 판소리나 가사 포함 여부는 이 섹션의 논문에 서술되지 않아 직접 확인해야 한다.
- **MBC 『한국민요대전』 약 700시간**(가사 메타데이터 포함)과 **토리 레이블 218곡**: 한국어 가사–선율의 대규모 사전학습이나 토리 조건 사전학습 후보다. 비전문가 무반주 가창이라는 도메인 차이가 있다.
- **Six Dragons 정간보 85곡**(MusicXML 포함): 가사는 없지만 시김새 토큰을 포함한 한국 symbolic 사전학습 데이터다.

### (3) 모드는 실제로 무엇으로 특징지어지는가
- **음계(pitch set)**: MIDI만으로 Work-level masked F1 0.626(계면조 0.785, 우조 0.608)이 나온다. note 출력에도 조 정보가 상당 부분 담긴다. 단서는 우조의 도–레–미 상행과 mi 반복, 계면조의 라–미 완전4도 하행이다. L2M이 직접 책임질 수 있는 축이다.
- **시김새(ornament)**: 계면조 정체성의 핵심이다. 떠는 아래 음, 평음, 꺾는 위 음, 고음 요성, 도–시 반음 꺾임이 해당한다. F0가 MIDI보다 높은 성능(0.683)을 내고 Token 54 사례도 있어서, 같은 note sequence라도 장식으로 모드가 갈린다. **L2M의 MIDI만으로는 계면조를 충분히 표현할 수 없고**, DiffSinger의 pitch 생성 단계에도 mode condition을 넣어야 한다.
- **음색, 발성, dynamics**: Mel이 전 표현 중 최고(0.785)다. Mel만 맞힌 사례는 우조의 열린 발성과 첫 음절 강세, 계면조의 좁힌 목과 하강 에너지였다. 이는 L2M이 아니라 **DiffSinger의 variance와 timbre 축**(energy, breathiness, voicing 등 DiffSinger가 지원하는 variance parameter, 또는 mode embedding)으로 다뤄야 한다.
- **템포, 장단 상호작용**: 빠른 장단에서 계면조의 시김새가 줄어 우조처럼 들리는 현상(Pattern A)이 있다. 따라서 mode condition은 장단 및 템포와 함께 주어야 하고, 평가도 장단별로 해야 한다.
- 우조는 "계면조 표지의 부재"에 가까운 약한 범주라는 해석이 있다. 생성 모델이 우조를 계면조와 구별되게 생성하는지가 특히 어려운 평가 포인트가 될 것이다.

### (4) 평가에 재사용
- Mode Classification의 MIDI 분류기로 L2M 출력 MIDI의 **mode accuracy**를 측정하고, Mel과 F0 분류기로 DiffSinger 합성음의 mode accuracy를 측정하는 계층적 평가를 할 수 있다. 같은 조건 하나가 note 단계와 음성 단계에서 각각 얼마나 유지되는지 분리해 볼 수 있다.
- Pitch Contour token 분포(P(mode|token))와 n-gram 관용구 재현율(LBD)을 장식과 관용구 수준의 보조 지표로 쓸 수 있다.
- Six Dragons처럼 전문가 평가 항목(Scale, Sigimsae, Rhythm 등)을 판소리에 맞게 재정의할 수 있다.

### (5) 남은 공백 (open gaps)
1. **가사 조건 생성의 부재**: 이 섹션의 어떤 논문도 가사(음절)와 note를 함께 모델링하지 않는다. 판소리의 음절–note 정렬과 멜리스마(한 음절에 여러 note나 긴 시김새) 데이터와 표현은 새로 만들어야 한다.
2. **소수 모드 데이터 부족**: 평조 4.7%, 설렁제 0.8%, 경드름 0.2%이고, 분류 연구에서도 우조로 병합했다. 프로젝트가 목표로 하는 경드름과 설렁제의 mode-aware 생성에는 계층적 조건(우조 계열 + 하위 조), 소수 클래스 증강, 규칙이나 사전지식 주입이 필요하다.
3. **아니리와 창조 처리**: 아니리는 말이고, 창조는 북 반주가 정체성이다. SVS 대상 범위를 어디까지로 할지 정해야 한다.
4. **연속 contour와 note의 결합**: VQ-VAE token은 무성 구간을 다루지 못하고 절대 음고가 없다. Radif와 Sinawi는 장식을 아예 뺐다. note, 시김새, F0를 일관되게 잇는 표현은 아직 없다.
5. **자동 전사의 신뢰도**: 판소리에서 SVS용 singing transcription이 얼마나 정확한지는 정량 보고가 없다. MIDI 분류 성능이 상대적으로 낮다는 것만 간접 증거로 남아 있다.
6. **바디, 유파, 가창자 변이**: 데이터셋 대부분이 바탕과 가창자 정보만 담고 있다. 같은 대목의 유파별 변이를 조건으로 다루는 연구는 없다(LBD와 Pitch Contour가 향후 과제로만 언급).
7. **생성 결과의 mode 평가 체계 부재**: 분류기는 있지만 생성 평가에 쓴 사례는 없다. 이 섹션의 분류기와 tokenizer를 평가 도구로 전환하는 것 자체가 기여가 될 수 있다.
