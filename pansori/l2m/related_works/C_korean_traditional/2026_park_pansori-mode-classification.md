---
title: "Frame-Level Pansori Mode Classification with Complementary Audio Representations"
authors: "Sangheon Park, Seonguk Ju, Suin Chung, Danbinaerin Han, Dasaem Jeong"
year: 2026
venue: "ISMIR 2026"
source_url: "https://arxiv.org/abs/2608.06633"
pdf_url: "https://arxiv.org/pdf/2608.06633.pdf"
code_url: null
relevance_note: >
  This study classifies Pansori modes at frame level across five canonical batang and compares audio, F0, MIDI piano-roll, and self-supervised representations. It demonstrates that Ujo and Gyemyeonjo depend on timbre and sigimsae as well as pitch structure. Those labels and representations are immediate conditioning targets for lyrics-to-MIDI generation.
---

# **FRAME-LEVEL PANSORI MODE CLASSIFICATION WITH COMPLEMENTARY AUDIO REPRESENTATIONS** 

**Sangheon Park**<sup>1</sup> **Seonguk Ju**<sup>2</sup> **Suin Chung**<sup>2</sup> **Danbinaerin Han**<sup>3</sup> **Dasaem Jeong**<sup>2</sup> 

1 School of Music, Georgia Institute of Technology, USA 

2 Music & Arts Learning (MALer) Lab, Sogang University, South Korea 

3 Department of Culture Technology, KAIST, South Korea 

sangheon@gatech.edu, {jinin5113, sorisori98, dasaemj}@sogang.ac.kr, naerin71@kaist.ac.kr 

## **ABSTRACT** 

Pansori is a traditional Korean vocal genre whose mode system ( _jo_ ) is defined not by scale alone but by the entanglement of pitch collection, microtonal ornament ( _sigimsae_ ), and vocal timbre. In this study, we introduce a 46-hour frame-level pansori mode annotation, expert-labeled across all five canonical _batang_ , and evaluate four complementary input representations (mel spectrogram, F0 contour, MIDI piano roll, and a multi-cultural SSL encoder) under two split strategies designed to detect shortcut learning. Across the three well-represented modes, performance degrades by only 2 _._ 1–3 _._ 6 points of F1 when entire works are held out, indicating that the models learn mode-relevant features rather than memorizing repertoire. Per-class results further show that source separation removes the percussion cue on which _changjo_ depends, and that generic multi-cultural pretraining fails specifically on the Ujo–Gyemyeonjo distinction. Qualitative analysis of cross-modal disagreement recovers musicologically documented phenomena and agrees with published score-based analyses of modern _changjak_ pansori. 

## **1. INTRODUCTION** 

The computational analysis of non-Western music traditions has become an increasingly active area within music information retrieval (MIR), with substantial progress on traditions such as Turkish, Hindustani, and Arabic art music, particularly in the study of their respective mode systems ( _makam_ , _raga_ , and _maqam_ ) [1–3]. In each of these cases, computational approaches have helped formalize and probe musicological categories of traditional music. Yet _pansori_ , Korean traditional monologue storytelling, has been overlooked. 

A _pansori_ mode( _jo_ , `조` ) is not adequately defined by a fixed scale or set of intervals [4]. It is a _multidimensional_ 

_construct_ encompassing pitch collections, microtonal ornaments ( _sigimsae_ ), idiomatic melodic patterns, vocal timbre, and an associated dramatic affect. 

Even within a single _daemok_ (narrative passage), the mode can shift several times in rapid succession. _Ujo_ , for example, is described as having a wide vocal range and a varied set of constituent pitches arranged in stable major-second intervals. Yet pansori mode is ultimately determined not by a do-re-mi-style scale but by the placement of _yoseong_ (vibrato) and _kkeokneun-eum_ (the bent note) [5]. Western staff notation, with its emphasis on discrete pitches and fixed intervals, cannot capture this entanglement of scale, ornamentation, and texture. 

In this work, we approach pansori mode classification as a task that connects music information retrieval and ethnomusicology through a multi-representation framework. Our contributions are fourfold: (i) a 46-hour annotated corpus of pansori recordings with frame-level mode labels across all five canonical _batang_ , annotated by a professional pansori singer; (ii) a multi-representation classification framework that operationalizes the theoretical dual definition of pansori mode—scale structure and performance style—through complementary input representations including MIDI piano roll, F0 contour, mel spectrogram, and pretrained music embeddings; (iii) a diagnostic evaluation protocol using Daemok-Shared Split and Work-level Split on a shared test set, demonstrating that our models learn mode features that generalize across singers and repertoire rather than memorizing song-specific content; and (iv) qualitative evidence that modality disagreement patterns recover the distinction between stylistic and scale-theoretic axes of mode, validated by expert listening and by agreement with published analyses of modern _changjak_ pansori. 

## **2. BACKGROUND ON PANSORI SINGING** 

## **2.1 Performance Tradition and Vocal Characteristics** 

> © S. Park, S. Ju, S. Chung, D. Han, and D. Jeong. Licensed under a Creative Commons Attribution 4.0 International License (CC BY 4.0). **Attribution:** S. Park, S. Ju, S. Chung, D. Han, and D. Jeong, “Frame-Level Pansori Mode Classification with Complementary Audio Representations”, in _Proc. of the 27th Int. Society for Music Information Retrieval Conf.,_ Abu Dhabi, UAE, 2026. 

Pansori is a traditional Korean epic storytelling art, recognized in 2003 as a UNESCO Intangible Cultural Heritage of Humanity. A performance features a single vocalist ( _sorikkun_ ) who delivers a long-form narrative through a combination of singing ( _sori_ ), stylized speech ( _aniri_ ), and dramatic gesture ( _ballim_ ), accompanied only by a single 

barrel drum ( _buk_ ) played by a percussionist ( _gosu_ ). The pansori repertoire originally consisted of twelve epic narratives, of which only five _batang_ survive in performance today: _Chunhyangga_ , _Simcheongga_ , _Heungboga_ , _Sugungga_ , and _Jeokbyeokga_ . 

A defining feature of pansori is its distinctive vocal production. Rather than the tonal purity prized in Western classical singing, pansori vocalists cultivate a raw, powerful acoustic texture—a forceful, unadulterated chest voice with a characteristically gravelly, husky timbre—through years of demanding physical training [6]. This vocal texture is not a stylistic flourish but a load-bearing element of musical meaning: pansori modes are defined as much by their distinct vocal timbres as by their pitch material. The commanding _Ujo_ calls for an open, sonorous delivery, while the lamenting _Gyemyeonjo_ is realized through a constrained, narrowed vocal production. Acoustic texture is therefore indispensable for both human perception and computational analysis of pansori mode. 

## **2.2 Pansori Modes (** **_Jo_ ) and Microtonality** 

The musical architecture of pansori is governed by its mode system, _jo_ ( `조` ) [7]. Two performances may share the same pitch set yet be classified as different modes on the basis of their ornamental and timbral characteristics alone. The repertoire is anchored by two primary modes— _Gyemyeonjo_ and _Ujo_ —with several minority modes that share characteristics with one or the other. 

- **_Gyemyeonjo_ (** `계면조` **).** Rooted in the folk and shamanic ritual music of the southwestern Jeolla region, _Gyemyeonjo_ is the most prevalent mode in pansori and is used to express sorrow, lamentation, and pathos [8]. While structurally based on a pentatonic collection (typically _mila-do-re-mi_ ), its identity rests far more on _sigimsae_ (microtonal ornaments) than on scale alone: a wide, intensely vibrating lowest note ( _tteoneun-eum_ ), a stable middle note ( _pyeong-eum_ ), and an upper note that is sharply bent or smoothly glided downward ( _kkeokneun-eum_ ). Because its essence lies in continuous pitch trajectories rather than discrete notes, Gyemyeonjo is particularly difficult to represent symbolically (e.g., in MIDI) without losing what makes it distinctive. 

- **_Ujo_ (** `우조` **).** Originating from aristocratic vocal genres such as _gagok_ and _sijo_ , _Ujo_ is associated with grandeur, heroism, and masculine majesty, and typically accompanies depictions of noble characters or sweeping scenery [8]. It uses a _sol-la-do-re-mi_ pentatonic scale and calls for a vigorous, commanding vocal production originating from deep in the lower abdomen. In contrast to Gyemyeonjo, pitches in Ujo are relatively stable with broader and slower vibrato, melodic intervals are wider, and the robust acoustic texture of the voice is itself a defining hallmark of the mode. 

In addition to these two sung modes, our annotation framework includes two non-modal categories that appear regularly in pansori performance: _aniri_ , the stylized speechnarration used to introduce dramatic context, deliver dialogue, and provide emotional relaxation between high- 

tension sung sections [8], and _changjo_ , an intermediate form between sung passages and _aniri_ that renders text in a free, improvisatory recitative-like melody at moments of heightened dramatic tension [9]. Although neither follows the canonical mode patterns of _Gyemyeonjo_ or _Ujo_ , both are integral to the musical fabric of a pansori performance and are annotated alongside the sung modes in our classification framework. 

The remaining sub-modes— _Pyeongjo_ , _Seollongje_ , and _Gyeongdeureum_ —share _Ujo_ ’s pentatonic scale structure and are conventionally grouped under the broader umbrella of _Ujo_ -adjacent singing in traditional pansori musicology [8]. 

A direct consequence of this multidimensional definition is that no single representation can therefore characterize pansori mode: symbolic transcription captures the scalar foundation of _Ujo_ but discards the microtonality defining _Gyemyeonjo_ , while a spectrogram preserves timbre and continuous contour but blurs scale-theoretic structure. This motivates the multi-representation approach developed below. 

## **3. DATASET** 

## **3.1 Data Collection and Annotation** 

The corpus comprises 396 tracks (46 h 02 m) spanning all five canonical batang together with danga and miscellaneous pieces, annotated at the frame level by a co-author holding a Ph.D. in Pansori Performance and Theory. Each piece was segmented by mode transitions into seven standard pansori categories: _Gyemyeonjo_ , _Ujo_ , _Pyeongjo_ , _Aniri_ , _Changjo_ , _Seollongje_ , _Gyeongdeureum_ .<sup>1</sup> 

For classification, we collapse the seven categories into four classes based on their musical and statistical properties: (i) _Gyemyeonjo_ , (ii) _Ujo_ (merging the minority modes _Pyeongjo_ , _Seollongje_ , and _Gyeongdeureum_ , each of which constitutes less than 5% of the data), (iii) _Aniri_ , and (iv) _Changjo_ . The merger reflects established musicological convention: _Pyeongjo_ and _Seollongje_ share _Ujo_ ’s _sol-lado-re-mi_ pentatonic scale, differing primarily in register, mood, and dramatic function rather than in scalar identity, while _Gyeongdeureum_ , though derived from SeoulGyeonggi folk melodies, is conventionally grouped with _Ujo_ -adjacent singing for its bright, scale-based delivery that contrasts with the microtonal sadness of _Gyemyeonjo_ [8]. This grouping thus preserves the principal scale-theoretic distinction in pansori—between _Gyemyeonjo_ and the _Ujo_ - family modes—while addressing the severe class imbalance that would otherwise preclude reliable evaluation of the minority modes. 

## **3.2 Dataset Statistics** 

The dataset is substantially imbalanced across both distributions (Table 1), reflecting the natural prevalence of modes in the pansori repertoire. 

> 1 Frame-level annotations, album metadata, and code are available at https://github.com/michspark/ Pansori-Mode-Classification. 

|**Label**|**Duration**|**%**|
|---|---|---|
|Gyemyeonjo (`계면조`)|26h 45m|58.2|
|Ujo (`우조`)|8h 44m|19.0|
|Aniri (`아니리`)|6h 59m|15.2|
|Pyeongjo (`평조`)|2h 10m|4.7|
|<br>Changjo (`창조`)|50m|1.8|
|<br>Seollongje (`설렁제`)|20m|0.8|
|<br>Gyeongdeureum (`경드름`)|6m|0.2|
|**Total**|**46h 02m**|**100.0**|



|**Category**|**Files**|**Duration**|**%**|
|---|---|---|---|
|Simcheongga (`심청가`)|154|15h 36m|33.9|
|Chunhyangga (`춘향가`)|74|11h 26m|24.9|
|Jeokbyeokga (`적벽가`)|67|7h 53m|17.1|
|Heungboga (`흥보가`)|40|4h 41m|10.2|
|<br>Sugungga (`수궁가`)|27|3h 34m|7.8|
|<br>Danga/Other (`단가`/`기타`)|34|2h 51m|6.2|
|**Total**|**396**|**46h 02m**|**100.0**|



**Table 1** . Dataset composition: mode label distribution (left) and song category ( _batang_ ) distribution (right). 

## **3.3 Splits** 

Because of the limited number of _daemok_ in pansori, models risk learning passage-specific patterns rather than generalizing to unseen repertoire. To probe this risk, inspired by previous work on leitmotif detection, we construct two complementary split strategies [10,11]. 

**Daemok-Shared Split.** This configuration evaluates the model’s ability to generalize across singer-level variations while remaining within a known musical context. We deliberately selected 18 specific _daemok_ that have multiple recorded performances sung by different vocalists. For each _daemok_ , the performances were distributed across the training and test sets, ensuring the model is evaluated on the exact same passage but by an unseen singer. The remaining dataset, including the training portions of these 18 _daemok_ , was divided into training and validation sets at a 9:1 ratio. This split essentially asks: _What is the performance upper bound when the model is already familiar with the underlying composition?_ 

**Work-level Split.** To evaluate true generalization to entirely unseen repertoire, entire _daemok_ are strictly partitioned so that no musical passage appears in both the training and test sets. Given the limited corpus of pansori— comprising only five canonical _batang_ —this is a particularly stringent test, ensuring models cannot rely on memorizing specific melodic contours or lyrics. We adopted a 10fold cross-validation scheme to maximize evaluation robustness. Specifically, _danga_ (short introductory songs) were exclusively assigned to the training set. The five _batang_ were each divided into two segments, creating 10 distinct folds. In each iteration, 8 folds (covering 4 _batang_ ) were used for training, while the remaining 2 folds (from the single held-out _batang_ ) were split into validation and test sets. The performance gap between the two splits indicates whether models rely on passage-specific shortcuts versus learning intrinsic mode features. 

design has been successfully applied to comparable mode classification problems in non-Western traditions, including Hindustani raga identification [14,15]. 

## **4.1 Mel Spectrogram (Conv2DGRU)** 

The mel spectrogram captures the overall spectral envelope, vocal timbre, and articulation, and has been the most widely adopted input representation for music classification tasks [12,16]. We compute 128-band mel spectrograms at 16 kHz (n_fft = 2048, hop = 512) with log-amplitude normalization. To examine the effect of non-vocal components (drum, silence, ambient noise) on mode perception, we train models on both the original audio and source-separated vocals using Demucs [17]. The mel input is processed by a stack of three 2D convolutional blocks followed by a single-layer bidirectional GRU and a linear head producing per-frame logits. We apply audio-level perturbations (pitch shifting, Gaussian noise, gain scaling), time stretching applied jointly to features and labels, and SpecAugment-style spectral masking [18]. 

## **4.2 MIDI Piano Roll (Conv2DMIDI)** 

The MIDI piano roll encodes music as a binary pitchactivation matrix over time and has been used effectively for symbolic music classification, including composer and style identification [19, 20]. After source separation with Demucs [17], singing voice transcription is performed using the model of Li et al. [21], and the resulting note events are quantized into a piano roll at 10 fps over a 128-pitch-bin grid. To accommodate the wide pitch range and sparse, binary nature of this input, we deepen the convolutional stack relative to the mel-based model [19,20], followed by a 2- layer Bi-GRU. Training augmentation includes pitch shift and random time masking for robustness to transcription errors and performance variability. 

## **4.3 F0 Contour (Conv1DGRU)** 

## **4. PANSORI MODE CLASSIFICATION** 

We formulate pansori mode classification as a frame-level sequence labeling task: given an audio recording, the model outputs a mode label for each frame. This formulation reflects the musicological reality that mode can shift within a single _daemok_ . At training and inference time, recordings are processed in fixed 30-second segments. All modalities follow a common CRNN-style design, which has been widely used for music classification tasks [12, 13]. This 

The F0 contour captures micro-pitch phenomena central to pansori performance practice—vibrato, bent notes, and gliding tones—and has been widely utilized in prior computational analyses of non-Western music [22, 23]. We extract continuous fundamental frequency estimates with PESTO [24], filter out low-confidence frames, and smooth the trajectory with a 5-frame rolling median. The resulting signal is encoded as a 2-channel input comprising relative pitch and raw confidence, with the pitch channel tonic 



<!-- Start of picture text -->
Source Separation<br>Pansori Audio              Source Separated Vocal<br>CultureMERT<br>Pretrained encoder Mel-Spectrogram MIDI Piano Roll F0 Contour<br>Frozen Encoder Conv2D × 3 Conv2D × 4 Conv1D × 3<br>+ MLP Head + BiGRU × 1 + BiGRU × 2 + BiGRU × 3<br>(768 → 512 → 4) (hidden=64) (hidden=256) (hidden=128)<br>Frame logits  (T, 4) Frame logits  (T, 4) Frame logits  (T, 4) Frame logits  (T, 4)<br>CultureMERT Predictions Mel Predictions MIDI Predictions Pesto Predictions<br>Ensemble Fusion<br>Theory-Grounded Ensemble  (Mel + MIDI + PESTO, uniform average)<br>Gyemyeonjo Ujo Aniri Changjo<br>Frame-level 4-class predictions<br><!-- End of picture text -->

**Figure 1** . Multi-representation pansori mode classification framework. 

normalized and scaled into octaves to emphasize relative melodic patterns over absolute pitch; uniform pitch-shift augmentation is applied during training. The Conv1DGRU model processes this 1-D input with three Conv1D blocks followed by a deeper three-layer Bi-GRU, since pitch contours carry far less local information than spectrogram inputs and benefit from longer-range temporal modeling [25]. 

probabilities from individual models are averaged frame-byframe, and the argmax yields the final prediction. The ensemble combines modalities corresponding to distinct theoretical axes of mode: Mel-Sep (holistic/performative), MIDI (scale-theoretic), and PESTO (micro-pitch/performative). This theory-grounded composition allows disagreement patterns across components to admit direct musicological interpretation, which we exploit in our qualitative analysis. 

## **4.4 CultureMERT (CMERTClassifier)** 

Universal music representations from self-supervised models such as MERT [26] have been widely adopted for downstream music classification [27]. To leverage such representations for culturally specific repertoire, we employ CultureMERT [28], a 95M-parameter model continually pre-trained on multi-cultural music corpora. Raw mono waveforms resampled to 24 kHz are passed through CultureMERT’s convolutional front-end, producing 768dimensional frame embeddings at 75 fps. We freeze the convolutional feature extractor and all Transformer encoder layers except the one used for adaptation, fine-tuning only the final encoder layer together with a two-layer MLP head. We selected the adaptation point empirically: in a probing experiment we evaluated the output of every Transformer encoder layer independently, and layer 8 achieved the best validation macro-F1. This partial unfreezing strategy preserves the general acoustic priors acquired during largescale SSL pretraining while allowing the final layer to be re-purposed from its original masked-prediction objective into a task-specific adapter for mode classification [26,29]. 

## **4.5 Ensemble** 

Frame-level outputs from each modality are produced at native rates and temporally aligned to a common grid. We combine modality-specific predictions via late fusion: softmax 

## **5. EXPERIMENTS** 

## **5.1 Experimental Setup** 

**Training.** All models are trained for 10,000 iterations with the Adam optimizer, using a ReduceLROnPlateau scheduler (factor = 0.5, lrmin = 1E-6) driven by validation macro-F1. We evaluate on the validation set every 200 iterations and retain the checkpoint with the highest validation macro-F1 for test evaluation. All models share a base learning rate of 5 _×_ 10<sup>_−_4</sup> except CMERTClassifier, which uses 3 _×_ 10<sup>_−_4</sup> to accommodate its pretrained backbone. Permodality batch sizes and scheduler patience values were selected via validation performance. All experiments were conducted on a single NVIDIA GeForce RTX 4090. 

**Loss Function.** We train all modalities with Focal Loss [30] (focusing parameter _γ_ = 2), with class weights _wc_ inversely proportional to class frequency to address mode imbalance. Frames labeled _Unknown_ are excluded from both training and evaluation. 

**Evaluation.** We evaluate on a shared test set of 18 pieces under both the Daemok-Shared and Work-level splits. Our primary metric is masked macro-F1, which is computed only over frames with a defined mode label (excluding the _Unknown_ class), and we additionally report per-class frame-wise F1. 

|||**Daemok**|**-Share**|**d Split**|||**Work**|**-level S**|**plit**||
|---|---|---|---|---|---|---|---|---|---|---|
|Modality|Masked|Ujo|Gmj|Anr|Cj|Masked|Ujo|Gmj|Anr|Cj|
|Mel-Original|**0.871**|0.777|**0.901**|**0.975**|**0.831**|**0.785**|**0.734**|0.872|0.962|**0.571**|
|Mel-Sep|0.821|**0.783**|0.899|0.972|0.632|0.762|0.714|0.864|**0.968**|0.504|
|F0|0.743|0.667|0.838|0.960|0.508|0.683|0.615|0.826|0.947|0.343|
|MIDI|0.689|0.664|0.774|0.898|0.419|0.626|0.608|0.785|0.880|0.233|
|CultureMERT|0.696|0.538|0.829|0.864|0.551|0.539|0.424|0.745|0.805|0.175|
|Ensemble|0.862|0.777|0.896|**0.975**|0.801|0.748|0.730|**0.873**|0.965|0.428|



**Table 2** . Per-representation and ensemble results under two split strategies. 

## **5.2 Results** 

Table 2 reports masked macro-F1 (the unweighted mean over the four modes) and per-class frame-wise F1 under the two split strategies. 

Across the three well-represented modes (Ujo, Gyemyeonjo, Aniri), the split gap averages only 2 _._ 1–3 _._ 6 points of F1 for all four signal-derived representations, indicating that our models learn mode-relevant musical features rather than memorizing performer- or recording-specific artifacts, with MIDI and PESTO degrading slightly less than the spectral representations. The larger gap in overall masked macro-F1 (5 _._ 9–8 _._ 6 points) is driven almost entirely by Changjo, which macro-F1 weights equally despite its 1 _._ 8% share of labeled frames. 

The class-wise pattern is consistent across representations rather than asymmetric: every representation, on both splits, scores higher on Gyemyeonjo than on Ujo, and Aniri is the easiest mode throughout (0 _._ 805–0 _._ 975). Gyemyeonjo and Aniri are also the low-variance classes (ranges of 0 _._ 127 and 0 _._ 111 across representations on the Daemok-Shared split), whereas Ujo and Changjo vary by 0 _._ 245 and 0 _._ 412 — the choice of representation matters far less for the easy modes than for the hard ones. We read the uniform Ujo deficit as evidence that Ujo is the less strongly marked category, defined largely by the _absence_ of the ornamental and micro-pitch cues ( _sigimsae_ ) that positively identify Gyemyeonjo — which aligns with practitioners’ own account of this distinction as subtle and difficult. 

CultureMERT differs from the signal-derived representations in generalization rather than raw accuracy. It has the largest split gap in every column (11 _._ 4/8 _._ 4/5 _._ 9/37 _._ 6 points on Ujo/Gyemyeonjo/Aniri/Changjo, against maxima of 6 _._ 9/3 _._ 5/1 _._ 8/26 _._ 0 elsewhere), and the ranking reverses across splits: it edges MIDI on Daemok-Shared (0 _._ 696 vs. 0 _._ 689) but falls 8 _._ 7 points behind it on Work-level, where it is the weakest representation overall. The class-wise skew points the same way: relative to Mel-Original it loses 31% on Ujo and 34% on Changjo but only 8% and 11% on Gyemyeonjo and Aniri, and Gyemyeonjo F1 (0 _._ 829) still trails Mel-Original’s (0 _._ 901) despite the model defaulting toward that class, since false positives absorbed from Ujo and Changjo depress its precision. 

Source separation degrades performance overall (0 _._ 821 vs. 0 _._ 871 on Daemok-Shared; 0 _._ 762 vs. 0 _._ 785 on Worklevel), and the loss is entirely localized: Mel-Sep stays within _±_ 0 _._ 006 of Mel-Original on Ujo, Gyemyeonjo, and 



**Figure 2** . Frame-level F0 contour colored by ensemble prediction, ground-truth labels, and ensemble predictions for a 30-second passage from Lee Il-ju’s _Simcheongga_ (“Death of Lady Gwak”). The ensemble correctly localizes both mode transitions (Aniri _→_ Changjo _→_ Gyemyeonjo). 

Aniri but drops 19 _._ 9 points on Changjo, which at the macro average’s 1 _/_ 4 weight accounts for the entire 0 _._ 050 overall gap; the Work-level split shows the same signature, with Changjo falling 6 _._ 7 points against at most 2 _._ 0 for any other mode. Changjo’s melodic content shares characteristics with both Ujo and Gyemyeonjo, and its identity as a distinct mode is determined primarily by the presence of drum accompaniment [31]. Removing the percussion strips the very cue that distinguishes Changjo, leaving only the melodic information the three modes share. 

The ensemble should be read against its own components. On Daemok-Shared late fusion yields a real gain — 0 _._ 862 against 0 _._ 821 for the best component — driven by Changjo, where it reaches 0 _._ 801 against a best component of 0 _._ 632 while matching its components to within 0 _._ 006 on the other three modes. This complementarity does not survive the work-level split, where the ensemble falls to 0 _._ 748 against Mel-Sep’s 0 _._ 762 and loses 7 _._ 6 points on Changjo. Neither configuration surpasses Mel-Original overall (0 _._ 862 vs. 0 _._ 871; 0 _._ 748 vs. 0 _._ 785). We therefore present the ensemble not as a higher-accuracy system but as an analytical instrument: its components are motivated _a priori_ by pansori mode theory, and their disagreement patterns admit musicological interpretation, which we examine in Section 6. 

## **6. ANALYSIS AND DISCUSSION** 

To examine in concrete musical terms what each modality has learned, a co-author with formal pansori training qualitatively reviewed the held-out test passages, identifying cases where specific modalities succeeded while others 

failed, as well as cases where all models converged on a label that contradicts the ground truth. Together these cases reveal that the multi-modal framework operationalizes the multidimensional definition of pansori mode developed in Section 2: each modality privileges a different musical dimension, and their agreement and disagreement together expose the structure of modal identity. 

## **6.1 Modality-Specific Musical Lenses** 

When examining cases where only a single modality predicted the ground truth correctly, we observe that each input representation captures a distinct dimension of pansori mode. 

**MIDI:** Passages where only the MIDI input representation model succeeds are characterized by clear interval relationships. Even in fast _jajinmori_ passages crowded with vocal noise, MIDI identifies Ujo by anchoring on stable repetitions of _mi_ and the ascending _do–re–mi_ motif, and identifies Gyemyeonjo from the descending perfect fourth _la–mi_ . The transcription step strips away performative texture and exposes the underlying scale-theoretic skeleton. 

**F0:** The Conv1DGRU model succeeds uniquely in passages where mode identity hinges on _sigimsae_ . PESTO classifies Gyemyeonjo from the intense _yoseong_ (vibrato) on high pitches and the precise semitone bending (do–si), and identifies Ujo from its slow, upward-pushing pitch trajectories. 

**Mel:** A substantial set of passages is correctly classified only by Mel. Expert review identified that mode identity in these cases rests on vocal timbre and dynamic energy. Mel correctly identifies Ujo from the singer’s open vocal production and thick, robust voice coupled with strong accents on opening syllables, and identifies Gyemyeonjo from a narrowed throat and a weaker, descending dynamic envelope. This explains Mel’s leading per-class F1 in Table 2 and clarifies its role in the ensemble: in pansori, articulatory texture is itself a defining parameter of mode, and Mel is the only modality that preserves it. 

## **6.2 Cross-Modal Disagreement and Modal Ambiguity** 

The most diagnostic cases are those in which Mel, PESTO, MIDI, and CultureMERT all converge on a prediction that contradicts the annotation. These cases reveal moments where different dimensions of the multidimensional definition pull in opposite directions. 

_Pattern A: scale and tempo overriding sigimsae._ Frames annotated _Gyemyeonjo_ are systematically misclassified as Ujo when sung in a fast rhythmic pattern over a _do–re–mi_ central melody with sustained high pitches. In fast tempos, vocalists naturally reduce heavy sigimsae, leaving only the pitch skeleton; stripped of Gyemyeonjo’s ornamental signature, the models read the stable, high-energy pitches as Ujo. 

_Pattern B: contour overriding scale._ The reverse error appears when annotated Ujo passages contain slow, descending melodic motion through the lower _mi–sol–la_ region. Although the underlying scale belongs to Ujo, the descend- 

ing contour and low-energy delivery activate features the models have learned as Gyemyeonjo markers. 

The bidirectionality of these errors illustrates the multidimensional definition. The Ujo–Gyemyeonjo distinction does not rest on any single surface feature; when scale, tempo, ornamentation, and articulation contradict one another—a common occurrence in fluid pansori performance—the modalities, each privileging a different dimension, converge on the dimension most strongly activated. 

## **6.3 Application to Modern Pansori** 

A central question for any computational analysis of a living oral tradition is whether models trained on canonical repertoire generalize to contemporary creative practice. We address this by applying our ensemble to three modern ( _changjak_ ) pansori works that do not appear in training: _Keunbyeoreun Badae Tteoreojigo_ (composer Ahn Hyang-ryeon), _Yi Sun-sin Yeolsa-ga_ (composer Jeong Cheolho, performed by Cho Sang-hyeon), and _Yi Jun Yeolsa-ga_ (composer Jeong Cheol-ho, performed by Sung Changsun). Two of these works have been independently analyzed in published musicological studies based on manual score transcription [32, 33], allowing us to compare the ensemble’s frame-level predictions against established score-based mode classification. 

For the two Jeong Cheol-ho works, every mode transition identified in the published analyses is recovered by the ensemble at the corresponding lyric. The agreement extends beyond the boundaries themselves to the underlying musical mechanisms: transitions attributed in the published analyses to characteristic Ujo cues (do–re–mi anchoring, perfect-fourth ascending motion) and Gyemyeonjo cues ( _yoseong_ , _kkeokneun-eum_ ) drive the ensemble’s predictions in the same direction. For the third work, which has no comparable published analysis, a co-author with formal pansori training confirmed that the ensemble’s predicted mode boundaries are consistent with her independent musicological judgment. 

Taken together, these results indicate that frame-level computational mode classification, when grounded in theoretically motivated multi-modal representations, agrees with both established musicological theory and expert manual analysis on modern pansori. 

## **7. CONCLUSION** 

We presented a frame-level pansori mode classification framework on a 46-hour expert-annotated corpus, using complementary representations each tied to a different dimension of pansori mode. Performance is stable under a strict work-level split for the well-represented modes, and the disagreements among representations align with expert musicological analysis, positioning multi-representation modeling as both a practical annotation tool and an empirical lens onto the multidimensional structure of pansori mode. 

## **8. ACKNOWLEDGMENTS** 

This work was supported by the National Research Foundation of Korea (NRF) grant funded by the Korea government (MSIT) (RS-2025-00560548). 

## **9. REFERENCES** 

- [1] A. Börekci and O. Sevli, “A classification study for turkish folk music makam recognition using machine learning with data augmentation techniques,” _Neural Computing and Applications_ , vol. 36, no. 4, pp. 1621– 1639, 2024. 

- [2] M. Clayton, P. Rao, N. N. Shikarpur, S. Roychowdhury, and J. Li, “Raga classification from vocal performances using multimodal analysis.” in _ISMIR_ , 2022, pp. 283– 290. 

- [3] M. A. A. Alaydrus and A. Zahra, “Analysis of variation of feature extraction methods in the classification of al-qur’an maqam using machine learning,” _Journal of Theoretical and Applied Information Technology_ , vol. 101, no. 21, pp. 7085–7093, 2023. 

- [4] E. J. Shin, “Two theories of Ujo and Pyeongjo in Pansori: Comparison of theories of musical mode in Pansori between Baek Daewoong and Lee Bohyeong,” _Studies in Korean Music_ , vol. 63, pp. 233–268, 2018. 

- [5] H.-j. Kim, “Musical modes and their functions in "Simcheong-ga" (『 `심청가` 』 `의 악조와 그 기능` ),” _Studies in Pansori (_ _`판소리연구` )_ , vol. 4, pp. 181–209, 12 1993. 

- [6] K.-h. Lee, “A study on vocal education of pansori singers ( `판소리 창자의 발성 교육에 대하여` ),” _Studies in Pansori (_ _`판소리연구` )_ , vol. 9, pp. 77–94, 11 1998. 

- [7] B. Lee, “Musical characteristics of mode( `선법` ) and tori( `토리` ) ( `조` ( `調` ) `가 지시하는 선법과 토리의 개념` ),” _Studies in Korean Music_ , pp. 245–271, 2012. 

- [8] National Center for Korean Traditional Performing Arts, _Korean Musicology Series 2: Pansori_ . Seoul, Korea: National Center for Korean Traditional Performing Arts, 2008. 

- [9] J.-t. Kim, “Study on a few basic terms for building a ‘pansori-science’: Focusing on a comparative study of similar terms (『 `판소리학` 』 `정립을위한 몇 가지 기본 용어고찰` : `유사용어의 비교연구를 중심으로` ),” _Studies in Pansori (_ _`판소리연구` )_ , vol. 25, pp. 177–206, 4 2008. 

- [10] M. Krause, M. Müller, and C. Weiß, “Towards leitmotif activity detection in opera recordings,” _Transactions of the International Society for Music Information Retrieval_ , Nov 2021. 

- [11] H. Schreiber, C. Weiß, and M. Müller, “Local key estimation in classical music recordings: A cross-version study on schubert’s winterreise,” in _ICASSP 2020 - 2020_ 

_IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)_ , 2020, pp. 501–505. 

- [12] K. Choi, G. Fazekas, M. Sandler, and K. Cho, “Convolutional recurrent neural networks for music classification,” in _2017 IEEE International conference on acoustics, speech and signal processing (ICASSP)_ . IEEE, 2017, pp. 2392–2396. 

- [13] Z. Nasrullah and Y. Zhao, “Music artist classification with convolutional recurrent neural networks,” in _2019 International Joint Conference on Neural Networks (IJCNN)_ . IEEE, 2019, pp. 1–8. 

- [14] P. Singh and V. Arora, “Explainable deep learning analysis for raga identification in indian art music,” _IEEE Transactions on Audio, Speech and Language Processing_ , vol. 33, pp. 2302–2311, 2025. 

- [15] S. T. Madhusudhan and G. Chowdhary, “Deepsrgmsequence classification and ranking in indian classical music with deep learning,” in _20th International Society for Music Information Retrieval Conference, ISMIR 2019_ . International Society for Music Information Retrieval, 2019, pp. 533–540. 

- [16] D. Shah, N. Jagtap, P. Talekar, and K. Gawande, _Raga Recognition in Indian Classical Music Using Deep Learning_ , 04 2021, pp. 248–263. 

- [17] S. Rouard, F. Massa, and A. Défossez, “Hybrid transformers for music source separation,” in _ICASSP 20232023 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)_ . IEEE, 2023, pp. 1–5. 

- [18] D. S. Park, W. Chan, Y. Zhang, C.-C. Chiu, B. Zoph, E. D. Cubuk, and Q. V. Le, “Specaugment: A simple data augmentation method for automatic speech recognition,” _Interspeech 2019_ , p. 2613, 2019. 

- [19] Q. Kong, K. Choi, and Y. Wang, “Large-scale midi-based composer classification,” 2020. [Online]. Available: https://arxiv.org/abs/2010.14805 

- [20] D. Yang and T. Tsai, “Composer classification with cross-modal transfer learning and musically-informed augmentation.” in _Proceedings of the 22rd International Society for Music Information Retrieval Conference (ISMIR)_ , 2021, pp. 802–809. 

- [21] R. Li, Y. Zhang, Y. Wang, Z. Hong, R. Huang, and Z. Zhao, “Robust singing voice transcription serves synthesis,” 2024. [Online]. Available: https: //arxiv.org/abs/2405.09940 

- [22] D. Han, R. C. Repetto, and D. Jeong, “Finding tori: Self-supervised learning for analyzing korean folk song,” _Proceedings of the 24rd International Society for Music Information Retrieval Conference (ISMIR)_ , 2023. 

- [23] M. A. Muluneh, Y.-T. Peng, and L. Su, “Computational analysis of yaredawi yezema silt in ethiopian orthodox tewahedo church chants,” _arXiv preprint arXiv:2412.18788_ , 2024. 

- [24] A. Riou, B. Torres, B. Hayes, S. Lattner, G. Hadjeres, G. Richard, and G. Peeters, “Pesto: Real-time pitch estimation with self-supervised transposition-equivariant objective,” _Proceedings of the 26rd International Society for Music Information Retrieval Conference (ISMIR)_ , 2025. 

   - [33] D.-H. Lee, “A comparative study of pak tong-sil’s and jeong cheol-ho’s <yi jun yeolsa-ga> ( `박동실과 정철호 의` < `이준열사가` > `비교연구` ),” Master’s Thesis ( `음악학 석사학위논문` ), Seoul National University ( `서울대학교 대학원` ), 8 2017, department of Music, Korean Music Theory Major ( `음악과 국악이론전공` ). 

- [25] S. Kum and J. Nam, “Joint detection and classification of singing voice melody using convolutional recurrent neural networks,” _Applied Sciences_ , vol. 9, no. 7, p. 1324, 2019. 

- [26] Y. Li, R. Yuan, G. Zhang, Y. Ma, X. Chen, H. Yin, C. Xiao, C. Lin, A. Ragni, and E. e. a. Benetos, “Mert: Acoustic music understanding model with large-scale self-supervised training,” _The Twelfth International Conference on Learning Representations, ICLR 2024, Vienna, Austria, May 7-11_ , 2024. 

- [27] R. Yuan, Y. Ma, Y. Li, G. Zhang, X. Chen, H. Yin, Y. Liu, J. Huang, Z. Tian, B. Deng _et al._ , “Marble: Music audio representation benchmark for universal evaluation,” _Advances in Neural Information Processing Systems_ , vol. 36, pp. 39 626–39 647, 2023. 

- [28] A.-N. Kanatas, C. Papaioannou, and A. Potamianos, “Culturemert: Continual pre-training for cross-cultural music representation learning,” in _Proceedings of the 26rd International Society for Music Information Retrieval Conference (ISMIR)_ , 2025. 

- [29] J. Howard and S. Ruder, “Universal language model fine-tuning for text classification,” in _Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , 2018, pp. 328–339. 

- [30] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, “Focal loss for dense object detection,” in _Proceedings of the IEEE international conference on computer vision_ , 2017, pp. 2980–2988. 

- [31] S. J. Jo and `조순자` , “Musical characteristics and functions of p’ansori ch’angjo -focusing on song u-hyang’s pansori "ch’unhyangga"- ( `판소리` " `창조` " `의음악적 특 성과 기능 고찰` - `성우향 판소리` 「 `춘향가` 」 `를 중심으 로` -),” _Journal of the Society for Korean HistoricoMusicology (_ _`한국음악사학보` )_ , vol. 52, pp. 241–276, 2014. 

- [32] S. Chung, “A study on jeong cheol-ho’s creative pansori <yi sun-sin yeolsa-ga> ( `정철호의 창작판소리` < `이순 신 열사가` > `연구` ),” _Studies in Pansori (_ _`판소리연구` )_ , 2026.
