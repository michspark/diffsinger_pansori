---
title: "SongGLM: Lyric-to-Melody Generation with 2D Alignment Encoding and Multi-Task Pre-Training"
authors: "Jiaxing Yu, Xinda Wu, Yunfei Xu, Tieyao Zhang, Songruoyao Wu, Le Ma, Kejun Zhang"
year: 2025
venue: "AAAI 2025"
source_url: "https://arxiv.org/abs/2412.18107"
pdf_url: "https://arxiv.org/pdf/2412.18107.pdf"
code_url: "https://github.com/NEXTLab-ZJU/SongGLM"
relevance_note: >
  SongGLM uses a unified symbolic representation with two-dimensional word/phrase alignment and hierarchical blank infilling. The explicit alignment encoding is directly relevant to mapping Hangul syllables to notes and melismas. Its multi-task pretraining could be extended with mode classification or Pansori phrase-completion objectives.
---

# **SongGLM: Lyric-to-Melody Generation with 2D Alignment Encoding and Multi-Task Pre-Training** 

**Jiaxing Yu**<sup>1</sup> **, Xinda Wu**<sup>1</sup> **, Yunfei Xu**<sup>2</sup> **, Tieyao Zhang**<sup>1</sup> **, Songruoyao Wu**<sup>1</sup> **, Le Ma**<sup>1</sup> **, Kejun Zhang**<sup>1,3*</sup> 

1College of Computer Science and Technology, Zhejiang University 

2AI Center, Guangdong OPPO Mobile Telecommunications Corp., Ltd. 

3Innovation Center of Yangtze River Delta, Zhejiang University 

_{_ yujx, wuxinda _}_ @zju.edu.cn, xuyunfei@oppo.com, _{_ kreutzer0421, wsry, maller, zhangkejun _}_ @zju.edu.cn 

#### **Abstrac** **~~<u>t</u>~~** 

Lyric-to-melody generation aims to automatically create melodies based on given lyrics, requiring the capture of complex and subtle correlations between them. However, previous works usually suffer from two main challenges: 1) lyricmelody alignment modeling, which is often simplified to onesyllable/word-to-one-note alignment, while others have the problem of low alignment accuracy; 2) lyric-melody harmony modeling, which usually relies heavily on intermediates or strict rules, limiting model’s capabilities and generative diversity. In this paper, we propose SongGLM, a lyricto-melody generation system that leverages 2D alignment encoding and multi-task pre-training based on the General Language Model (GLM) to guarantee the alignment and harmony between lyrics and melodies. Specifically, 1) we introduce a unified symbolic song representation for lyrics and melodies with word-level and phrase-level (2D) alignment encoding to capture the lyric-melody alignment; 2) we design a multitask pre-training framework with hierarchical blank infilling objectives (n-gram, phrase, and long span), and incorporate lyric-melody relationships into the extraction of harmonized n-grams to ensure the lyric-melody harmony. We also construct a large-scale lyric-melody paired dataset comprising over 200,000 English song pieces for pre-training and fine-tuning. The objective and subjective results indicate that SongGLM can generate melodies from lyrics with significant improvements in both alignment and harmony, outperforming all the previous baseline methods. 

## **1 Introduction** 

Lyric-to-melody generation, which aims to automatically generate melodies from given lyrics, has attracted lots of attention from both academia and industry. When creating melodies, capturing the complex and subtle lyric-melody correlations is crucial. Previous works (Watanabe et al. 2018; Bao et al. 2019; Yu, Srivastava, and Canales 2021; Ju et al. 2022; Sheng et al. 2021; Lv et al. 2022; Zhang et al. 2022; Ding et al. 2024; Wang et al. 2024; Yu et al. 2024) in this field have achieved great progress in capturing these correlations, but still encounter two primary challenges: lyricmelody alignment modeling and harmony modeling. 

*Corresponding author. Copyright © 2025, Association for the Advancement of Artificial Intelligence (www.aaai.org). All rights reserved. 



<!-- Start of picture text -->
Limited Diversity<br>        <br>I want to know Lyric Intermediates Melody<br>Features Features<br>One-to-One One-to-Many<br>(a)  Alignment (b)  Harmony<br><!-- End of picture text -->

Figure 1: Illustration of lyric-to-melody generation challenges: alignment modeling and harmony modeling. 

1) Lyric-melody alignment modeling. Lyric-melody alignment denotes the quantitative relationships between syllables/words and notes, particularly the number of notes mapped to a single syllable or word, which has a significant impact on the richness and singability of a song. Since most existing works (Yu, Srivastava, and Canales 2021; Ju et al. 2022; Lv et al. 2022; Zhang et al. 2022) only explore the one-syllable/word-to-one-note (one-to-one) alignment, few works consider the one-syllable/word-to-multiple-notes (one-to-multiple) alignment. Bao et al. (2019) predicted the number of notes corresponding to the given syllable with a greedy alignment strategy. Sheng et al. (2021) utilized sentence-level and token-level attention masks to achieve alignment between word/syllable and note. However, these methods usually suffer from low alignment accuracy, attributable to their indirect ways of learning the lyric-melody alignment. Consequently, it is essential to introduce a unified representation for lyrics and melodies that directly captures the lyric-melody alignment. 

2) Lyric-melody harmony modeling. Lyric-melody harmony refers to the qualitative relationships between syllables/words and notes, emphasizing their feature coherence, which is crucial for the rhythmic and structural consistency of a song. Ju et al. (2022) proposed templates which consist of tonality, chord, rhythm, and cadence, serving as a bridge between lyrics and melodies to improve the harmony. Lv et al. (2022) extracted key features from lyrics, including tonality, rhythm, chord, and structure, and leveraged these features as the query to retrieve and concatenate pregenerated melody segments. Zhang et al. (2022) introduced several rules about lyric-melody relationships from the perspectives of tone, rhythm, and structure, and integrated them into the decoding step of lyric-to-melody generation models. These approaches rely heavily on either intermediates (tem- 

plates or keys) or strict rules which limit model’s capabilities and generative diversity. Therefore, proposing a method that ensures the lyric-melody harmony while maintaining generative creativity is essential. 

Specifically, to address the challenge of lyric-melody alignment modeling, we introduce a unified symbolic song representation that provides a comprehensive method to encode lyric and melodic information. For both words in lyrics and notes in melodies, the representation consists of three types of attributes: generic, content-related, and alignmentrelated. Generic attributes refer to basic properties that apply across both words and notes, such as token types. Contentrelated attributes contain distinct elements describing words or notes, such as the textual contents of words and the musical features of notes. Alignment-related attributes include word and phrase level alignment ids (word ID and phrase ID), serving as 2D alignment encoding that directly provide hierarchical alignment information between lyrics and melodies. 

To handle the challenge of lyric-melody harmony modeling, we propose a multi-task pre-training framework based on GLM (Du et al. 2022) that enables the model to capture multi-scale, multi-dimensional harmony between lyrics and melodies. We concatenate the word sequence from the lyrics with the note sequence from the melody, using the word sequence as a condition. Then, we create hierarchical blank infilling objectives (n-gram, phrase, and long span) from the perspective of word, phrase and song, to jointly pre-train the model by blanking out continuous spans of tokens from the note sequence and contextually reconstructing these spans. Since different n-grams contribute differently to the lyric-melody harmony, we explore the interaction of lyric and melodic features, including syllable stress, melodic peak and rhythm skeleton, and introduce two lyricmelody relationships between them. By incorporating these relationships into the process of n-gram extraction, we can select harmonized n-grams that best represent the significant and repeating patterns in the lyric-melody harmony. Furthermore, we construct a large-scale lyric-melody paired dataset based on MelodyNet (Wu et al. 2023), that contains more than 200,000 English song pieces for pre-training and finetuning. 

Our contributions are summarized as follows: 1) We propose SongGLM, a lyric-to-melody generation system that effectively tackles the challenges of lyric-melody alignment and harmony modeling. 2) We design 2D alignment encoding through a unified symbolic song representation to ensure the alignment between generated melodies and corresponding lyrics. 3) We propose a multi-task pre-training framework based on GLM with hierarchical blank infilling objectives (n-gram, phrase, and long span), and incorporate lyricmelody relationships into the extraction of harmonized n- grams to improve the harmony between lyrics and melodies. 4) Objective and subjective evaluation results show that SongGLM can generate high-quality melodies from lyrics with significant improvements in both alignment and harmony, outperforming all the previous baseline methods. This highlights the effectiveness of 2D alignment encoding and multi-task pre-training in lyric-to-melody generation. 

## **2 Background** 

### **2.1 Lyric-to-Melody Generation** 

Over the past few years, there have been advancements in deep learning approaches for lyric-to-melody generation. Bao et al. (2019), Lee, Fang, and Ma (2019), and Yu, Srivastava, and Canales (2021) adopted end-to-end models to generate melodies from lyrics. These methods cannot fully capture the relationships between lyrics and melodies due to the limited availability of paired lyric-melody dataset. To address this issue, Ju et al. (2022) divided the generation process into two stages, lyric-to-template and template-tomelody, to leverage unpaired data. Lv et al. (2022) proposed a generation-retrieval pipeline by sharing same key features between lyrics and melodies. Sheng et al. (2021) trained lyrics generation and melody generation models separately with unpaired data and performed attention based alignment modeling. Zhang et al. (2022) developed an expert system on Sheng et al. (2021) and Ju et al. (2022) that incorporated lyric-melody relationships from the music theory to improve lyric-melody harmony. However, the aforementioned studies are inadequate in effectively handling the complex and subtle correlations between lyrics and melodies, particularly failing to address both alignment modeling and harmony modeling concurrently. In this paper, we propose SongGLM, a novel lyric-to-melody generation system with 2D alignment encoding and multi-task pre-training to tackle these challenges. 

### **2.2 Pre-Training Frameworks** 

Pre-training frameworks have made significant contributions to the development of automatic music composition. Early encoder-only frameworks, like BERT (Devlin et al. 2019), adopted multi-layer bidirectional Transformer encoders to learn deep bidirectional representations, showing strong capabilities in music understanding tasks (Wang and Xia 2021; Zeng et al. 2021). MuseBERT (Wang and Xia 2021) leveraged BERT with a specific representation that merges musical attributes and relations for better music understanding. MusicBERT (Zeng et al. 2021), pre-training BERT with OctupleMIDI encoding and a tailored bar-level masking strategy, demonstrated strong performance across four music understanding tasks. Later decoder-only frameworks, like GPT (Radford et al. 2018), leveraged multi-layer unidirectional Transformer decoders to capture rich context information, which are suited for music generation tasks (Ens and Pasquier 2020). MMM (Ens and Pasquier 2020) was trained based on GPT-2 (Radford et al. 2019) by concatenating multiple tracks into a single sequence for conditional multitrack music generation. MuseNet<sup>1</sup> was also built upon GPT2 that can generate 4-minute music with different instruments and various styles. Encoder-decoder frameworks, like MASS (Song et al. 2019), integrated encoder and decoder modules for better understanding and generating music sequences (Sheng et al. 2021). SongMASS (Sheng et al. 2021) utilized the MASS pre-training method and attention-based alignment modeling for automatic song writing. Recently, 

1http://openai.com/blog/musenet 

more and more innovative and efficient frameworks (Dong et al. 2019; Raffel et al. 2020; Du et al. 2022; Touvron et al. 2023) have been proposed and adopted in different downstream tasks. Among them, GLM (Du et al. 2022), based on a unified encoder-decoder framework with autoregressive blank infilling, has shown promising results in music generation tasks (Wu et al. 2023). In this paper, we exploit the powerful capabilities of GLM, and build SongGLM to address the challenges encountered in lyric-to-melody generation. 

## **3 Method** 

### **3.1 System Overview** 

An overview of SongGLM is shown in Figure 2. Given the paired lyric-melody dataset, we first establish two relationships between lyrics and melodies based on their representative features, and incorporate these relationships into n-gram extraction to select the most harmonized n-grams. Then, we introduce a unified symbolic song representation with 2D alignment encoding and adopt a multi-task pre-training framework that employs hierarchical blank infilling objectives for lyric-to-melody generation. In the following subsections, we describe the details of harmonized n-gram extraction and lyric-to-melody generation. 



<!-- Start of picture text -->
Paired Lyric-Melody Dataset Harmonized N-gram Extraction<br>Somewhere over the rainbow … Melody Peak SMR N-grams<br>Lyric<br>Syllable Stress<br>          ... Rhythm S keleton SRR N-grams<br>Melody<br>Features Relationships N-gram Lexicon<br>Lyric-to-Melody Generation<br>Word Sequence Note Sequence N-grams Phrases Long Span<br>concat + Hierarchical Blank Infilling Objectives<br>Input Sequence SongGLM SongGLM<br>Unified Song Representation Multi-Task Pre-Training Fine-Tuning<br><!-- End of picture text -->

Figure 2: An overview of SongGLM. It includes two stages: harmonized n-gram extraction (detailed in Section 3.2) and lyric-to-melody generation (detailed in Section 3.3). 

### **3.2 Harmonized N-gram Extraction** 

N-grams are widely used in Music Information Retrieval for understanding and generating tasks (Zheng, Moh, and Moh 2017; Xiao et al. 2021; Wu et al. 2023). However, existing n-gram extraction methods (Zeng et al. 2021; Wu et al. 2023) often struggle to effectively capture the harmony between lyrics and melodies when applied to lyric-to-melody generation tasks. To address this challenge, we first introduce the three most representative features of lyrics and melodies, and establish the qualitative relationships between them based on these features. Then, we propose a novel n- gram extraction strategy that incorporates these relationships to select the most harmonized n-grams. 

#### **Features** 

We describe three key features of lyrics and melodies and the corresponding extraction functions ( _fw_ or _fn_ ) across the dimension of word, pitch and time, specifically: **syllable stress** , **melodic peak** , and **rhythm skeleton** . 

Table 1: Examples of syllable stress within words. 

|Words|Phoneme|Syllable Stress|
|---|---|---|
|”have”|HH AE V|AE - Primary Stress|
|”apple”|AE P AH L|<br>AE - Primary Stress<br>AH - Unstressed|
|”banana”|B AH N AE N AH|AH - Unstressed<br>AE - Primary Stress<br>AH - Unstressed|
|”watermelon”|W AO T ER M EH|AO - Primary Stress|
||L AH N|<br>ER - Unstressed|
|||EH<br>-<br>Secondary|
|||Stress|
|||AH - Unstressed|



**Syllable Stress.** Syllable stress (Ladefoged, Draper, and Whitteridge 1958) refers to the emphasis placed on particular syllables within words. The sequence of syllable stress represents the rhythmic pattern of lyrics, and plays a crucial role in lyric-to-melody generation. According to the CMU Pronouncing Dictionary<sup>2</sup> , each syllable stress can be categorized into three levels on an ordinal scale: Unstressed, Primary Stress, and Secondary Stress. Table 1 presents several examples of syllable stress within words from the CMU Pronouncing Dictionary. For the “Syllable Stress” feature, we define _fw_ as follows: 



where _si ∈{_ 0 _,_ 1 _,_ 2 _}_ represents the stress level of the _i_<sup>_th_</sup> syllable in a word, with 0 indicating Unstressed, 1 indicating Primary Stress, and 2 indicating Secondary Stress. 



Figure 3: Examples of melodic peaks in the song. 

**Melodic Peak.** Melodic peaks (Eitan 2016) refer to the notes with a higher pitch compared to the preceding and subsequent notes. The sequence of melodic peaks describes the movement pattern of the melody among high pitches. Figure 3 illustrates examples of melodic peaks (green blocks) in the song. For the “Melodic Peak” feature, given the pitch sequence _P_ = [ _p_ 1 _, . . . , pn_ ] of the melody, we define _fn.MP_ for the _i_<sup>_th_</sup> note as follows: 







<!-- Start of picture text -->
Day after day i’ll always love you. Live just to say i’ll always love you.<br><!-- End of picture text -->

Figure 4: Examples of the rhythm skeleton in the song. 

**Rhythm Skeleton.** The rhythm skeleton (Zhang et al. 2023) represents a set of specific notes that are acoustically more prominent than others, due to the joint effect of meter and rhythm on the time dimension. Following (Zhang et al. 2023), we extract metrical accents, agogic accents on metrical accents, and agogic accents on syncopations as the rhythm skeleton. Figure 4 illustrates examples of rhythm skeleton (green blocks) in the song. For the “Rhythm Skeleton” feature, given the rhythm skeleton sequence _RS_ = [ _N_ 1 _, . . . , Nz_ ] of the melody, we define _fn.RS_ for the _i_<sup>_th_</sup> note as follows: 





<!-- Start of picture text -->
Rhythm<br>Skeleton<br>Melodic<br>Peak<br>Lyrics  Some where over the rainbow way up high.<br>Syllable<br>Stress<br>(a) Original version of the song “Some where over the rainbow”.<br>Rhythm<br>Skeleton<br>Melodic<br>Peak<br>Lyrics  Some where over the rainbow way up high.<br>Syllable<br>Stress<br>(b) A bad case that illustrates mismatch between syllable stress and musical accent.<br>Skeleton Note Melodic Peak Normal Note<br>Primary Stress Secondary Stress Unstressed<br><!-- End of picture text -->

Figure 5: An example of lyric and melodic features, as well as the relationships between them. 

#### **Relationships** 

Since stressed syllables are often associated with musically accented notes (Nichols et al. 2009), we reveal the mechanism of interaction between lyric and melodic features and introduce two relationships. 

**Syllable Stress and Melodic Peak (SMR).** Composers usually employ melodic peaks to emphasize certain syllables in songwriting. Specifically, as shown in Figure 5(a), a high level of syllable stress tends to occur with the melodic peak. 

**Syllable Stress and Rhythm Skeleton (SRR).** Rhythm skeleton is another method by which composers highlight specific words in a song. For instance, as illustrated in Figure 5(a), syllables with high stress levels are often associated with the note in the rhythm skeleton. 

The correspondence between syllable stress and melodic accents can significantly improve the harmony between lyrics and melodies. On the other hand, if a melodic accent mismatches with syllable stress (red block in Figure 5(b)), it may disrupt the natural flow of the song, potentially resulting in disharmony that can detract from the overall listening experience. 

#### **Extraction Strategy** 

To capture the above relationships and ensure harmony between lyrics and melodies, we propose a novel n-gram extraction strategy. This strategy involves calculating a composite score for each n-gram, which includes both a melodic score and a lyric-melody relationship score. N-grams with high composite scores are selected as harmonized n-grams. The details of this strategy are outlined below. 

Given a word sequence _W_ of lyrics, a note sequence _N_ of melody, and paired feature extraction functions _fw_ and _fn_ ( _fn.MP_ or _fn.RS_ ) from lyric-melody relationships, we denote each word-note feature pair as a joint uni-gram _{_ ( _fw_ ( _w_ ) _, fn_ ( _Nw_ )) _| w ∈ W, Nw ⊆ N }_ , where _Nw_ represents the set of notes corresponding to the single word _w_ . Subsequently, we extract joint n-grams for _n_ ranging from 2 to 12, comprising lyric n-grams _fw_ ( _Wn_ ) with _n_ words and melodic n-grams _fn_ ( _NWn_ ). Furthermore, we compute t-statistic scores _st_ (Xiao et al. 2021) for the lyric and melodic n-grams separately, _sl_ and _sm_ . Each melodic n- gram _fn_ ( _NWn_ ) is associated with a set of _m_ distinct lyric n-grams _Fw_ ( _Wn_<sup>_m_)=</sup><sup>_{fw_(</sup><sup>_W_1</sup> _n_<sup>)</sup><sup>_, . . . , fw_(</sup><sup>_W m_</sup> _n_<sup>)</sup><sup>_}_fromdif-</sup> ferent joint n-grams. Finally, the score _s_ of a joint n-gram _{_ ( _fw_ ( _Wn_ ) _, fn_ ( _NWn_ )) _| Wn ⊆ W, NWn ⊆ N }_ consists of two parts (the melodic n-gram t-statistic score _sm_ and the lyric-melody relationship score _slm_ ), which is defined as: 













where _p_ represents the occurrence probability of a given lyric n-gram among all corresponded lyric n-grams to the melodic n-gram, _C_ represents the concentration of the lyric n-gram set associated with the melodic n-gram, derived from the normalized entropy _H_<sup>_′_</sup> . The higher the concentration _C_ , the better the joint n-gram represents a significant and repeating pattern in the lyric-melody relationship, thereby more effectively influencing the harmony between lyrics and melodies. Based on their scores, we select the top 25% of joint n-grams as harmonized n-grams to construct the final n-gram lexicon for word-level sampling in lyric-to-melody generation. 

|Attribute Type|Attribute Name|Representation|# Size|
|---|---|---|---|
||Bar<br>Position|Bar<br>~~V~~al (Val_∈{x ∈_N_|_0_≤x ≤_127_}_)<br>Pos<br>~~V~~al (Val_∈{_0_,_30_,_60_, . . . ,_1890_} ∪{_0_,_40_,_80_, . . . ,_1880_}_)|128<br>96|
|Content-Related|Pitch<br>Duration<br>Tempo<br>Text|Pitch<br>~~V~~al (Val_∈{x ∈_N_|_0_≤x ≤_127_}_)<br>Dur<br>~~V~~al (Val_∈{_30_,_60_,_90_, . . . ,_1920_} ∪{_40_,_80_,_160_,_320_,_640_}_)<br>Large (Tempo_<_60), Larghetto (Tempo_∈_[60_,_66)), Adagio (Tempo_∈_[66_,_76)),<br>Andante (Tempo_∈_[76_,_108)), Moderato (Tempo_∈_[108_,_120)),<br>Allegro (Tempo_∈_[120_,_168)), Presto (Tempo_≥_168)<br>”the”, ”i”, ”a”, ”you”, ”and”, ”to”,_. . ._, ”ratio”|128<br>69<br>7<br>23,648|
|Alignment-Related|<sup>Word ID</sup><br>Phrase ID|Word<br>~~V~~al (Val_∈{x ∈_N_|_0_≤x ≤_255_}_)<br>Phrase<br>~~V~~al (Val_∈{x ∈_N_|_0_≤x ≤_127_}_)|256<br>128|
|Generic|Token Type|Word, Note|2|



Table 2: Details of attributes in our unified symbolic song representation. 

### **3.3 Lyric-to-Melody Generation** 

On top of the above extracted harmonized n-grams, we build SongGLM upon GLM (Du et al. 2022) with a single Transformer-based encoder-decoder framework for lyric-tomelody generation, as shown in Figure 6. In the pre-training stage, we adopt a multi-task pre-training framework with hierarchical blank infilling objectives. In the fine-tuning and inference stage, we utilize causal language modeling to predict the next note sequentially from left to right. 

#### **Unified Symbolic Song Representation** 

Inspired by OctupleMIDI (Zeng et al. 2021), We design a unified symbolic song representation for lyric-to-melody generation that allows the model to learn the lyric-melody alignment in an efficient and direct way. It consists of three different types of tokens: **_Word_** , **_Note_** and **_Special_** , each containing three sets of attributes: content-related, alignmentrelated, and generic. We list all the attributes in Table 2. For each token, we consolidate the attributes into a single compound token to reduce the sequence length. 

For **_Word_** and **_Note_** tokens, we assign the same alignmentrelated and generic attributes but different content-related attributes. Specifically, alignment-related attributes include two alignment ids, as shown in Figure 6(a). The first alignment id represents word-level alignment, called Word ID. For each **_Word_** token, it denotes the position in the word sequence, starting from 0 to the total length - 1. For each **_Note_** token, it equals to the Word ID of the word corresponding to the note. The second alignment id represents phrase-level alignment, named Phrase ID. For both tokens, the Phrase IDs refer to the musical phrase to which they belong. The above two alignment ids are encoded into embedding vectors, serving as **2D alignment encoding** to guarantee the hierarchical alignments between words and notes. Generic attributes include token types, which enhance the model’s capacity to differentiate between **_Word_** and **_Note_** . And for content-related attributes, **_Note_** tokens comprise five musical elements: bar, position, pitch, duration, and tempo, while **_Word_** tokens contain the text of the word. We only select words that are included in the CMU Pronouncing Dictionary and sorted them according to their frequency of occurrence in the lyrics. To facilitate computational modeling, we set content-related attributes of the **_Word_** token to _None_ in the 



<!-- Start of picture text -->
Algorithm 1: Musical Phrase Boundary Recognition<br>Input:<br>Word sequence of lyrics  W =  {W 1 , . . . , Wm}<br>Note sequence of melody  N =  {N 1 , . . . , Nn}<br>Output:<br>Musical phrase ending notes  E =  {E 1 , . . . , Ex}<br>1: function  LYRICSBASEDRECOGNITION( W )<br>2: LE ←{}<br>3: for  i ← 0 to  m  do<br>4: if  Wi contains punctuation marks  then<br>5: LE .append( Wi )<br>6: end if<br>7: end for<br>8: return  LE<br>9: end function<br>10: function  MELODYBASEDRECOGNITION( N )<br>11: L ← LongNotes ( N )<br>12: R ← RestNotes ( N )<br>13: ME ← L ∪ R<br>14: i ← 1<br>15: while  i < n  do<br>16: if  MEi− 1 and  MEi are adjacent in  N then<br>17: D ←|MEi− 1 .duration − MEi.duration|<br>18: if  D >  240  then<br>19: remove  MEi<br>20: else<br>21: remove  MEi− 1<br>22: end if<br>23: end if<br>24: i ← i  + 1<br>25: end while<br>26: return  ME<br>27: end function<br>28: LR ← LYRICSBASEDRECOGNITION( W )<br>29: MR ← MELODYBASEDRECOGNITION( N )<br>30: PR ← len ( LR ) ▷ calculate the punctuation mark ratio<br>len ( W  )<br>31: if  PR <  0 . 1  then<br>32: return  MR<br>33: else<br>34: return  LR<br>35: end if<br><!-- End of picture text -->

**_Note_** token, and vice versa. 

For **_Special_** tokens, we adopt five special delimiter symbols: _<BOS>_ , _<EOS>_ , _<MASK>_ , _<PAD>_ , and _<SEP>_ . Similar to the **_Word_** and **_Note_** tokens, every **_Special_** token contains all attributes, each bearing the same value as itself. 

#### **Multi-Task Pre-Training** 

Multi-task pre-training has been shown to enhance model’s performance in a variety of tasks (Sun et al. 2021; Wu et al. 2023). Meanwhile, autoregressive blank infilling is an effective pre-training approach for language models (Du et al. 2022; Wu et al. 2023). Following their success, we implement a multi-task pre-training framework with hierarchical autoregressive blank infilling objectives in SongGLM. 

Autoregressive blank infilling involves blanking out continuous spans of tokens from the input sequence and contextually reconstructing these spans during model training. Given an input sequence _S_ = [ _W_ 1 _, . . . , Wm, N_ 1 _, . . . , Nn_ ], multiple token spans _s_ = _{s_ 1 _, . . . , sk}_ are sampled from the note sequence _N_ . Each span _si_ corresponds to a series of consecutive tokens [ _si,_ 1 _, . . . , si,li_ ] in _N_ , and is replaced with a single special token _<MASK>_ , forming a corrupted token sequence _Scorrupt_ . The model is trained to predict the missing tokens within the spans from the corrupted token sequence in an autoregressive way, with access to the corrupted token sequence and previously predicted spans. Formally, the generation probability of the _i_<sup>_th_</sup> masked span is defined as: 





And an autoregressive blank infilling objective is performed by minimizing the negative likelihood (loss) as follows: 



We construct three hierarchical autoregressive blank infilling objectives for pre-training to capture the multi-scale, multi-dimensional harmony between lyrics and melodies. **Word-Level.** Based on the extracted n-gram lexicon, we randomly sample two types of harmonized n-grams from the note sequence with the Maximum Matching Algorithm (Xiao et al. 2021). The total length of sampled n-grams constitutes 15% of the note sequence. We replace each sampled n-gram with 1) the _<MASK>_ token 80% of the time, 2) a random n-gram 10% of the time, and 3) the original n-gram 10% of the time. These objectives aims to capture word-note level harmony between lyrics and melodies. 

**Phrase-Level.** Multiple musical phrases are sampled from the note sequence, with the total length accounting for 50% of the original note sequence length. We consider both lyric and melodic information for musical phrase boundary recognition. The detailed detection algorithm is shown in Algorithm 1. This objective aims to capture lyric-phrase level harmony between lyrics and melodies, as well as to ensure the coherence of melodic contexts. 

**Song-Level.** We sample a single long span that covers 50% of the original note tokens. This objective aims to improve 

the overall harmony between lyrics and melodies, and enhance the model’s ability of melodic structure modeling. 

The loss of our proposed multi-task pre-training objectives is defined as: 



#### **Sequence Modeling** 

**Pre-Training.** In the pre-training stage, the input sequence _S_ contains three parts: Part A is the word sequence _W_ , Part B is the corrupted note sequence, and Part C consists of the masked spans with each separated by a _<SEP>_ token. Tokens in Part A & Part B form the corrupted sequence _Scorrupt_ , and can attend to each other. Part C tokens can only attend to preceding tokens, and tokens in Part A & Part B. Figure 6(b) illustrates how attention weight is modified through the self-attention mask to control the token’s attention. Formally, _WA_ and _M_ are described as: 





With this mechanism, our unified model effectively learns a bidirectional encoder for Part A & Part B, and a unidirectional decoder for Part C. 

**Fine-Tuning and Inference.** In the fine-tuning and inference stage, we employ causal language modeling. The input sequence begins with the word sequence (Part A) and a _<BOS>_ token (indicating the start of the note sequence), and the model predicts the next token in an autoregressive manner until it generates an _<EOS>_ token. 

## **4 Experiments** 

### **4.1 Lyric-Melody Dataset** 

A large-scale paired dataset is critical for lyric-to-melody generation models to capture lyric-melody correlations and attain superior performance. However, the current largest paired dataset (Yu, Srivastava, and Canales 2021) only contains 12,197 MIDI songs and lacks one-to-multiple alignment. In this paper, we acquire approximately 1.6 million raw MIDI data from MelodyNet (Wu et al. 2023), and construct a large-scale lyric-melody paired dataset with varied word-note alignments, including both one-to-one and oneto-multiple alignments. 

#### **Data Processing** 

To obtain high-quality MIDI songs from raw MIDI data, we perform data processing in four phases: lyric processing phase, melody processing phase, lyric-melody combined processing phase, and de-duplication phase. **Lyric Processing Phase.** First, we clean the lyrics by retaining only English letters and punctuation marks<sup>3</sup> , and converting the text to lowercase. Second, given the mixture of words and syllables in the lyrics, we combine syllables into 

3The punctuation marks refer to quotes, commas, colons, semicolons, periods, question marks, and exclamation marks. 



<!-- Start of picture text -->
Top 25%<br>fn 0 1 0 0 0 0 1 ... ⇠ ... slm + s Rank using  s ...<br>Somewhere over the rainbow ... Melody Peak SMR sm Harmonized N-gram Lexicon<br>Lyric ...<br>fw 1 1 1 0 0 1 2 ...<br>          ... Syllable Stress sm Joint N-grams Top 25%<br>Melody<br>fn 1 0 1 0 0 1 0 ... ⇠ ... slm + s Rank using  s ...<br>Feature Rhythm Skeleton Relationship SRR Composite Score Calculation Harmonized N-gram Lexicon<br>Extraction Construction<br>... ... ... ... ...<br>Word Sequence from Lyric Note Sequence from Melody N-grams Phrases Long Span<br>concat + Hierarchical Blank Infilling Objectives for Multi-Task Pre-Training<br>Key<br>Part A Part B Part C Part A Bar Embedding Part A & Part B × ×Part C× × × allow to attend<br>B ... E B M M ... E S S B ... E B PositionPitch EmbeddingEmbedding ××× ××× ××× ××× ××× × prevent from<br>× × × × × attending<br>B:E: <<BOSEOS>> M:S: <<MASKSEP> > Unified Transformer S S Melody Alignment Encoding2D  Token TypePhrase IDDurationWord IDText EmbeddingEmbeddingEmbeddingEmbeddingEmbedding + TokenInput ×××× ××××× ×××××× ××××××× ××××××××<br>Pre-Training Fine-Tuning & Inference (a)  Unified Song Representation (b)  Self-Attention Mask<br>Linear Part B & Part A<br>Query<br>Part C<br><!-- End of picture text -->

Figure 6: Illustration of our proposed SongGLM. In the harmonized n-gram extraction stage (top), we construct two lyricmelody relationships based on their features, and incorporate these relationships into n-gram extraction to select the top 25% as harmonized n-grams. In the lyric-to-melody generation stage (bottom), we leverage the extracted n-grams and propose three hierarchical blank infilling objectives for multi-task pre-training. We adopt casual language modeling for fine-tuning and inference. (a) Unified song representation for both lyrics and melodies. (b) Self-attention mask in the unified transformer. 

words, and then remove words not in the CMU Pronouncing Dictionary. Finally, we filter the lyrics through heuristic rules, eliminating those with a high repetition of words (greater than 20%) and a high proportion of long/short words (greater than 50%). 

**Melody Processing Phase.** First, we extract melodies with a 4/4 time signature and a constant tempo from the raw MIDI data. Second, to fit the range of human vocals, we perform octave transposition by adjusting the pitch range from C3 to C5 and quantize notes to the closest quantization grids including 16th, 32nd, 64th notes, and triplets. Finally, we filter out the empty bars in each melody and only consider melodies with at least 8 bars. 

**Lyric-Melody Combined Processing Phase.** For every piece of song, we align the start time of each word to the nearest note. If multiple words correspond to the same note, only one of the words is retained. After this phase, we can obtain a lyric-melody paired dataset with word-note level alignments. 

**De-Duplication Phase.** We apply both internal and external de-duplication to the processed dataset by the hash value of note sequences and lyric sequences. 

After data processing, the final dataset contains 206,884 English MIDI songs with 4,921.79 hours of melodies in total, which can be directly used for lyric-to-melody generation tasks. Detailed dataset statistics are shown in Table 3. 

#### **Data Analysis** 

To analyze the musical attributes and word-note alignments within our dataset, we calculate the distribution of pitch, duration, Inter Onset Interval (IOI) (Yang and Lerch 2020) and notes per word, as individually illustrated in Figure 7. It in- 

Table 3: Statistics of lyric-melody dataset. 

|Items|# Size|
|---|---|
|# of songs|206,884|
|Total duration (hours)|4,921.79|
|Average duration of per song (seconds)|85.64|
|Average # of words per song|114.56|
|Average # of notes per song|143.65|



Table 4: The model configurations of SongGLM. 

|Configurations|SongGLMsmall|SongGLMbase|
|---|---|---|
|# of encoder/decoder layers|4|8|
|# of attention heads|8|8|
|Hidden size|1024|1536|
|FFN inner hidden size|2048|3072|
|Embedding sizes|||
|_·_ Bar|16|32|
|_·_ Position|256|512|
|_·_ Pitch|256|512|
|_·_ Duration|256|512|
|_·_ Tempo|128|256|
|_·_ Text|768|1024|
|_·_ Word ID|256|512|
|_·_ Phrase ID|256|512|
|_·_ Token Type|16|32|
|# of trainable parameters|57M|200M|



dicates that the majority of note pitches fall within the range of 48 to 72 due to octave transposition, and the presence of triplets enhances the diversity of note durations and IOIs, thus providing rich knowledge for the model to understand lyric-melody harmony. Furthermore, approximately 20% of the words correspond to multiple notes, which is crucial for the model to capture complex alignments between lyrics and melodies. 

steps to 100,000 with a batch size of 4. The learning rate is warmed up over the first 20,000 steps to a peak value of 0.00005, and then decays with cosine annealing. For inference, we apply the temperature-controlled stochastic sampling method with top- _k_ (Keskar et al. 2019) ( _k_ = 10, _temperature_ = 0 _._ 9). Other parameters remain consistent with the settings used in pre-training. 

### **4.3 Evaluation Metrics** 



<!-- Start of picture text -->
Note Pitch Note Duration<br>(a) Distribution of note pitches. (b) Distribution of note durations.<br>Note IOI Notes Per Word<br>(c) Distribution of note IOIs. (d) Distribution of notes per word.<br>Probability Probability<br>Probability Probability<br><!-- End of picture text -->

Figure 7: Distribution of music attributes in our lyric-melody dataset. 

### **4.2 Model Configuration** 

SongGLM uses a single Transformer (Vaswani et al. 2017) as the basic model structure, and is pre-trained in two versions: 1) SongGLMsmall on the small-scale dataset, containing 40,000 songs randomly selected from the full pretraining dataset, which aims to compare with baselines that are also pre-trained on the small-scale dataset; 2) SongGLMbase on the full pre-training dataset, for demonstrating the best capability of SongGLM and presenting the state-of-the-art results. Detailed configurations of two SongGLM models are shown in Table 4. We adopt our proposed multi-task pre-training framework for both SongGLMsmall and SongGLMbase. 

#### **Pre-training and Fine-tuning Details** 

SongGLM is pre-trained on a single NVIDIA A100 80GB Tensor Core GPU over a total of 250,000 steps. The batch size is set to 92, with each sequence up to 768 tokens. The dropout rate is 0.1. We employ AdamW optimizer ( _β_ 1 = 0 _._ 9, _β_ 2 = 0 _._ 98, _ϵ_ = 10<sup>_−_6</sup> ) with weight decay of 0.01. We use the one-cycle learning rate policy to schedule the learning rate. Specifically, it includes a warm-up phrase for the first 50,000 steps to a maximum learning rate of 0.00035, followed by a cosine decay until it reaches 250,000 total updates. 

After pre-training, we fine-tune SongGLM for the lyricto-melody generation task. It aims to generate high-quality and correlated melody from given lyrics. We set training 

In this subsection, we present a series of objective and subjective metrics used to evaluate the performance of SongGLM for lyric-to-melody generation. 

#### **Objective Metrics** 

We consider the following objective metrics to evaluate lyric-melody harmony by measuring the similarity between generated and ground-truth melodies (Zhang et al. 2022; Sheng et al. 2021; Ju et al. 2022), in terms of pitch, duration, Inter Onset Interval (IOI) (Yang and Lerch 2020), and the overall melody sequence. Besides, we propose alignment distribution similarity to measure the consistency of word-note alignments across the generated and ground-truth melodies. To reduce the effects of stochastic sampling, we conduct each experiment on the test set 10 times. 

- **Pitch Distribution Similarity (** _DP_ **):** we compute the average Overlapped Area (Ren et al. 2020) of the Pitch Class Histogram (PCH) distribution to evaluate the overall tonal similarity between the generated and groundtruth melodies. 

- **Duration Distribution Similarity (** _DD_ **):** we quantize the note duration into 69 classes corresponding to 69 duration attributes in Table 2, and compute the average Overlapped Area of the duration distribution to evaluate the overall temporal similarity between the generated and ground-truth melodies. 

- **IOI Distribution Similarity (** _DIOI_ **):** IOI is the time interval between two note onsets. We compute the average Overlapped Area of the IOI distribution to evaluate the overall rhythmic pattern similarity between the generated and ground-truth melodies. 

- **Melody Distance (** _MD_ **):** we convert the note sequence into a time series of pitches based on their durations, with a granularity of 10 (1/192 whole note), and perform pitch normalization by subtracting the average pitch of the entire sequence from each pitch. We use dynamic time warping (Berndt and Clifford 1994) to measure the Euclidean Distance between the generated and groundtruth time series. 

- **Alignment Distribution Similarity (** _DA_ **):** to evaluate the word-note alignment, we extract the alignment ( _N_ ) distribution histogram for both generated and groundtruth songs based on the correspondence of one word to _N_ notes, and compute the average Overlapped Area. 

#### **Subjective Metrics** 

For subjective evaluation, we conduct a human listening test and compare SongGLM with the original and ReLyMeequipped SongMASS and TeleMelody. We apply each 

|**Model**|**Alignment**||**Harm**|**ony**||
|---|---|---|---|---|---|
||_DA_(%)_↑_|_DP_(%)_↑_|_DD_(%)_↑_|_DIOI_(%)_↑_|_MD ↓_|
|SongMASS|-|87.25_±_1.39|75.79_±_1.23|81.94_±_2.02|8.48_±_0.75|
|TeleMelody|-|89.62_±_1.12|84.55_±_1.52|79.38_±_0.88|6.36_±_0.89|
|ReLyMe (in SongMASS)|-|90.25_±_0.80|84.65_±_0.93|86.69_±_1.04|6.98_±_0.80|
|ReLyMe (in TeleMelody)|-|92.19_±_0.72|87.52_±_1.02|84.80_±_1.17|5.90_±_0.88|
|SongGLMsmall|94.32_±_0.64|96.48_±_0.94|95.34_±_0.99|93.44_±_0.72|4.17_±_0.21|
|SongGLMbase|**96.83****_±_ 0.59**|**96.50****_±_ 0.71**|**96.48****_±_ 0.97**|**94.10****_±_ 0.93**|**3.85****_±_ 0.30**|
|Scratch|84.15_±_0.69|88.61_±_0.83|86.97_±_1.09|82.91_±_1.03|6.29_±_0.84|
|CLM|90.20_±_0.66|91.90_±_0.68|90.69_±_1.04|88.09_±_0.99|4.95_±_0.32|
|– 2D Alignment Encoding|83.57_±_0.89|92.12_±_0.84|87.40_±_1.02|84.61_±_1.11|5.67_±_0.60|
|Random|93.87_±_0.68|92.84_±_0.65|92.06_±_1.11|89.07_±_1.21|4.68_±_0.52|
|Harmonized N-gram|93.74_±_0.51|94.11_±_0.67|93.65_±_1.09|91.88_±_1.05|4.40_±_0.48|
|– SMR|93.67_±_0.60|91.77_±_0.78|92.98_±_1.06|91.13_±_1.03|4.79_±_0.41|
|– SRR|93.54_±_0.59|93.93_±_0.68|90.81_±_1.03|89.04_±_1.10|4.86_±_0.45|
|Phrase|92.95_±_0.58|94.09_±_0.66|93.71_±_1.21|91.72_±_1.17|4.66_±_0.25|
|Long|93.54_±_0.67|94.24_±_0.63|93.67_±_1.06|91.68_±_1.10|4.60_±_0.49|



Table 5: Objective results of SongGLM with different settings and baseline systems (Mean _±_ SD). SMR refers to syllable stress and melodic peak relationship, and SRR refers to syllable stress and rhythm skeleton relationship. 

|**Model**||**Melody**|||**Melody +**|**Lyrics**||
|---|---|---|---|---|---|---|---|
||Richness|Consistency|Listenability|Rhythmicity|Structure|Singability|Overall|
|SongMASS|6.10_±_0.39|6.03_±_0.36|5.91_±_0.40|5.76_±_0.39|5.78_±_0.28|5.68_±_0.38|5.77_±_0.32|
|TeleMelody|6.54_±_0.36|6.38_±_0.35|6.39_±_0.42|6.33_±_0.42|6.26_±_0.38|6.38_±_0.42|6.45_±_0.28|
|ReLyMe (in SongMASS)|6.57_±_0.38|6.33_±_0.38|6.39_±_0.38|6.46_±_0.44|6.41_±_0.34|6.39_±_0.45|6.51_±_0.37|
|ReLyMe (in TeleMelody)|7.12_±_0.30|7.01_±_0.36|7.06_±_0.36|6.91_±_0.30|6.93_±_0.27|6.81_±_0.35|6.95_±_0.31|
|SongGLMsmall|7.28_±_0.32|7.47_±_0.29|7.41_±_0.41|7.48_±_0.33|7.63_±_0.27|7.57_±_0.47|7.60_±_0.37|
|SongGLMbase|**7.54****_±_ 0.28**|**7.78****_±_ 0.38**|**7.74****_±_ 0.34**|**7.66****_±_ 0.25**|**7.75****_±_ 0.28**|**7.83****_±_ 0.39**|**7.79****_±_ 0.31**|



Table 6: Subjective results of SongGLM and baseline systems. Each score is calculated with 95% confidence intervals. 

model to generate 15 samples randomly and invite 10 participants, where 6 of them can understand basic music theory, to evaluate these samples. Specifically, we require all participants to score each sample using a ten-point scale (1 for lowest and 10 for highest) from two aspects: 1) the quality of the generated melody; 2) the quality of the overall sample, considering both the melody and corresponding lyrics. Detailed subjective metrics on these two aspects are described below. We utilize ACE Studio<sup>4</sup> to synthesize the singing voice from lyrics and melodies, and provide participants with the lyrics, melodies and singing voice. 

**For the generated melody:** 

- **Richness:** does the melody have rich and creative content? 

- **Consistency:** does the melody sound smooth and have clear direction? 

- **Listenability:** the overall listenability of the melody. 

**For the overall sample:** 

- **Rhythmicity:** are the lyrics and melody consistent in terms of beat patterns and rests? 

4https://www.acestudio.ai 

- **Structure:** do the melody and lyrics share similar structural patterns, such as reasonable repetition and variation? 

- **Singability:** is the melody well matched with the lyrics in terms of quantity, and do the lyrics sound natural with the melody? 

- **Overall:** the overall quality of the sample. 

### **4.4 Main Results** 

To verify the effectiveness of SongGLM in the alignment and harmony between lyrics and melody, we compare SongGLMsmall to the original and ReLyMe-equipped SongMASS and TeleMelody with same system configurations. The objective results are shown in Table 5. It is evident that SongGLMsmall significantly surpasses the baseline models across all objective metrics. Specifically, _DA_ indicates that SongGLMsmall outperforms in lyric-melody alignment, while _DP_ , _DD_ , _DIOI_ and _MD_ suggest that SongGLMsmall is the most capable of ensuring the harmony between lyrics and melodies. Table 6 shows the subjective results, from which we can see that for melody itself, SongGLMsmall can generate diverse and consistent melodies. For the overall song, SongGLMsmall not only ensures the rhythmic and 

structural consistency between lyrics and melody, but also achieves the best results in singability and overall performance. Besides, SongGLMbase achieves better results with a larger model and pre-training dataset in both objective and subjective evaluations, showing the scalability and capability of SongGLM. 

### **4.5 Method Analysis** 

In this subsection, we analyze the effects of the designed 2D alignment encoding, lyric-melody relationships, and multitask pre-training by conducting experiments on the following nine settings of SongGLMsmall with same configurations. Table 5 presents the overall objective results of these settings. 

- **Scratch:** train from scratch on the full dataset, without pre-training nor 2D alignment encoding. 

- **CLM:** pre-train using casual language modeling (CLM). 

- **CLM – 2D Alignment Encoding:** pre-train using CLM, without 2D alignment encoding. 

- **Random:** pre-train using a random span sampling strategy (Joshi et al. 2020). 

- **Harmonized N-gram:** pre-train using our proposed harmonized n-gram sampling strategy. 

- **Harmonized N-gram – SMR:** pre-train using our proposed harmonized n-gram sampling strategy, without syllable stress and melodic peak relationship (SMR). 

- **Harmonized N-gram – SRR:** pre-train using our proposed harmonized n-gram sampling strategy, without syllable stress and rhythm skeleton relationship (SRR). 

- **Phrase:** pre-train using a random phrase sampling strategy. 

- **Long:** pre-train using a single long span sampling strategy (Du et al. 2022). 

**Effectiveness of 2D Alignment Encoding.** To verify the effectiveness of 2D alignment encoding, we compare the performance of CLM-based SongGLMsmall with and without 2D alignment encoding. For settings without 2D alignment encoding, we assign notes to each word in lyrics, ensuring that the number of notes for each word equals to the number of vowels in the word. As shown in Table 5, our proposed 2D alignment encoding achieve much better scores on _DA_ , due to its excellent ability to directly capture the alignment between lyrics and melodies. 

**Effectiveness of Lyric-Melody Relationships.** To verify the contribution of each relationship, we conduct experiments based on the harmonized n-gram setting, excluding each relationship separately. The results in Table 5 show that the syllable stress and melodic peak relationship mainly contributes to pitch harmony ( _DP_ ) between lyrics and melodies, while the syllable stress and rhythm skeleton relationship plays an important role in rhythm harmony ( _DIOI_ and _DD_ ). **Effectiveness of Multi-Task Pre-Training.** To further explore the benefits of multi-task pre-training, we compare it with single-task pre-training: 1) Harmonized N-gram, 2) Phrase, and 3) Long. The results in Table 5 show that our 

proposed multi-task pre-training method achieves the highest performance among all settings, demonstrating its excellent modeling performance on lyric-to-melody generation. 

## **5 Conclusion** 

In this paper, we propose SongGLM, a lyric-to-melody generation system that leverages 2D alignment encoding and multi-task pre-training to ensure the alignment and harmony between lyrics and melodies. We introduce a unified symbolic song representation for lyrics and melodies that contains generic, content-related, and alignment-related attributes, and 2D alignment encoding to capture accurate alignments between lyrics and melodies. We design a multitask pre-training framework with hierarchical blank infilling objectives (n-gram, phrase, and long span), and integrate lyric-melody relationships into the extraction of harmonized n-grams to guarantee the harmony between lyrics and melodies. Both objective and subjective results indicate that our proposed SongGLM can generate high-quality melodies from lyrics with remarkable lyric-melody alignment and harmony. Furthermore, method analysis shows the effectiveness of the detailed designs in SongGLM. In the future, we plan to extend our research to include more languages, such as Chinese, and explore the application of SongGLM to other automatic music composition tasks, such as text-to-music generation and video-to-music generation. 

## **Acknowledgments** 

This research was supported by the National Key Research and Development Program of China (No. 2023YFF0904900), the National Natural Science Foundation of China (No. 62272409), Guangdong OPPO Mobile Telecommunications Corp., Ltd., and ACE Studio. 

## **References** 

Bao, H.; Huang, S.; Wei, F.; Cui, L.; Wu, Y.; Tan, C.; Piao, S.; and Zhou, M. 2019. Neural melody composition from lyrics. In _CCF International Conference on Natural Language Processing and Chinese Computing_ , 499–511. Springer. 

Berndt, D. J.; and Clifford, J. 1994. Using dynamic time warping to find patterns in time series. In _Proceedings of the 3rd international conference on knowledge discovery and data mining_ , 359–370. 

Devlin, J.; Chang, M.-W.; Lee, K.; and Toutanova, K. 2019. Bert: Pre-training of deep bidirectional transformers for language understanding. In _Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers)_ , 4171–4186. Association for Computational Linguistics. 

Ding, S.; Liu, Z.; Dong, X.; Zhang, P.; Qian, R.; He, C.; Lin, D.; and Wang, J. 2024. Songcomposer: A large language model for lyric and melody composition in song generation. _arXiv preprint arXiv:2402.17645_ . 

Dong, L.; Yang, N.; Wang, W.; Wei, F.; Liu, X.; Wang, Y.; Gao, J.; Zhou, M.; and Hon, H.-W. 2019. Unified language 

model pre-training for natural language understanding and generation. _Advances in neural information processing systems_ , 32. 

Du, Z.; Qian, Y.; Liu, X.; Ding, M.; Qiu, J.; Yang, Z.; and Tang, J. 2022. Glm: General language model pretraining with autoregressive blank infilling. In _Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , 320–335. Association for Computational Linguistics. 

Eitan, Z. 2016. _Highpoints: A study of melodic peaks_ . University of Pennsylvania Press. 

Ens, J.; and Pasquier, P. 2020. Mmm: Exploring conditional multi-track music generation with the transformer. _arXiv preprint arXiv:2008.06048_ . 

Joshi, M.; Chen, D.; Liu, Y.; Weld, D. S.; Zettlemoyer, L.; and Levy, O. 2020. Spanbert: Improving pre-training by representing and predicting spans. _Transactions of the association for computational linguistics_ , 8: 64–77. 

Ju, Z.; Lu, P.; Tan, X.; Wang, R.; Zhang, C.; Wu, S.; Zhang, K.; Li, X.; Qin, T.; and Liu, T.-Y. 2022. TeleMelody: Lyricto-Melody Generation with a Template-Based Two-Stage Method. In _Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing_ , 5426–5437. Association for Computational Linguistics. 

Keskar, N. S.; McCann, B.; Varshney, L. R.; Xiong, C.; and Socher, R. 2019. Ctrl: A conditional transformer language model for controllable generation. _arXiv preprint arXiv:1909.05858_ . 

Ladefoged, P.; Draper, M. H.; and Whitteridge, D. 1958. Syllables and stress. _Le Maˆıtre Phon´etique_ , 36: 1–14. Lee, H.-P.; Fang, J.-S.; and Ma, W.-Y. 2019. iComposer: An automatic songwriting system for Chinese popular music. In _Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics (Demonstrations)_ , 84–88. 

Lv, A.; Tan, X.; Qin, T.; Liu, T.-Y.; and Yan, R. 2022. Recreation of creations: A new paradigm for lyric-to-melody generation. _arXiv preprint arXiv:2208.05697_ . 

Nichols, E.; Morris, D.; Basu, S.; and Raphael, C. 2009. Relationships between lyrics and melody in popular music. In _ISMIR 2009-Proceedings of the 11th International Society for Music Information Retrieval Conference_ , 471–476. 

Radford, A.; Narasimhan, K.; Salimans, T.; Sutskever, I.; et al. 2018. Improving language understanding by generative pre-training. 

Radford, A.; Wu, J.; Child, R.; Luan, D.; Amodei, D.; Sutskever, I.; et al. 2019. Language models are unsupervised multitask learners. _OpenAI blog_ , 1(8): 9. 

Raffel, C.; Shazeer, N.; Roberts, A.; Lee, K.; Narang, S.; Matena, M.; Zhou, Y.; Li, W.; and Liu, P. J. 2020. Exploring the limits of transfer learning with a unified text-to-text transformer. _Journal of machine learning research_ , 21(140): 1–67. 

Ren, Y.; He, J.; Tan, X.; Qin, T.; Zhao, Z.; and Liu, T.-Y. 2020. Popmag: Pop music accompaniment generation. In _Proceedings of the 28th ACM international conference on multimedia_ , 1198–1206. 

Sheng, Z.; Song, K.; Tan, X.; Ren, Y.; Ye, W.; Zhang, S.; and Qin, T. 2021. SongMASS: Automatic Song Writing with Pre-training and Alignment Constraint. In _Proceedings of the AAAI Conference on Artificial Intelligence_ , volume 35, 13798–13805. 

Song, K.; Tan, X.; Qin, T.; Lu, J.; and Liu, T.-Y. 2019. Mass: Masked sequence to sequence pre-training for language generation. _arXiv preprint arXiv:1905.02450_ . 

Sun, Y.; Wang, S.; Feng, S.; Ding, S.; Pang, C.; Shang, J.; Liu, J.; Chen, X.; Zhao, Y.; Lu, Y.; et al. 2021. Ernie 3.0: Large-scale knowledge enhanced pre-training for language understanding and generation. _arXiv preprint arXiv:2107.02137_ . 

Touvron, H.; Martin, L.; Stone, K.; Albert, P.; Almahairi, A.; Babaei, Y.; Bashlykov, N.; Batra, S.; Bhargava, P.; Bhosale, S.; et al. 2023. Llama 2: Open foundation and fine-tuned chat models. _arXiv preprint arXiv:2307.09288_ . 

Vaswani, A.; Shazeer, N.; Parmar, N.; Uszkoreit, J.; Jones, L.; Gomez, A. N.; Kaiser, Ł.; and Polosukhin, I. 2017. Attention is all you need. _Advances in neural information processing systems_ , 30. 

Wang, Z.; Liu, H.; Yu, J.; Zhang, T.; Liu, Y.; and Zhang, K. 2024. MuDiT & MuSiT: Alignment with Colloquial Expression in Description-to-Song Generation. _arXiv preprint arXiv:2407.03188_ . 

Wang, Z.; and Xia, G. 2021. MuseBERT: Pre-training Music Representation for Music Understanding and Controllable Generation. In _ISMIR_ , 722–729. 

Watanabe, K.; Matsubayashi, Y.; Fukayama, S.; Goto, M.; Inui, K.; and Nakano, T. 2018. A melody-conditioned lyrics language model. In _Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long Papers)_ , 163–172. 

Wu, X.; Huang, Z.; Zhang, K.; Yu, J.; Tan, X.; Zhang, T.; Wang, Z.; and Sun, L. 2023. MelodyGLM: Multi-task Pretraining for Symbolic Melody Generation. _arXiv preprint arXiv:2309.10738_ . 

Xiao, D.; Li, Y.-K.; Zhang, H.; Sun, Y.; Tian, H.; Wu, H.; and Wang, H. 2021. Ernie-gram: Pre-training with explicitly n-gram masked language modeling for natural language understanding. In _Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies_ , 1702– 1715. Association for Computational Linguistics. 

Yang, L.-C.; and Lerch, A. 2020. On the evaluation of generative models in music. _Neural Computing and Applications_ , 32(9): 4773–4784. 

Yu, J.; Wu, S.; Lu, G.; Li, Z.; Zhou, L.; and Zhang, K. 2024. Suno: potential, prospects, and trends. _Frontiers of Information Technology & Electronic Engineering_ , 1–6. 

Yu, Y.; Srivastava, A.; and Canales, S. 2021. Conditional lstm-gan for melody generation from lyrics. _ACM Transactions on Multimedia Computing, Communications, and Applications (TOMM)_ , 17(1): 1–20. 

Zeng, M.; Tan, X.; Wang, R.; Ju, Z.; Qin, T.; and Liu, T.-Y. 2021. Musicbert: Symbolic music understanding with largescale pre-training. 791–800. 

Zhang, C.; Chang, L.; Wu, S.; Tan, X.; Qin, T.; Liu, T.-Y.; and Zhang, K. 2022. Relyme: Improving lyric-to-melody generation by incorporating lyric-melody relationships. In _Proceedings of the 30th ACM International Conference on Multimedia_ , 1047–1056. 

Zhang, K.; Wu, X.; Zhang, T.; Huang, Z.; Tan, X.; Liang, Q.; Wu, S.; and Sun, L. 2023. WuYun: exploring hierarchical skeleton-guided melody generation using knowledgeenhanced deep learning. _arXiv preprint arXiv:2301.04488_ . Zheng, E.; Moh, M.; and Moh, T.-S. 2017. Music genre classification: A n-gram based musicological approach. In _2017 IEEE 7th International Advance Computing Conference (IACC)_ , 671–677. IEEE.
