---
title: "CSL-L2M: Controllable Song-Level Lyric-to-Melody Generation Based on Conditional Transformer with Fine-Grained Lyric and Musical Controls"
authors: "Li Chai, Donglin Wang"
year: 2025
venue: "AAAI 2025"
source_url: "https://arxiv.org/abs/2412.09887"
pdf_url: "https://arxiv.org/pdf/2412.09887.pdf"
code_url: "https://github.com/LiChaiUSTC/CSL-L2M"
relevance_note: >
  CSL-L2M combines aligned REMI, syllable and sentence controls, POS and tone embeddings, semantic lyrics, and musical attributes. Its fine-grained control channels provide a concrete template for adding Korean mode and vocal-technique labels. The REMI-Aligned output can be post-processed into note duration, pitch, and lyric fields for DiffSinger.
---

# **CSL-L2M: Controllable Song-Level Lyric-to-Melody Generation Based on Conditional Transformer with Fine-Grained Lyric and Musical Controls** 

## **Li Chai, Donglin Wang**<sup>*</sup> 

Westlake University _{_ chaili, wangdonglin _}_ @westlake.edu.cn 

#### **Abstract** 

Lyric-to-melody generation is a highly challenging task in the field of AI music generation. Due to the difficulty of learning strict yet weak correlations between lyrics and melodies, previous methods have suffered from weak controllability, lowquality and poorly structured generation. To address these challenges, we propose CSL-L2M, a controllable song-level lyric-to-melody generation method based on an in-attention Transformer decoder with fine-grained lyric and musical controls, which is able to generate full-song melodies matched with the given lyrics and user-specified musical attributes. Specifically, we first introduce REMI-Aligned, a novel music representation that incorporates strict syllable- and sentencelevel alignments between lyrics and melodies, facilitating precise alignment modeling. Subsequently, sentence-level semantic lyric embeddings independently extracted from a sentence-wise Transformer encoder are combined with wordlevel part-of-speech embeddings and syllable-level tone embeddings as fine-grained controls to enhance the controllability of lyrics over melody generation. Then we introduce human-labeled musical tags, sentence-level statistical musical attributes, and learned musical features extracted from a pre-trained VQ-VAE as coarse-grained, fine-grained and high-fidelity controls, respectively, to the generation process, thereby enabling user control over melody generation. Finally, an in-attention Transformer decoder technique is leveraged to exert fine-grained control over the full-song melody generation with the aforementioned lyric and musical conditions. Experimental results demonstrate that our proposed CSL-L2M outperforms the state-of-the-art models, generating melodies with higher quality, better controllability and enhanced structure. 

**Demos** — https://lichaiustc.github.io/CSL-L2M/ **Code** — https://github.com/LiChaiUSTC/CSL-L2M 

## **Introduction** 

Deep learning techniques have been increasingly applied to various music generation tasks (Duan, Yu, and Oyama 2024; Hahn et al. 2023; Yu, Srivastava, and Canales 2021; Tian et al. 2023). Lyric-to-melody generation, one of the most essential and common tasks in songwriting, has attracted 

*Corresponding author. Copyright © 2025, Association for the Advancement of Artificial Intelligence (www.aaai.org). All rights reserved. 

growing interest from both academia and industry. A highquality lyric-to-melody generation is required to generate melodies not only following good musical patterns but also aligning with the given lyrics. Due to the scarcity of paired lyric-melody data with alignment information and the difficulty of learning the strict but weak correlations between lyrics and melodies, this task remains under-explored. 

Many deep learning methods have been explored for lyric-to-melody generation. A sequence-to-sequence based melody composition model is proposed in (Bao et al. 2019) , which is the first work to use an end-to-end network model to generate melodies from lyrics. Subsequently, Yu (Yu, Srivastava, and Canales 2021) proposes a conditional LSTMGAN generative model for melody generation from lyrics. In (Srivastava et al. 2022), a novel architecture, three branch conditional LSTM-GAN is proposed to further improve generation quality. However, the direct mapping from lyrics to melodies is difficult to learn because they are weakly correlated (e.g., a melody can correspond to many different lyrics and vise versa.). Accordingly, these end-to-end generation methods suffer from low generation quality due to the limited available parallel lyric-melody data. To this end, an unsupervised method is proposed in (Sheng et al. 2021), which performs self-supervised masked sequence to sequence pretraining on large amount of unpaired lyric and melody data. In addition, a two-stage generation method with music template is proposed in (Ju et al. 2021), which is data efficient and addresses the issues of limited paired data to some extent. With the tremendous success of large language models (LLMs) (Touvron et al. 2023), more recently, the work in (Ding et al. 2024) attempts to leverage the capability of LLMs to model the lyric-melody relationship. 

Currently, the lyric-to-melody generation methods including those mentioned above focus on generating short melodies from lyrics typically consisting of one sentence or a few sentences, where a full-song melody is usually composed by simply concatenating these sentence-level melodies resulting in incoherent musical structure without both repetition patterns and distinguishable verse-chorus structure. In addition, controllability is a crucial aspect of the lyric-to-melody generation task, which allows users to interact with the generation process to create their expected melodies. Nevertheless, only a few lyric-to-melody works have explored the controllability. In (Ju et al. 2021), the gen- 

erated melodies can be controlled by adjusting the musical elements in music templates including tonality and chord progression. A reference style embedding technique is proposed in (Zhang, Yu, and Takasu 2023) to achieve the control over the style of generated melodies. The research of (Duan et al. 2022) enables users to interact with the generation process and recreate music by selecting from recommended musical attributes. However, these works only provide a few coarse-grained musical attribute controls. One more thing, since one syllable may correspond to one or more notes, the alignment between the given lyrics and corresponding melodies could be “one-to-one ”or “one-tomany ”. Most of previous methods only consider the “oneto-one ”alignment, which introduces bias into the melody composition. 

To address the aforementioned issues, we propose a controllable song-level lyric-to-melody generation method called CSL-L2M, which is capable of generating melodies aligning with lyrics and user-specified musical attributes at the full-song level. Specifically, we first introduce a novel music representation called REMI-Aligned. This representation incorporates strict syllable- and sentence-level lyricmelody alignments, which makes both exact and “one-tomany ”alignment learning feasible. Inspired by (Wu and Yang 2023), which equips conditional Transformer with the capability to model long sequences under fine-grained timevarying conditions through in-attention, we integrate the in-attention technique into our CSL-L2M model. Multiple multi-granularity lyric controls (including sentence-level semantic embeddings, word-level part-of-speech (POS) embeddings, and syllable-level tone embeddings) and musical controls (including coarse-level human-labeled musical tags, sentence-level statistical musical attributes, and learned high-fidelity musical features (von R¨utte et al. 2023) from a pre-trained Vector Quantized-Variational AutoEncoder (VQ-VAE)) are extracted and fed into the conditional Transformer decoder through in-attention to realize tight fine-grained control of lyrics and musical attributes over melody generation process. This enables the generation of high-quality melodies from lyrics, precisely tailored to the user’s desired musical style. Moreover, the musical controls not only enable user-controllable generation but also provide the model with additional musical information that is beneficial for melody modeling. Experiments conducted on our 10,170 Chinese pop songs demonstrate that CSL-L2M could generate melodies that are both well-matched with the lyrics and consistent with the user-specified musical attributes. Compared to the state-of-the-art lyric-to-melody generation methods, CSL-L2M generates melodies with higher quality, better controllability and enhanced structure. 

## **Related Work** 

**Lyric-to-Melody Generation** The development of lyricto-melody generation has evolved from traditional rulebased (Nichols 2009; Monteith, Martinez, and Ventura 2012) and statistical methods (Long, Wong, and Sze 2013) to deep learning methods. The traditional methods usually rely on specific hand-designed musical rules and suffer from low generation quality. Currently, the end-to-end deep gen- 

erative models are the mainstream methods but they suffer from several challenges: 1) weak correlations between lyrics and melodies are difficult to capture by the network models, where much paired training data with alignment information is required; 2) strict alignment between each syllable in the given lyric and note in the corresponding melody is required, which needs additional alignment modeling. As for the first challenge, limited available paired lyric-melody data affects generation quality. The end-to-end models which directly learn the mapping from lyrics to melodies with the limited paired data often lead to poor generation quality. To this end, SongMASS (Sheng et al. 2021) improves the generation performance of end-to-end models by leveraging selfsupervised pre-training on much unpaired lyric and melody data. Furthermore, TeleMelody (Ju et al. 2021), a two-stage generation pipeline based on musical templates, is proposed to enhance data efficiency and further improve generation performance. In addition, ReLyMe (Zhang et al. 2022) introduces several principles of lyric-melody relationships from music theory into the decoding process, enhancing the harmony between lyrics and melodies. However, these methods fail to exploit melody-related lyric information and additional musical information for tightly controlling over the melody generation. Consequently, they are unable to adequately capture the intricate relationships between lyrics and melodies, resulting in limited generation quality. Moreover, few of them generate melodies at the full-song level, causing poor musical structure. As for the second challenge, most existing works either focus solely on the “one-to-one ”lyricmelody alignment or do not ensure precise alignment, which can easily degrade generation quality. 

**Controllable Music Generation** Controllability in music generation aims to provide user control over the process in a desired direction (Briot and Pachet 2020). According to the levels of controllability, it can be divided into global/coarsegrained control and fine-grained control. The former refers to the fact that generation process is guided by time-invariant controls. Instead, the later refers to the fact that the generation process is guided by time-varying controls, which can provide more flexible and precise control, especially in the generation of long sequences. Controllable music generation has attracted increasing research interest. In (Dong et al. 2018; Yang, Chou, and Yang 2017; Neves, Fornari, and Florindo 2022), global conditions are injected into the training procedure of generative adversarial networks. Some works (Payne 2019; Sarmento et al. 2023) achieve global control through conditional Transformer models with prompt-based control tokens. Many methods based on VAE enable users to exert global control by manipulating latent conditioning vectors (Brunner et al. 2018; Roberts et al. 2018; Tan and Herremans 2020). Transformer autoencoders are used in (Choi et al. 2020) to realize improved control by learning global performance representations. However, these global controls often become less effective during long sequence generation, as the model may forget or weaken the global conditions over time. In contrast, MuseMorphose (Wu and Yang 2023) and FIGARO (von R¨utte et al. 2023) introduce fine-grained control, where the for- 

mer is realized through one Transformer VAE based on an in-attention conditioning technique and the later is achieved through description-to-sequence learning. Existing research on lyric-to-melody generation rarely pays attention to controllability. Only a few works have explored this area and do not offer fine-grained and flexible control. In this paper, we delve into the controllability of lyric-to-melody generation. 

## **Methodology** 

To overcome the difficulty of learning strict yet weak correlations between lyrics and melodies and enable user controls over full-song melody generation, we propose a controllable song-level lyric-to-melody generation method called CSL-L2M, as shown in Figure 2. This method is capable of generating full-song melodies that match the given lyrics and adhere to user-specified musical attributes. We achieve this by employing the in-attention technique, as proposed in (Wu and Yang 2023), to tightly control the conditional autoregressive Transformer decoder’s generation process under multiple multi-granularity lyric and musical conditions. 

### **Technical Background** 

The unconditional Transformer decoder’s autoregressive generation process can be formulated as _p_ ( _xt|x<t_ ), where _xt_ is the element of a sequence to predict at timestep _t_ , and _x<t_ represents all previously generated elements of the sequence. If a global condition vector **_c_** is offered to the model, the modeling could be formulated as _p_ ( _xt|x<t,_ **_c_** ). However, the global control tends to lose its effectiveness during long sequence generation. It is needed to incorporate fine-grained control mechanisms. Assuming that the target sequence consists of _N_ segments and each timestep index _t ∈_ [1 _, T_ ] belongs to one of the _N_ sets of indices _I_ 1 _, I_ 2 _, ..., IN_ , where _In ∩ In′_ = ∅ for _n̸_ = _n_<sup>_′_</sup> and<sup>�</sup><sup>_N_</sup> _n_ =1<sup>_In_=[1</sup><sup>_, T_],the</sup> fine-grained control is achieved by providing the generation model with each segment-level condition vector **_c_** _n_ during the corresponding time interval _In_ , formulated as: 



where the time-varying condition vectors **_c_** 1 _,_ **_c_** 2 _, ...,_ **_c_** _N_ provide a high-level blueprint of the sequence to model. This could be helpful for long sequence generation, particularly for full-song music generation. 

There are many ways to condition autoregressive Transformer decoders at fine-grained level, where the in-attention conditioning (Wu and Yang 2023) offers tight control. Specifically, the in-attention method projects the segmentlevel condition vector **_c_** _n_ to the same space as the selfattention hidden stats via 



Then the hidden condition state **_e_** _n_ is added to each hidden state of all the self-attention layers to obtain the input to the subsequent layer, formulated as: 



which serves as a frequent reminder of the segment-level conditions for the Transformer decoder, thereby achieving tight control over the generation process. 



<!-- Start of picture text -->
Sheet music<br>Lyrics：<br>Pinyin:<br>Modified REMI<br>REMI-Aligned<br>Pos0 Pitch75 Dur8 Pos8 Pitch68 Dur4 Pos12 Pitch68 Dur4 Pos16 Pitch71 Dur8 Pos24 Pitch73 Dur4 Pitch75 Dur4 Pos32 Pitch73 Dur16 BAR<br>SEQ BAR Pos0 Pitch75 Dur8 ALIGN Pos8 Pitch68 Dur4 ALIGN Pos12 Pitch68 Dur4 ALIGN Pos16 Pitch71 Dur8 ALIGN Pos24 Pitch73 Dur4 Pitch75 Dur4 ALIGN Pos32 Pitch73 Dur16 ALIGN BAR SEQ<br>BAR Pos28<br>Pos28<br><!-- End of picture text -->

Figure 1: Two representations of the same music piece. 

### **REMI-Aligned Representation** 

To apply neural sequence models to symbolic music generation tasks, it is necessary to first convert a musical piece into a time-ordered sequence of discrete tokens. There are several ways to implement the conversion, leading to different sequence representations of the same music piece. One prevalent music representation is based on revamped MIDIderived events (REMI) (Huang and Yang 2020). In REMI, a musical piece is represented as a time-ordered sequence of event tokens including bar, position, pitch, duration, velocity, tempo and chord. 

To precisely model the strict alignments between lyrics and melodies, we propose incorporating both sentence-level and syllable-level alignments into the music representation to enable explicit learning. Accordingly, we extend REMI to form a REMI-Aligned music representation by adding these alignments, while discarding tempo, chord and note velocity tokens given the fixed tempo in our dataset, irrelevance of note velocity to our task, and potential issues with chord accuracy. Furthermore, since 64th notes are the shortest notes in our dataset, we improve the temporal resolution of note position from 4 to 16 sub-beats per quarter note, enabling precise quantization of each note in our fixed 4/4 time signature dataset. Examples of a music sequence encoded in modified REMI and REMI-Aligned are shown in Figure 1. 

### **Model Architecture** 

Figure 2 illustrates the architecture of our proposed CSLL2M, consisting of a sentence-wise bidirectional Transformer encoder and an autoregressive Transformer decoder equipped with the capability to model full-song melodies under both lyric and musical multi-granularity controls. 

**Lyric Controls** In CSL-L2M, we fully utilize the lyric information related to melodies in training, which improves the model capability to capture the correlations between lyrics and melodies. Specifically, we extract syllablelevel tone embeddings, word-level POS embeddings, and sentence-level semantic embeddings serving as time-varying conditions at different granularities to exert fine-grained controls over the Transformer decoder’s generation via the in-attention technique. 

_1) Tone:_ Tone<sup>1</sup> , in tonal languages, refers to the pitch variations that help distinguish words with the same spelling but different meanings, playing a crucial role in minimizing semantic ambiguities. Around 60% of languages have tone. 

1https://en.wikipedia.org/wiki/Tone 



<!-- Start of picture text -->
Tone Extraction Embedding<br>Syllable-level tone embeddings<br>POS Tagging Embedding ➕<br>Word-level POS embeddings Multi-granularity<br>lyric controls<br>Transformer Encoder<br>Snt  1 (operating on each sentence) Transformer Decoder<br>Lyrics Snt  2 Snt N bidirectional Sentence-level  In-attention (operating on full song)<br>Full-song lyrics Sentence splitting semantic embeddings autoregressive<br>Global Human-labeled Attribute Extraction  Embedding Multi-granularity<br>musical controls<br>Attribute Extraction Statistical Quantization Embedding<br>Pre-trained VQ-VAE<br>(operating on each sentence-level melody)<br>Full-song melody Sentence-level splitting Learned high-fidelity features<br>Concatenation<br><!-- End of picture text -->

Figure 2: Architecture of CSL-L2M. 

In contrast to English, Chinese is a tonal language containing four main tones and one light tone in its characters. The pitch flow of a melody in Chinese songs is usually closely related to the tones of the corresponding lyrics. Accordingly, we incorporate the tone information into our model training to help learn pitch flow of the generated melodies to match with the given lyrics. The _s_<sup>_th_</sup> syllable-level tone attribute _c_<sup>tone</sup> _s_ of each song is converted to an embedding vector **_c_**<sup>tone</sup> _s_ = **Emb**<sup>tone</sup> ( _c_<sup>tone</sup> _s_ ), before being fed into the decoder as a syllable-varying condition. 

_2) POS:_ POS contains potential information of prosodic boundaries between words, which is helpful for enhancing rhythms and structures of generated melodies. Consequently, the POS information is utilized for our model training. Specifically, we first perform POS tagging on the given lyrics by Jieba<sup>2</sup> , an open-source tool that supports 56 tags commonly used in Chinese. Then the _p_<sup>_th_</sup> word-level POS attribute _c_<sup>POS</sup> _p_ of each song is transformed into an embedding vector **_c_**<sup>POS</sup> _p_ = **Emb**<sup>POS</sup> ( _c_<sup>POS</sup> _p_ ), before being fed into the decoder as a word-varying condition. 

_3) Semantic Embeddings:_ Since most previous works divide the input lyrics into sentences and then compose each piece of melody from the sentences one by one, we set the granularity of lyric text conditions to a sentence. We employ a bidirectional Transformer encoder (Vaswani et al. 2017) to learn to extract sentence-level latent semantic embeddings of the given lyrics, which is jointly trained with the Transformer decoder using the negative log-likelihood (NLL) training objective. More concretely, the input lyrics of each song are divided into sentences, formulated as _I_ = _{I_ 1 _, I_ 2 _, ..., IN }_ , where _In_ is the _n_<sup>_th_</sup> sentence of the lyrics. Then the Transformer encoder encodes these sentences in parallel. We treat the encoder’s attention output at the first timestep (corresponding to the SEQ token of the sentence sequence tokens), i.e., **_h_**<sup>_L_</sup> _n,_<sup>**Enc**</sup> 1<sup>,asthecontextualizedrepre-</sup> sentation of the sequence. Finally, it is performed an affine transformation via a learnable weight _W_ to obtain the semantic embedding. These operations can be summarized as 

follows: 



where **_z_** _n_<sup>sem</sup> is the semantic embedding for the _n_<sup>_th_</sup> sentence. **Musical Controls** To enable user control over the melody generation, we introduce human-labeled musical tags, sentence-level statistical musical attributes, and learned latent musical representations extracted from a pre-trained VQ-VAE serving as coarse-grained, fine-grained and highfidelity controls, respectively, to the generation process. 

_1) Human-Labeled Musical Tags:_ We offer a high-quality, precisely annotated parallel lyric-melody dataset with alignment information consisting of 10,170 Chinese pop songs with time signature 4/4. Moreover, tags of key<sup>3</sup> , emotion, and structure<sup>4</sup> of each song are meticulously annotated, encompassing 24<sup>5</sup> , 3<sup>6</sup> , and 5<sup>7</sup> distinct categories respectively. The three types of musical tags serving as coarsegrained conditions are introduced into the decoder to realize human-interpretable control over the melody generation. Specifically, key is highly correlated with pitch distribution of the entire melody. The key of each song _c_<sup>key</sup> is transformed into an embedding vector by an embedding layer, i.e., **_c_**<sup>key</sup> = **Emb**<sup>key</sup> ( _c_<sup>key</sup> ) and then fed into the decoder as a global condition. Similarly, the emotion of each song _c_<sup>emot</sup> is transformed into an embedding vector **_c_**<sup>emot</sup> = **Emb**<sup>emot</sup> ( _c_<sup>emot</sup> ) and then fed into the decoder as a global condition. The verse-chorus form, serving as the cornerstone of pop songs, comprises two core sections—a verse and a chorus—that typically contrast melodically, rhythmically, harmonically and dynamically. We convert the _u_<sup>_th_</sup> structure-level attribute of each song into an embedding vector **_c_**<sup>struc</sup> _u_ = **Emb**<sup>struc</sup> ( _c_<sup>struc</sup> _u_ ), and then fed it into the decoder as a structure-varying condition. 

> 3https://en.wikipedia.org/wiki/Key ~~(~~ music) 

> 4https://en.wikipedia.org/wiki/Song ~~s~~ tructure 

> 512 major keys: C, D _♭_ , D, E _♭_ , E, F, F _♯_ , G, A _♭_ , A, B _♭_ , B; 

> 12 minor keys: c, c _♯_ , d, d _♯_ , e, f, f _♯_ , g, g _♯_ , a, b _♭_ , b. 

> 63 emotions: Neutral, Positive, Negative. 

> 75 structure sections: Verse, Chorus, Insertion, Bridge, Outro. 

2https://github.com/fxsjy/jieba 

_2) Statistical Musical Attributes:_ To enable fine-grained user controls over melody generation and help the model better learn correlations between lyrics and melodies, we introduce sentence-level statistical musical attributes. Their granularity is set to a sentence instead of a bar to maintain consistency with the semantic lyric embedding control granularity. We utilize 12 types of statistical musical attributes: pitch mean (PM), pitch variance (PV), pitch range (PR), direction of melodic motion (DMM), amount of arpeggiation (AA), chromatic motion (CM), duration mean (DM), duration variance (DV), duration range (DR), prevalence of most common note duration (MCD), note density (ND), fraction of syllables in lyrics to notes in the corresponding melodies (Align) 8. They are calculated for each sentence-level melody sequence. We first quantize these attributes into _K_ classes with approximately equal sample sizes, where _K_ = 64 in our work. Then the _n_<sup>_th_</sup> sentence-level attributes of the 12 statistical musical attributes for each song are converted into embedding vectors **_c_**<sup>PM</sup> _n_<sup>,</sup><sup>**_c_**</sup> _n_<sup>PV,</sup><sup>**_c_**</sup> _n_<sup>PR,</sup><sup>**_c_**</sup> _n_<sup>DMM</sup> , **_c_**<sup>AA</sup> _n_<sup>,</sup><sup>**_c_**CM</sup> _n_<sup>,</sup><sup>**_c_**DM</sup> _n_<sup>,</sup><sup>**_c_**DV</sup> _n_<sup>,</sup><sup>**_c_**DR</sup> _n_<sup>,</sup><sup>**_c_**MCD</sup> _n_ , **_c_**<sup>ND</sup> _n_<sup>,</sup><sup>**_c_**</sup> _n_<sup>Align</sup> , respectively and fed into the decoder. These controls can be grouped into four categories, i.e., pitch-related controls (pitch Ctls=Concat( **_c_**<sup>PM</sup> ; **_c_**<sup>PV</sup> ; **_c_**<sup>PR</sup> ; **_c_**<sup>DMM</sup> ; **_c_**<sup>AA</sup> ; **_c_**<sup>CM</sup> )), durationrelated controls (Dur Ctls=Concat( **_c_**<sup>DM</sup> ; **_c_**<sup>DV</sup> ; **_c_**<sup>DR</sup> ; **_c_**<sup>MCD</sup> )), rhythm-related controls ( **_c_**<sup>ND</sup> ), and note-number-related controls ( **_c_**<sup>Align</sup> ). 

_3) Learned Musical Features:_ Inspired by (von R¨utte et al. 2023), we introduce learned musical features extracted from the latent space of a pre-trained VQ-VAE model to provide high-fidelity information to the decoder. This helps to alleviate non-injectivity problem in the lyric-to-melody generation task. The VQ-VAE model consists of a Transformer encoder, a Transformer decoder, and a vector quantization. For training, first, the full-song melody of each song is split into sentence-level melody sequences _X_ = _{X_ 1 _, X_ 2 _, ..., XN }_ , where _Xn_ is the _n_<sup>_th_</sup> sentence-level melody sequence and tokenized by REMI-Aligned. Then the Transformer encoder maps these sequences to the latent space in parallel. The encoder’s attention output at the first timestep (corresponding to the SEQ token of the sentence-level melody sequence tokens) is considered as contextualized representation of the sequence. Finally, the quantized latent representations are obtained via the vector quantization and then fed into the decoder through in-attention to reconstruct the original fullsong melody. Note that the hyperparameters in the vector quantization, i.e., latent group and codebook sizes, are set to 64 and 2048 respectively in our work. Thus the sentencelevel quantized latent representations **_z_** _n_<sup>learned</sup> extracted from the pre-trained VQ-VAE serving as learned musical features are introduce into our CSL-L2M training to provide highfidelity information. 

**Feeding Multi-Granularity Controls into the Transformer Decoder** Borrowing the in-attention technique from (Wu and Yang 2023), which conditions Transformer decoders with time-varying conditions during long sequence 

> 8Details of these musical attributes are available at https:// lichaiustc.github.io/CSL-L2M/ 



<!-- Start of picture text -->
0.06 0.40<br>0.05 0.35<br>0.30<br>0.04 0.25<br>0.03 0.20<br>0.02 0.15<br>0.10<br>0.01 0.05<br>0.00 40 50 60 70 80 90 0.00 1/161/83/161/4 3/8 1/2 1<br>Note Pitch Note Duration<br>0.8 0.040<br>0.7 0.035<br>0.6 0.030<br>0.5 0.025<br>0.4 0.020<br>0.3 0.015<br>0.2 0.010<br>0.1 0.005<br>0.00 1 2 Notes Per Character3 4 5 6 7 8 0.00040 60 80 100 BPM120 140 160 180<br>Probability Probability<br>Probability Probability<br><!-- End of picture text -->

Figure 3: Distributions of music attributes in our paired lyric-melody dataset. 

generation, we feed aforementioned multi-granularity controls into our Transformer decoder to achieve firm control over the full-song melody generation. Specifically, the wordlevel POS embeddings and sentence-level semantic embeddings are expanded to the syllable level by replication. Then they are added to the tone embeddings to get the syllablelevel lyric-related controls **_c_** _s_<sup>lyric</sup> = **_c_**<sup>tone</sup> _s_ + **_c_**<sup>POS</sup> _s_ + **_z_** _s_<sup>sem</sup> . Next, aforementioned multi-granularity musical controls are expanded to the syllable level by replication according to the alignment information between lyrics and melodies. Finally, these syllable-level lyric and musical controls are fed into the decoder through in-attention after concatenation, i.e., **_c_** _s_ = concat([ **_c_**<sup>lyric</sup> _s_ ; **_c_**<sup>key</sup> _s_<sup>;</sup><sup>**_c_**</sup> _s_<sup>emot</sup> ; **_c_**<sup>struc</sup> _s_ ; **_c_**<sup>PM</sup> _s_<sup>;</sup><sup>**_c_**</sup> _s_<sup>PV;</sup><sup>**_c_**</sup> _s_<sup>PR;</sup><sup>**_c_**</sup> _s_<sup>DMM</sup> ; **_c_**<sup>AA</sup> _s_<sup>;</sup><sup>**_c_**</sup> _s_<sup>CM;</sup><sup>**_c_**</sup> _s_<sup>DM</sup> ; **_c_**<sup>DV</sup> _s_<sup>;</sup><sup>**_c_**</sup> _s_<sup>DR;</sup><sup>**_c_**</sup> _s_<sup>MCD</sup> ; **_c_**<sup>ND</sup> _s_<sup>;</sup><sup>**_c_**</sup> _s_<sup>Align</sup> ; **_z_** _s_<sup>learned</sup> ]) _,_ **_y_** _t_ = **Dec** ( _x<t_ ; **_c_** _s_ ) _._ 



## **Experiments** 

### **Experimental Settings** 

**Dataset** The collection of paired lyric-melody data is difficult due to the need for precise synchronization between lyrics and melodies as shown in the sheet music in Figure 1, which requires detailed annotation and specific expertise. Currently, available paired lyric-melody dataset with alignment information is limited and of insufficient quality. To this end, we offer a high-quality, precisely annotated parallel lyric-melody dataset, encompassing 10,170 Chinese pop songs with time signature 4/4. Moreover, musical tags for each song including key, lyric emotion, song structure, and beats per minute (BPM) are precisely annotated. We perform some statistics on this dataset shown in Figure 3. The following observations are made: 1) the most pitch/MIDI numbers fall within the range of 50 to 80; 2) in contrast to melodies in the English dataset (Yu, Srivastava, and Canales 2021), the melodies in our Chinese dataset feature a predominance of short musical notes, specifically 8th and 16th notes; 3) more than 80% of characters/syllables correspond to a single musical note (i.e. “one-to-one ”alignment), and nearly 20% of characters correspond to two or more notes (i.e. “one-tomany ”alignment); 4) the BPM of most songs falls within 

|Model||Objective||||Subjective|||
|---|---|---|---|---|---|---|---|---|
||PD(%)_↑_|DD(%)_↑_|MD_↓_|Harmony_↑_|Rhythm_↑_|Structure_↑_|Emotion_↑_|Quality_↑_|
|SongComposer (Ding et al. 2024)|33.37|44.98|3.12|2.32|2.56|2.33|2.51|2.47|
|<br>TeleMelody (Ju et al. 2021)|40.02|49.82|2.93|2.71|2.90|2.45|2.42|2.72|
|CSL-L2M|86.35|93.50|1.27|3.74|4.03|4.20|3.86|3.94|



Table 1: Objective and subjective evaluation results of our CSL-L2M and compared models. 

the range of 60 to 120. The 10,170 Chinese pop songs are split into the training, validation, and test sets in an 9:0.5:0.5 ratio for our experiments. 

**Implementation Details** Both the encoder and decoder of our CSL-L2M and VQ-VAE models consist of 12 selfattention layers with 8 self-attention heads, 512 hidden size and 2048 feed-forward dimension. The dimension of each lyric attribute embedding as well as learned musical feature is 128. And the dimension of each human-annotated and statistical musical attribute embedding is 32. The models are trained with Adam optimizer and teacher forcing. We use linear warm-up to increase the learning rate to 10<sup>_−_4</sup> in the first 200 steps, followed by a 150k-step cosine decay down to 5 _×_ 10<sup>_−_6</sup> . The batch size is set to 4. During inference, nucleus sampling (Holtzman et al. 2020) is used to sample from the decoder output distribution at each timestep with a softmax temperature _τ_ = 1 _._ 2 and truncating the distribution at cumulative probability _p_ = 0 _._ 9. 

**Evaluation Metrics** Unlike previous works that evaluate generated melodies from lyrics at the sentence level, we conduct evaluations on full-song melodies. 

_1) Objective Metrics:_ Objective evaluations are conducted on our test set comprising around 500 songs from our 10,170 Chinese pop songs. We focus on assessing the similarity between the generated and the ground-truth melodies. The following objective metrics proposed by (Sheng et al. 2021) are adopted: 1) Pitch Distribution Similarity (PD); 2) Duration Distribution Similarity (DD); 3) Melody Distance (MD). 

_2) Subjective Metrics:_ Subjective evaluations are conducted on 10 songs randomly selected from our test set. We invite 70 participants (including 50 amateurs and 20 professionals) to score the melody properties using a scale from 1 (Poor) to 5 (Perfect). The following subjective metrics are considered: 1) Harmony: Is the melody itself harmonious as well as harmonized with the lyrics ? 2) Rhythm: Does the rhythm sound natural and match the rhythm of the lyrics? 3) Structure: How well does the melody structure match lyric structure? Specifically, whether lyrics with similar rhythm patterns have similar melodies? Does the melody feature a distinguishable verse-chorus structure? Are the transitions between contiguous phrases natural and coherent? 4) Emotion: Does the melody convey a consistent emotion with the lyrics? 5) Quality: What is the overall quality of the melody? 

### **Experimental Results** 

**Main Results** Since learned musical features need to be extracted from existing melodies, unless otherwise specified, our reference to CSL-L2M refers to the version without learned musical controls. The evaluation of the full ver- 

||PD(%)_↑_|DD(%)_↑_|MD_↓_|
|---|---|---|---|
|CSL-L2M|86.35|93.50|1.27|
|+ w/ learned Ctls|97.98|98.62|0.25|
|- w/o Dur Ctls|85.82|86.41|1.37|
|- w/o Dur+pitch Ctls|66.07|85.65|1.78|
|- w/o Dur+pitch+ND+Align Ctls|63.18|63.59|2.03|
|- w/o musical Ctls|49.20|59.13|2.26|



Table 2: Objective evaluation results of our CSL-L2M under different controls. 



<!-- Start of picture text -->
CSL-L2M CSL-L2M<br>1.2 w/ learned Ctls 1.2 w/ learned Ctls<br>w/o Dur Ctls w/o Dur Ctls<br>w/o Dur+pitch Ctls w/o Dur+pitch Ctls<br>1.0 w/o Dur+pitch+ND Ctls 1.0 w/o Dur+pitch+ND Ctls<br>w/o Dur+pitch+ND+Align Ctls w/o Dur+pitch+ND+Align Ctls<br>w/o musical Ctls w/o musical Ctls<br>0.8 w/o all Ctls 0.8 w/o all Ctls<br>0.6 0.6<br>0.4 0.4<br>0.2 0.2<br>0.0 0.0<br>0 2 4 6 8 10 0 2 4 6 8 10<br>Training Epochs Training Epochs<br>Training NLL Validation NLL<br><!-- End of picture text -->

Figure 4: Training dynamics of our CSL-L2M under different controls. 

sion will be conducted later in the context of style transfer and controllable generation. We first compare our CSLL2M with two state-of-the-art models, i.e. TeleMelody (Ju et al. 2021) and SongComposer (Ding et al. 2024). As shown in Table 1, CSL-L2M significantly outperforms advanced models, namely SongComposer and TeleMelody, in both objective and subjective evaluations, demonstrating the effectiveness of CSL-L2M in generating high-quality song-level melodies from lyrics. We further perform ablation study to verify the effectiveness of lyric and musical controls in CSL-L2M. As illustrated in Table 2 and Figure 4, by successively removing duration-related controls, pitch-related controls, note density and alignment controls, and humanannotated musical attribute controls, we observe a continuous performance degradation. This indicates that the musical controls, in addition to enabling user-controlled generation, can help conditional Transformer in modeling melodies because they offer the model more musical information for reference. Besides, the learned musical features include highfidelity information of melodies, which aids in reducing noninjectivity of the generation model. As a result, we find that CSL-L2M equipped with learned musical controls achieves top performance that nearly reaches the ceiling. Moreover, 



Figure 5: Spearman’s rank correlation coefficients between user-specified attribute classes and the attribute raw classes computed from the generated melodies. 

CSL-L2M with only lyric controls exceeds the performance of the two state-of-the-art models. This confirms the effectiveness of our designed fine-grained lyric controls and the lyric-to-melody generation framework based on conditional Transformer with the in-attention conditioning mechanism. 

**Controllability Study** Given that our statistical musical controls are ordinal by nature, following (Kawai, Esling, and Harada 2020) and (Wu and Yang 2023), we use the Spearman’s rank correlation coefficient _ρ_ to quantitatively assess the strength of statistical musical attribute control. To simultaneously evaluate the impact on other unrelated attributes when transferring a specific attribute, we calculate Spearman’s rank correlation coefficient matrix between the user-specified attribute classes and attribute raw scores derived from the generated melodies. Results in Figure 5 reveal the strong and independent controllability strengths of CSL-L2M in attribute control. Specifically, for example, _ρ_ PM = 0 _._ 98 denotes a strong and positive correlation between the user-specified attribute class _c_<sup>PM</sup> and the attribute raw class ˆ _c_<sup>PM</sup> computed from the generated melodies, which demonstrates strong controllability of the pitch mean attribute. In contrast, _ρ_ PM _|_ Align = 0 _._ 09 is the correlation coefficient between the user-specified alignment attribute class _c_<sup>Align</sup> and the unrelated attribute class _c_ ˆ<sup>PM</sup> computed from the generated melodies, revealing the independent controllability of attributes in the multi-attribute scenario. 

**Case Study** In Figure 6, we present some generated sheet music given lyrics to demonstrate the advantages of our CSL-L2M in terms of generation quality and controllability<sup>9</sup> . Due to space constraint, only a portion of the full-song melody is provided here. Specifically, Figure 6a shows that the generated melodies not only harmonize with given lyrics 

9More demos are available through https://lichaiustc.github.io/ CSL-L2M/ 



<!-- Start of picture text -->
One-to-many alignment Verse Chorus Repetition 1 Repetition 2<br>(a) High-quality and well-structured generation.<br>(b) Strong controllability.<br>(c) High-fidelity controllability.<br>Pitch Mean<br>Number of Notes<br><!-- End of picture text -->

Figure 6: Case study on generated melodies from CSL-L2M. 

but also exhibit a coherent and distinguishable verse-chorus structure, along with repetition patterns matching lyrics. Besides, it is observed that our model can well model the ”one-to-many” alignment relationship between lyrics and melodies. In Figure 6b, the generate melodies well adhere to user-specified musical attributes. Figure 6c presents highfidelity style transfer results of CSL-L2M equipped with the learned musical features, confirming that the learned features provide high-fidelity melody information to the Transformer decoder. In summary, our proposed CSL-L2M could generate melodies that not only match with the given lyrics but also adhere to user-specified musical attributes. 

## **Conclusion** 

To address weak controllability, low-quality and poorly structured generation issues in the lyric-to-melody generation task, we propose CSL-L2M in this paper towards controllable song-level melody generation conditioning on lyrics and user-specified musical attributes. We first introduce a novel music representation named REMI-Aligned to facilitate precise lyric-melody alignment relationship modeling. Then multiple multi-granularity lyric and musical attribute controls are extracted and fed into the conditional Transformer decoder through in-attention to achieve firm control over the generation process. Experiments demonstrate that our proposed CSL-L2M outperforms the state-ofthe-art models in terms of generation quality and controllability. We believe our contributions will further advance the under-explored field of lyric-to-melody generation. 

## **Acknowledgments** 

This work was supported by the National Science and Technology Innovation 2030 – Major Project (Grant No.2022ZD0208800) and the National Natural Science Foundation of China (Grant No. 62176215). 

## **References** 

Bao, H.; Huang, S.; Wei, F.; Cui, L.; Wu, Y.; Tan, C.; Piao, S.; and Zhou, M. 2019. Neural melody composition from lyrics. In _Natural Language Processing and Chinese Computing: 8th CCF International Conference, NLPCC 2019, Dunhuang, China, October 9–14, 2019, Proceedings, Part I 8_ , 499–511. Springer. 

Briot, J.-P.; and Pachet, F. 2020. Deep learning for music generation: challenges and directions. _Neural Computing and Applications_ , 32(4): 981–993. 

Brunner, G.; Konrad, A.; Wang, Y.; and Wattenhofer, R. 2018. MIDI-VAE: Modeling dynamics and instrumentation of music with applications to style transfer. In _ISMIR_ , 747– 754. 

Choi, K.; Hawthorne, C.; Simon, I.; Dinculescu, M.; and Engel, J. 2020. Encoding musical style with transformer autoencoders. In _International conference on machine learning_ , 1899–1908. PMLR. 

Ding, S.; Liu, Z.; Dong, X.; Zhang, P.; Qian, R.; He, C.; Lin, D.; and Wang, J. 2024. Songcomposer: A large language model for lyric and melody composition in song generation. _arXiv preprint arXiv:2402.17645_ . 

Dong, H.-W.; Hsiao, W.-Y.; Yang, L.-C.; and Yang, Y.-H. 2018. Musegan: Multi-track sequential generative adversarial networks for symbolic music generation and accompaniment. In _Proceedings of the AAAI Conference on Artificial Intelligence_ , volume 32. 

Duan, W.; Yu, Y.; and Oyama, K. 2024. Semantic dependency network for lyrics generation from melody. _Neural Computing and Applications_ , 36(8): 4059–4069. 

Duan, W.; Zhang, Z.; Yu, Y.; and Oyama, K. 2022. Interpretable melody generation from lyrics with discrete-valued adversarial training. In _Proceedings of the 30th ACM international conference on multimedia_ , 6973–6975. 

Hahn, S.; Zhu, R.; Mak, S.; Rudin, C.; and Jiang, Y. 2023. An Interpretable, Flexible, and Interactive Probabilistic Framework for Melody Generation. In _Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining_ , 4089–4099. 

Holtzman, A.; Buys, J.; Du, L.; Forbes, M.; and Choi, Y. 2020. The curious case of neural text degeneration. _The Eighth International Conference on Learning Representations_ . 

Huang, Y.-S.; and Yang, Y.-H. 2020. Pop music transformer: Beat-based modeling and generation of expressive pop piano compositions. In _Proceedings of the 28th ACM international conference on multimedia_ , 1180–1188. 

Ju, Z.; Lu, P.; Tan, X.; Wang, R.; Zhang, C.; Wu, S.; Zhang, K.; Li, X.; Qin, T.; and Liu, T.-Y. 2021. Telemelody: Lyric-to-melody generation with a template-based two-stage method. _arXiv preprint arXiv:2109.09617_ . 

Kawai, L.; Esling, P.; and Harada, T. 2020. Attributes-Aware Deep Music Transformation. In _ISMIR_ , 670–677. 

Long, C.; Wong, R. C.-W.; and Sze, R. K. W. 2013. T-music: A melody composer based on frequent pattern mining. In _2013 IEEE 29th International Conference on Data Engineering (ICDE)_ , 1332–1335. IEEE. 

Monteith, K.; Martinez, T. R.; and Ventura, D. 2012. Automatic Generation of Melodic Accompaniments for Lyrics. In _ICCC_ , 87–94. 

Neves, P.; Fornari, J.; and Florindo, J. 2022. Generating music with sentiment using Transformer-GANs. In _ISMIR_ , 717–725. 

Nichols, E. 2009. Lyric-based rhythm suggestion. In _ICMC_ . Payne, C. 2019. MuseNet. https://openai.com/blog/musenet. Roberts, A.; Engel, J.; Raffel, C.; Hawthorne, C.; and Eck, D. 2018. A hierarchical latent vector model for learning long-term structure in music. In _International conference on machine learning_ , 4364–4373. PMLR. Sarmento, P.; Kumar, A.; Chen, Y.-H.; Carr, C.; Zukowski, Z.; and Barthet, M. 2023. GTR-CTRL: instrument and genre conditioning for guitar-focused music generation with transformers. In _International Conference on Computational Intelligence in Music, Sound, Art and Design (Part of EvoStar)_ , 260–275. Springer. Sheng, Z.; Song, K.; Tan, X.; Ren, Y.; Ye, W.; Zhang, S.; and Qin, T. 2021. Songmass: Automatic song writing with pre-training and alignment constraint. In _Proceedings of the AAAI Conference on Artificial Intelligence_ , volume 35, 13798–13805. 

Srivastava, A.; Duan, W.; Shah, R. R.; Wu, J.; Tang, S.; Li, W.; and Yu, Y. 2022. Melody generation from lyrics using three branch conditional LSTM-GAN. In _International Conference on Multimedia Modeling_ , 569–581. Springer. 

Tan, H. H.; and Herremans, D. 2020. Music FaderNets: Controllable Music Generation Based On High-Level Features via Low-Level Feature Modelling. In _ISMIR_ , 109–116. 

Tian, Y.; Narayan-Chen, A.; Oraby, S.; Cervone, A.; Sigurdsson, G.; Tao, C.; Zhao, W.; Chen, Y.; Chung, T.; Huang, J.; et al. 2023. Unsupervised melody-to-lyric generation. _arXiv preprint arXiv:2305.19228_ . 

Touvron, H.; Martin, L.; Stone, K.; Albert, P.; Almahairi, A.; Babaei, Y.; Bashlykov, N.; Batra, S.; Bhargava, P.; Bhosale, S.; et al. 2023. Llama 2: Open foundation and fine-tuned chat models. _arXiv preprint arXiv:2307.09288_ . 

Vaswani, A.; Shazeer, N.; Parmar, N.; Uszkoreit, J.; Jones, L.; Gomez, A. N.; Kaiser, Ł.; and Polosukhin, I. 2017. Attention is all you need. _Advances in neural information processing systems_ , 30. 

von R¨utte, D.; Biggio, L.; Kilcher, Y.; and Hofmann, T. 2023. FIGARO: Controllable music generation using learned and expert features. In _The Eleventh International Conference on Learning Representations_ . 

Wu, S.-L.; and Yang, Y.-H. 2023. MuseMorphose: Full-song and fine-grained piano music style transfer with one transformer VAE. _IEEE/ACM Transactions on Audio, Speech, and Language Processing_ , 31: 1953–1967. 

Yang, L.-C.; Chou, S.-Y.; and Yang, Y.-H. 2017. MidiNet: A convolutional generative adversarial network for symbolicdomain music generation. In _ISMIR_ , 324–331. 

Yu, Y.; Srivastava, A.; and Canales, S. 2021. Conditional LSTM-GAN for melody generation from lyrics. _ACM Transactions on Multimedia Computing, Communications, and Applications (TOMM)_ , 17(1): 1–20. 

Zhang, C.; Chang, L.; Wu, S.; Tan, X.; Qin, T.; Liu, T.-Y.; and Zhang, K. 2022. Relyme: improving lyric-to-melody generation by incorporating lyric-melody relationships. In _Proceedings of the 30th ACM International Conference on Multimedia_ , 1047–1056. 

Zhang, Z.; Yu, Y.; and Takasu, A. 2023. Controllable lyricsto-melody generation. _Neural Computing and Applications_ , 35(27): 19805–19819.
