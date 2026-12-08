---
title: "SongComposer: A Large Language Model for Lyric and Melody Generation in Song Composition"
authors: "Shuangrui Ding, Zihan Liu, Xiaoyi Dong, Pan Zhang, Rui Qian, Junhao Huang, Conghui He, Dahua Lin, Jiaqi Wang"
year: 2025
venue: "ACL 2025"
source_url: "https://aclanthology.org/2025.acl-long.352/"
pdf_url: "https://aclanthology.org/2025.acl-long.352.pdf"
code_url: null
relevance_note: >
  SongComposer tokenizes lyrics and pitch-duration-rest tuples and supports lyric-to-melody, melody-to-lyric, and song-level tasks. Its motif-to-phrase hierarchy offers a useful architecture for reusable Pansori melodic gestures. A Korean implementation would need a token vocabulary for mode, sigimsae, breath, and melismatic syllable spans.
---

# **SongComposer: A Large Language Model for Lyric and Melody Generation in Song Composition** 

**Shuangrui Ding**<sup>**1***</sup> **, Zihan Liu**<sup>**2,3**</sup><sup>_∗_</sup> **, Xiaoyi Dong**<sup>**1,3**</sup> **, Pan Zhang**<sup>**3**</sup> **, Rui Qian**<sup>**1**</sup> , **Junhao Huang**<sup>**3**</sup> , **Conghui He**<sup>**3**</sup> , **Dahua Lin**<sup>**1,3,4**</sup> , **Jiaqi Wang**<sup>**3**</sup> 1The Chinese University of Hong Kong, 2Beihang University, 

3Shanghai AI Laboratory, 4CPII under InnoHK 

**Correspondence:** wangjiaqi@pjlab.org.cn 

## **Abstract** 

Creating lyrics and melodies for the vocal track in a symbolic format, known as song composition, demands expert musical knowledge of melody, an advanced understanding of lyrics, and precise alignment between them. Despite achievements in sub-tasks such as lyric generation, lyric-to-melody, and melody-to-lyric, etc, a unified model for song composition has not yet been achieved. In this paper, we introduce SongComposer, **a pioneering step towards a unified song composition model that can readily create symbolic lyrics and melodies following instructions.** SongComposer is a music-specialized large language model (LLM) that, for the first time, integrates the capability of simultaneously composing lyrics and melodies into LLMs by leveraging three key innovations: 1) a flexible tuple format for word-level alignment of lyrics and melodies, 2) an extended tokenizer vocabulary for song notes, with scalar initialization based on musical knowledge to capture rhythm, and 3) a multi-stage pipeline that captures musical structure, starting with motif-level melody patterns and progressing to phrase-level structure for improved coherence. Extensive experiments demonstrate that SongComposer outperforms advanced LLMs, including GPT-4, in tasks such as lyric-to-melody generation, melody-tolyric generation, song continuation, and text-tosong creation. We showcase the generated samples on our project page<sup>1</sup> . Moreover, we will release SongCompose, a large-scale dataset for training, containing paired lyrics and melodies in Chinese and English. 

## **1 Introduction** 

Symbolic song composition aims to generate the vocal track of a song as a sequence of symbols representing lyrics and melodies. It is a vital task in 

> *equal contribution 

> 1https://pjlab-songcomposer.github.io/ 

song generation and requires professional knowledge. Recently, this field has become a highly active area of research in both academic and industrial domains. Previous efforts have made significant progress in isolated sub-tasks of song composition such as lyric generation (Zhang et al., 2022c), lyricto-melody (Yu et al., 2021a; Ju et al., 2022; Sheng et al., 2021; Zhang et al., 2022a) or melody-to-lyric generation (Sheng et al., 2021; Ma et al., 2021). However, the absence of a unified framework for generating both lyrics and melodies concurrently while adhering to specific instructions poses a challenge for seamless adaptation, thereby creating a higher hurdle for everyday amateurs. 

The recent surge in large language models (LLMs) has dramatically revolutionized the artificial intelligence landscape, especially in natural language understanding and generation (Brown et al., 2020; Chiang et al., 2023; Wei et al., 2021; Chowdhery et al., 2023; Raffel et al., 2020; Devlin et al., 2018). These models have established new benchmarks for parsing and producing human language, showcasing human-level proficiency in complex language environments. Given that symbolic song representation shares structural similarities with human language, it seems plausible that LLMs could facilitate the creation of symbolic songs. Furthermore, unlike previous non-LLM methods (Sheng et al., 2021; Ju et al., 2022) that handle only specific tasks, LLMs can integrate various sub-tasks of song composition into a single model due to their instruction-following abilities. 

However, enabling LLMs to compose full-length songs that harmonize melody and lyrics is not a trivial task. First, as illustrated in Figure 2(a), symbolic song representation would decompose a song into its lyrics and note attributes (pitch, beat) and form a strict word-level alignment. Therefore, aligning lyric and melody attributes in a unified and efficient manner for LLMs is indispensable yet remains unexplored. Secondly, a song typically 

7108 

_Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pages 7108–7127 July 27 - August 1, 2025 ©2025 Association for Computational Linguistics 



Figure 1: Overview of the song-related instruction-following composition by SongComposer. SongComposer utilizes symbolic song representation to compose melodies tailored to lyrics, craft lyrics to complement melodies, extend existing songs, and generate new songs from textual prompts. 

features a well-organized and hierarchical structure (Dai et al., 2022). For example, a composer usually uses the concept of motif and phrase to enrich the unity of a song. A motif is a recurring musical idea that serves as a fundamental building unit, and a phrase is a broader segment of music that forms a complete thought or expression. As shown in Figure 2(b), a single song may have a clear high-level phrase structure like Verse-Chorus, and across the whole song, there may be repetitive patterns known as motifs. Thus, augmenting LLMs to understand these succinct musical structures is of vital importance and may require explicitly curated knowledge input and design. Last but not least, current symbolic song datasets (Yu et al., 2021b; Wang et al., 2022; Huang et al., 2021) are either limited in quantity or lacking in quality. They often miss precise alignments between melody and lyrics, impeding progress in symbolic song generation. 

To address the aforementioned challenges, we introduce SongComposer, an LLM capable of generating whole-song compositions that harmoniously integrate both melodies and lyrics. To the best of our knowledge, this is the first attempt to generate lyrics and melody simultaneously using LLMs. 

Specifically, we propose a word-level tuple format to construct melody and lyric attributes in a flexible and unified manner, providing an efficient interface for aligning melody and lyrics. Besides, we introduce a scalar initialization method to seamlessly initialize pitch tokens based on the existing vocabulary of LLMs. This method initializes a central pitch first and then sets the remaining note pitches as multiples of the central pitch embed- 

dings. In this way, we explicitly introduce and reinforce the relationship between pitches to LLMs. 

To learn the hierarchical structure of a song, we use a progressive training approach with SongComposer, enabling the model to recognize patterns of motifs and phrases. Initially, we extract highly repetitive melody snippets and treat these as general motifs for motif-level melody training. Subsequently, we insert special tokens to denote phrase concepts when training on the full-length song data, instructing the model to directly identify which parts of the song correspond to verses, choruses, or other phrases. Based on these designs, our model is encouraged to generate structure-aware compositions that exhibit motif-level and phrase-level coherence. 

Regarding the dataset, we have carefully compiled and curated a comprehensive high-quality dataset, SongCompose. This dataset comprises 280K songs with pure lyrics, 20K sets of pure melodies, and 8K paired lyrics and melodies in both Chinese and English. Moreover, it covers not only the pretraining dataset but also the supervised fine-tuning dataset for LLMs. Notably, the paired data feature precise word-level alignment, and this portion has been curated from scratch. We believe this large-scale dataset can serve as a critical resource for training large language models, and we will release it to propel further research in this field. 

We evaluate SongComposer on four song-related tasks, as shown in Figure 1. Extensive experiments demonstrate that SongComposer outperforms advanced GPT-4 and several open-source LLMs both in terms of quality and adherence to the prompt. 

7109 

Moreover, we excel in the traditional model (Sheng et al., 2021; Ju et al., 2022) on specific lyric-tomelody tasks. In addition, we conduct a thorough ablation study to verify the effectiveness of the proposed components. We also include a memorization test (Carlini et al., 2022; Agostinelli et al., 2023) to check for inappropriate copying from the dataset, revealing that SongComposer’s output significantly differs from the original sequences in the pretraining dataset. 

In short, our contributions are as follows: 

- We introduce SongComposer, an LLM capable of generating whole-song singable sheets that include both melodies and lyrics with wellstructured formats following instructions. 

- We propose a novel scalar initialization for note pitches and integrate motif- and phrase-level knowledge to enhance the model’s understanding of pitch attributes and song structure. 

- Extensive experiments show SongComposer outperforms traditional composition models and advanced LLMs like GPT-4 in various songrelated generation tasks. 

## **2 Related Work** 

**Symbolic Song Composition** involves key tasks such as generating song lyrics, composing melodies, and producing lyrics-melody pairs. Lyric generation aims to create meaningful and coherent lyrics using deep learning techniques (Malmi et al., 2016; Zhang et al., 2022c; Xue et al., 2021). Melody generation (Wu et al., 2019; Colombo et al., 2017) focuses on autonomously composing melodies that can stand alone. Lyric-to-melody generation (Yu et al., 2021a; Ju et al., 2022; Sheng et al., 2021; Zhang et al., 2022a) takes it further by generating melodies that align with the given lyrics. The reverse task, melody-to-lyrics generation (Bao et al., 2019; Li et al., 2020; Sheng et al., 2021), involves creating lyrics that match a given melody. While these methods are effective for specific tasks, they typically cannot handle comprehensive composition with a single model. In contrast, SongComposer can simultaneously process both lyrics and melodies in a unified format, leveraging the power of LLMs. 

**Large Language Models** (Raffel et al., 2020; Radford et al., 2018; Chowdhery et al., 2023; Touvron et al., 2023; OpenAI, 2023; Ouyang et al., 2022; OpenAI, 2022; Ouyang et al., 2022; Chiang et al., 2023; Guo et al., 2025) have significantly enhanced 

natural language processing, showcasing impressive capabilities across diverse tasks. In the domain of symbolic music creation, recent endeavors (Yuan et al., 2024; Deng et al., 2024) propose employing large language models for generating symbolic pure music. However, crafting compositions encompassing both lyrics and melodies with LLMs remains an open problem. Inspired by the powerful human-level language capabilities of LLMs, we have developed the first unified LLMs framework that expands their application to lyric and melody composition for song generation. 

**Paired Lyric-Melody Singing Dataset** is crucial for song generation. Existing datasets like JVSMuSiC (Tamaru et al., 2020), PopCS (Liu et al., 2022), and OpenSinger (Huang et al., 2021) offer diverse singing data but lack proper lyric-melody alignment. Datasets such as NUS-48E (Duan et al., 2013), NHSS (Sharma et al., 2021), Tohoku Kiritan (Ogawa and Morise, 2021), and Opencpop (Wang et al., 2022) provide aligned corpora in multiple languages but are limited in scale and style diversity. Recently, M4Singer (Zhang et al., 2022b) compiled around 700 Chinese songs, yet this is still insufficient for training an LLM for symbolic music generation. In this work, we collect approximately 8K symbolic songs in English and Chinese from scratch to train SongComposer. 

## **3 SongComposer** 

### **3.1 Symbolic Representation for LLMs** 

**Pure Melody Format.** Inspired by the beat-based REMI representation (Huang and Yang, 2020), we first decompose the notes into three symbolic attributes: note pitch _p_ , note duration _d_ , and rest duration _r_ . The pitch range _p_ is from MIDI note numbers 48 to 83, corresponding to notes C3 to B5, which is the most common range for human vocal performance. Given the tempo of the melody, measured in beats per minute (bpm), we measure the note duration _d ∈_ Z and rest duration _r ∈_ Z in the number of 1/16 beat: 



where note-start and note-end are times in seconds, _k_ denotes the note index number and _ϕ_ ( _·_ ) is an operator that constrains the value to the nearest integer within the range [1 _,_ 256]. 

7110 





(a) Example of symbolic song representation. (b) Illustration of hierarchical structure in a song. 

Figure 2: (a) Symbolic song representation involves precise alignment of notes and lyrics; (b) The structure of a song often comprises motif-level and phrase-level concepts. 

### **3.2 Pitch Initialization** 

Then each note of pure melody is formatted in a tuple as follows: 

Motivated by the strong logical and mathematical relationship between different pitches, we argue that initializing pitch tokens with a strong prior on their relationships would be beneficial for the model to interpret pitch elements. Therefore, we attempt four initialization methods for pitch tokens to verify our intuition. 



where we treat _⟨_ rest _⟩_ as a type of note and skip the rest tuple if _r <_ 8. _⟨_ bom _⟩_ and _⟨_ eom _⟩_ indicate the beginning and end of the melody, respectively. Note that _⟨·⟩_ represents special tokens we add outside the existing vocabulary. 

**Average Initialization** creates the embedding for new pitch tokens _⟨p⟩_ by averaging the existing token embeddings of left bracket ( _⟨_ ), pitch number ( _p_ ), and right bracket ( _⟩_ ). 

**Pure Lyric Format.** The lyrics share the same language as LLMs, thus it can be directly used without additional design. The input of the pure lyric is formatted as follows: 

**Gaussian Initialization** generates embeddings for new pitch tokens using a Gaussian distribution, with the mean and variance calculated from existing token embeddings. 



**Interpolation Initialization** initializes the embeddings for the lowest and highest pitch tokens ( _⟨_ 48 _⟩_ and _⟨_ 83 _⟩_ ) using Gaussian initialization. The embeddings for the pitches in between are linearly interpolated between these two. 

where special tokens _⟨_ bol _⟩_ and _⟨_ eol _⟩_ indicate the beginning and the end of pure lyrics, respectively; _w_ denotes a word in the lyrics. 

**Paired Data Format.** We use word-level alignment to combine pure melody and lyrics as for paired data format. Formally, the input of the wordlevel paired melody is formatted as follows: 

**Scalar Initialization** begins by initializing a central pitch token _⟨_ 66 _⟩_ using Gaussian initialization. The embeddings for the remaining pitches are then set as multiples of this central pitch embedding, where multipliers range from [ _−_ ln( _e_ + 17) _, · · · , −_ ln( _e_ ) _,_ ln( _e_ ) _, · · · ,_ ln( _e_ + 17)]. Compared to interpolation initialization, scalar initialization is more like a special form of extrapolation. 

“ _⟨_ bop _⟩_ Chinese/English song. bpm is _{bpm}._ Total _{num}_ lines. 

The 1-st line: _⟨p_ 1 _⟩, d_ 1 _, w_ 1 _| ⟨_ rest _⟩, r_ 1 _| ⟨p_ 2 _⟩, d_ 2 _, w_ 2 _| ⟨_ rest _⟩, r_ 2 _· · ·_ The 2-nd line: _· · · ⟨_ eop _⟩_ ” 

where special tokens _⟨_ bop _⟩_ and _⟨_ eop _⟩_ indicate the beginning and the end of pair data. When a single lyric word is sung to multiple musical notes, we add a numerical suffix to the word to specify which note the word corresponds to. We show the examples of each proposed format in Appendix E. 

Empirically, we find that the scalar initialization works best for pitch modeling. For more details, please refer to the ablation study as shown in Table 4. Therefore, we use scalar initialization on pitch tokens for SongComposer. 

7111 

### **3.3 Progressive Structure-aware Training** 

## **4 Experiments** 

### **4.1 SongCompose Dataset** 

Structure is crucial in song composition, with a typical song comprising multiple levels of structure (Dai et al., 2022). Therefore, we meticulously devise three stages of training for SongComposer to emphasize structural information at varying levels of time granularity. 

**Motif-Level Melody Training.** Motif, in song composition, denotes a recurring musical idea that is key to enhancing the structure and coherence of the piece. Typically, a motif comprises a sequence of notes that repetitively appear throughout the song. Motivated by this concept, we intentionally select highly repetitive short note sequences to construct motif-level melody data. Subsequently, we kick off the training process of SongComposer by introducing this finely repetitive structure. In this way, the model is introduced to learn the motiflevel composition. 

**Independent Whole-Song Lyric and Melody Training.** After gaining insight into the basic units of composition through motif-level melody training, we extend the training of SongComposer to the whole-song level. However, directly training the model to establish alignments between melody and lyrics may expose challenges to SongComposer. Therefore, we continue to train the model using pure lyric and pure melody datasets to establish a foundation for basic whole-song understanding. 

### **Paired Lyric and Melody with Phrase-level To-** 

**ken Training.** Having a broader temporal dimension than a motif, the concept of phrases is also pivotal in structuring a song. A phrase is a sentencelevel pattern that expresses a complete musical thought. To incorporate this understanding into composition, SongComposer trains on paired lyric and melody data, integrating the concept of phrases into the paired data. In our paper, we focus on five commonly used phrases such as ‘intro’, ‘verse’, ‘chorus’, ‘bridge’, and ‘outro’, while unifying less common phrases as ‘other’. Each phrase in a song would be outlined by two special tokens to indicate its beginning and end, resulting in a total of 6 _×_ 2 special tokens. To maintain the model’s ability to process melodies and lyrics separately, we train an equal amount of pure melody, pure lyric, and paired data. In contrast to the previous stage, both the pure melody and pure lyric data are now decorated with phrase-level special tokens. 

To train the SongComposer, we curate a large-scale song pretraining and supervised fine-tuning dataset SongCompose. For more details, please refer to our Appendix A. 

**Pure-lyric Dataset.** We collect 283K song lyrics from two online sources, including 150K English lyrics and 133K Chinese lyrics. After a series of lyric-cleaning processes, we gather high-quality lyrics from various genres and styles. 

**Pure-melody Dataset.** We collect 20K MIDI files and extract melody attributes, including note pitch, note duration, and rest duration. We employ the _pretty_midi_ Python module (Raffel and Ellis, 2014) to parse MIDI files and extract the "melody" or "vocal" tracks as the pure melody. 

**Paired Lyric-melody Dataset.** We create from scratch a dataset of 8K pairs of lyrics and melodies from the Internet, with roughly half being in Chinese and the other half in English. Melodies and lyrics are matched at the word level. 

**Supervised Finetuning Dataset.** We curate instruction-following data for song-generation tasks including creating melodies for given lyrics, writing lyrics for melodies, extending song segments, and generating songs from text descriptions. Specifically, we manually prepare 3K QA pairs for each of the first three tasks. Additionally, for the final task, we use GPT-4 to produce 1K song descriptions, which forms a text-to-song dataset that guides the song creation process. 

### **4.2 Training Details** 

We adopt InternLM2-7B (Cai et al., 2024) as our base model and set the maximum token length as 5120. Except for the pitch tokens using Scalar initialization, all the other newly added special tokens adopt Gaussian initialization. We train the whole model to predict the next token based on prior text, maximizing the log-likelihood of tokens in the given examples. For optimization, we use AdamW optimizer (Loshchilov and Hutter, 2019) with a learning rate of 10<sup>_−_5</sup> , _β_ 1 = 0 _._ 9, _β_ 2 = 0 _._ 95, and a weight decay of 0.1. The entire dataset is iterated through once, with a batch size of 1. Additionally, a linear warm-up of the learning rate is applied during the initial 1% of training steps, increasing from 10<sup>_−_6</sup> to 10<sup>_−_5</sup> . Afterwards, a cosine schedule is applied, reducing the learning rate to a minimum of 0. This setting is consistent across both the pre- 

7112 

|Method|Ly<br>|ric-to-Melo<br>|dy<br>|Melody-to-Lyric<br> <br>||
|---|---|---|---|---|---|
||PD(%) _↑_|DD(%) _↑_|MD _↓_|Cosine Dist. _↑_<br>ROUGE-2|_↑_<br>BS _↑_|
|SongMass (Sheng et al.,2021)|30.34|48.98|2.95|0.568<br>0.204|0.532|
|TeleMelody(Ju et al.,2022)|46.81|51.77|2.60|-<br>-|-|
|LLaMA 2 (Touvron et al.,2023)|12.10|32.56|9.21|0.625<br>0.153|0.560|
|InternLM 2 (Team,2023)|16.32|34.25|5.77|0.636<br>0.124|0.505|
|Qwen 1.5 (Bai et al.,2023)|20.69|39.37|4.11|0.592<br>0.136|0.589|
|GPT-3.5 (OpenAI,2022)|31.24|38.52|3.01|0.641<br>0.142|0.603|
|GPT-4(OpenAI,2023)|36.43|42.94|2.87|0.654<br>0.158|0.610|
|InternLM 2 + FT|24.78|38.96|4.03|0.621<br>0.144|0.575|
|SongComposer|**50.75**|**57.71**|**2.20**|**0.697**<br>**0.234**|**0.657**|



Table 1: Objective evaluation of Lyrics-to-Melody and Melody-to-Lyrics tasks. For open-source LLMs, we select models with a size of 7B parameters. As for GPT models, we utilize the most recent versions, namely gpt-4-turbo and gpt-3.5-turbo. InternLM 2 + FT stands for fine-tuning the InternLM 2 without incorporating any proposed techniques in this paper. 

|Mthd|Lyric-to|-Melody|Melody|-to-Lyric|SongCo|ntinuation|Text-t|o-Song|
|---|---|---|---|---|---|---|---|---|
|eo|HMY._↑_|MLC._↑_|FLN._↑_|MLC._↑_|OVL._↑_|COH._↑_|OVL._↑_|REL._↑_|
|GPT-3.5 (OpenAI,2022)|1.68|1.88|2.90|2.99|2.67|2.84|2.53|2.95|
|GPT-4 (OpenAI,2023)|2.82|2.79|2.84|3.20|2.86|3.10|2.43|3.27|
|SongComposer|**3.82**|**3.76**|**3.63**|**3.69**|**3.61**|**3.58**|**3.41**|**3.88**|



Table 2: Subjective evaluation of four tasks. Harmony (HMY.), Melody-Lyric Compatibility (MLC.), Fluency (FLN.), Overall Quality (OVL.), Coherence to Song Prompt (COH.), and Relevance to Text Input (REL.) depict the quality of each method in generating musically harmonious, lyrically coherent, and contextually relevant songs. 

training and supervised fine-tuning stages. The whole training is conducted on 16 Nvidia A100 (80G) GPUs for approximately 2 days. 

overlap and the BERT score (BS) (Zhang et al., 2019) to assess similarity based on the contextual embeddings from the BERT-base model. 

### **4.3 Evaluation Setup** 

We construct a validation set of 100 songs, evenly split between Chinese and English, none of which were seen by our model during training. 

For objective metrics, we measure melody and lyric generation in three folds respectively. **Melody Generation.** For assessing the similarity between the generated melodies and the groundtruth, we adopt the metrics proposed by SongMASS (Sheng et al., 2021): Pitch Distribution Similarity (PD), Duration Distribution Similarity (DD), and Melody Distance (MD). Besides, we propose a recall rate to assess the repetition capability and partly indicate the structure within the song. This rate is calculated by dividing the total number of melodic lines by the number of unique melodic lines, with a minimum recall rate of 1 indicating no repetition. 

**Lyric Generation.** We evaluate the similarity between generated and original lyrics using three metrics from different perspectives. We use a CoSENT (Cosine Sentence) model (Xu, 2023), specifically the base-multilingual version, to compute sentencelevel cosine similarity. Additionally, we apply the ROUGE-2 score (Lin, 2004) to measure bigram 

For the subjective evaluation, we conduct a user study in which 30 participants assessed 10 instances for each task. We develop two metrics for each task and ask the participants to rate them. The rating scale is 1 to 5, where higher scores denote superior quality. More details can be found in Appendix C. In this way, we collect feedback on the quality of the generated content from a human perspective. 

The evaluation criteria for different tasks are as follows: For Lyric-to-Melody Generation, we assess Harmony and Melody-Lyric Compatibility. For Melody-to-Lyric Generation, we evaluate Fluency and Melody-Lyric Compatibility. Song Continuation quality is assessed based on Overall Quality and Coherence to the Song Prompt. Text-toSong generation is evaluated in terms of Overall Quality and Relevance to the Text Input. 

In summary, each task is evaluated using two metrics: one that assesses the overall musical quality of the samples produced, and another that specifically addresses the challenges of each task. More detailed descriptions of the tasks and metrics can be found in Appendix B. 

7113 

|Method|MD_↓_|BS_↑_|RR_↑_|
|---|---|---|---|
|GPT-3.5 (OpenAI,2022)|2.88|0.601|1.13|
|GPT-4 (OpenAI,2023)|2.73|0.613|1.25|
|SongComposer_†_|2.58|0.612|1.35|
|SongComposer|**2.12**|**0.662**|**1.64**|



|Init Method|MD_↓_|RR_↑_|
|---|---|---|
|Average|3.07|1.44|
|Gaussian|3.41|1.83|
|Interpolation|2.90|1.77|
|Scalar|2.33|2.03|



Table 3: Objective evaluation of song continuation. _†_ means the exclusion of phrase-level tokens. 

Table 4: Ablation study on pitch initialization methods. 

|Repeat threshold|5|10|15|20|25|_∞_|
|---|---|---|---|---|---|---|
|Quantity|12.3_×_|4.6_×_|2.8_×_|1.5_×_|1_×_|0_×_|
|RR_↑_|2.19|2.03|1.61|1.58|1.51|1.45|
|MD_↓_|2.62|2.33|3.25|3.05|4.48|3.07|



|Alignment|MD_↓_|BS_↑_|
|---|---|---|
|Song-Level|3.71|0.572|
|Line-Level|2.42|0.623|
|Word-Level|2.12|0.662|



Table 5: Ablation on the repetition of motif-level melody data. 

Table 6: Ablation on alignment granularity. 

### **4.4 Experimental Results** 

We test and compare our method majorly with existing LLMs. For the alternative LLM baselines, we employ a few-shot prompt approach, feeding sample examples to prompt the LLM and produce the desired output following the given instructions. Details are provided in the Appendix F. We gather outputs from both GPT-4 and GPT-3.5 via their APIs. Additionally, we also assess other typical LLMs whose weights have been obtained from the Hugging Face community. 

**Objective Evaluation.** Table 1 presents a comparison of methods for converting lyrics to melody and vice versa. Compared to traditional methods, which include special designs for specific tasks, SongComposer still shows significant improvement. SongComposer significantly outperforms advanced large language models such as GPT-4 in both the lyric-to-melody task and the melodyto-lyrics task. Moreover, simple fine-tuning on InternLM 2 does not produce rational melodies and lyrics, showing the effectiveness of our systematic design. As shown in Table 3, SongComposer excels not only in generating high-quality lyrics and melodies individually but also in jointly producing both by continuing given lines. Since there is no objective evaluation for text-to-song generation, we provide a formatted musical score in Appendix G. The song generated by SongComposer is well-structured and coherent to the prompt. **Subjective Evaluation.** The subjective evaluation in Table 2 highlights that SongComposer significantly surpasses GPT-3.5 and GPT-4 in overall quality, coherence to the prompt, and melody-lyric compatibility. This underscores SongComposer’s 

advanced capability to capture the song’s structure and generate a harmonized melody and lyrics that seamlessly fit together. 

### **4.5 Ablation Study** 

In the ablation study, we probe the SongComposer on song continuation task and report the Melody Distance ( **MD** ), Recall Rate ( **RR** ), and BERT Score ( **BS** ) to depict the quality of melody and lyric respectively. All studies are conducted on the validation set, except for the memorization analysis, where we use the training data to test whether the model memorizes the training set. 

**Phrase-level Special Tokens.** To study the importance of phrase-level indication in song composition, we train the SongComposer model without phrase-level special tokens. The results, presented in Table 3, show a significant decline in generation quality when these tokens are omitted. Moreover, the use of phrase-level special tokens improves the model’s ability to capture recurring musical ideas, as evidenced by an increase in the recall rate. Both observations suggest that phrase-level indications are essential for producing coherent and fluid song compositions. 

To delve deeper into the influence of phrase tokens and the interplay between musical elements during generation, we categorize the input into four primary types: lyric, duration, pitch, and structure. The structure type here refers to phrase-level tokens. We then analyze the attention maps from all layers of SongComposer. The attention distribution shown in Figure 3 reveals that structural phrase-level tokens have a profound impact across all query types, showing the crucial role of struc- 

7114 

ture in song generation. Furthermore, the model tends to prioritize musical elements that are consistent with the input query’s type. For instance, when processing lyric queries, the model allocates nearly half of its attention to keys related to lyrics. **Pitch Initialization.** We evaluate these four methods on the pure melody continuation task. As shown in Table 4, the scalar initialization presents a considerable advantage over other methods. We conjecture that the scalar method provides a strong prior on both the magnitude and direction of the newly initialized embeddings, which induces the model to learn the pitch patterns comprehensively. **Motif-level Melody Data.** To determine whether motif-level patterns enhance melody generation, we conduct baseline experiments where we train SongComposer exclusively on a pure melody dataset. We then test melody continuation, reporting melody distance (MD) and recall rate. We adjust the repetition threshold to control the level of motif repetition in the data. The repeat threshold refers to the frequency with which a motif appears within the melody dataset. A higher repeat threshold indicates a more common motif. For example, if the repetition threshold is set to 10, only motifs that appear more than 10 times in the dataset are included. The results are presented in Table 5, with the baseline result in the right-most column where no motif-level data is inputted. 

Firstly, all results with motif-level data boost the baseline in terms of recall rate, aligning with our intuition that injecting motif-level data improves the structure awareness of melody composition. Secondly, we find that a small amount of highly repetitive motif-level data can hurt the melody generation. We conjecture this is because highly repetitive motifs lack diversity and trap the model in a constrained generation space. Then, the melody distance reaches an optimal point at a threshold of 10, suggesting that a moderate degree of repetition achieves the best balance between motif variety and overall repetitiveness. Therefore, we extract motif-level melodies by a repeat threshold of 10. **Pair Alignment at Different Granularity.** We explore three methods for integrating lyrics and melody into a cohesive format. First, the **songlevel** approach concatenates the entire set of lyrics for a song and the complete melody for that song. Second, the **line-level** method connects each line of lyrics with the corresponding line of melody. Finally, the **word-level** method merges each individual word of the lyrics with a single note of the 

melody. We provide an example of the word-level pairing format in Section 3.1 and illustrate the other two alignment methods in Appendix D.2. 

Table 6 shows that finer alignment improves generation quality. Word-level alignment has the lowest melody distance and highest BERT score, indicating the best performance. Furthermore, we observe that the song-level and line-level pairing formats often fail to accurately produce the corresponding melody and lyrics in terms of quantity, thereby diminishing the overall generation quality. **Memorization analysis on SongComposer.** To investigate the extent to which SongComposer memorizes the training data, we conduct a memorization analysis inspired by MusicLM (Agostinelli et al., 2023). Specifically, we prompt training melody data samples with varying numbers of lines and compare the generated melodies to their original target counterparts. We quantify the similarity between the two melodies using melody distance, which would approach 0 if the prediction exactly matches the target. As shown in Figure 4, we find that the melody distance remains relatively high even when prompted with 10 lines of melody, indicating that our strategy is not trivially memorizing the training data and the generated results differ from the corresponding sequences in the train set. 

## **5 Conclusion** 

This paper introduces SongComposer, a novel large language model for generating music scores that synchronize lyrics and melodies. The model uses a tuple format to align lyrics and notes at the word level and employs scalar initialization for note pitch, enhancing pitch modeling efficiency. A multi-stage pipeline is implemented during training, capturing structure from motif-level melody data to phrase-level indicators for better coherence and repetition. Our experiments demonstrate that SongComposer outperforms traditional methods and models like GPT-4, showcasing its potential for music creation. 

## **Limitations** 

SongComposer primarily focuses on generating symbolic music that synchronizes lyrics and melodies. However, producing corresponding audio currently requires supplementary singing voice synthesis tools. While the musical quality of the audio is partly dependent on the generated score (SongComposer’s output), it also significantly re- 

7115 



Figure 3: Visualization of attention distribution for different key/query types. 

lies on the singer’s performance, including timbre and vocal techniques—areas outside the scope of symbolic music generation. This distinction is important for evaluating the performance of our model, as the perceived audio quality is heavily influenced by the synthesis tool used, not solely by our work. Additionally, integrating multi-track accompaniment generation and expressive performance modeling could further enhance the system’s capability. 

Symbolic music generation offers fine control and superior editability, whereas acoustic methods provide impressive musical expressiveness and listenability. In future work, we aim to integrate symbolic and acoustic approaches to create fulltrack songs. This integration will enable the generation of precise scores alongside their corresponding high-quality audio, achieving a balance between control and auditory appeal. 

## **Ethics Statements** 

The proposed work, SongComposer, a large language model designed for generating songs, has the potential impact on various aspects of society. On the positive side, SongComposer effortlessly creates high-quality songs with melodies and lyrics which can optimize the music creation process, allowing individuals with limited musical training to express their creativity and contribute to the music landscape. 

However, as SongComposer generates songs autonomously, there is a risk of potential copyright infringement or misuse of intellectual property. We have conducted a preliminary memorization analysis shown in Figure 4. However, proper measures still need to be in place to ensure that the generated songs adhere to copyright laws and protect the 



Figure 4: Memorization analysis of SongComposer. 

rights of original composers and authors. 

In conclusion, while SongComposer presents exciting possibilities for the music industry and creative expression, its development should be accompanied by careful consideration of ethical and societal implications. 

## **Acknowledgement** 

This work was supported by National Key R&D Program of China 2022ZD0161600, Shanghai Artificial Intelligence Laboratory, the Centre for Perceptual and Interactive Intelligence (CPII) Ltd under the Innovation and Technology Commission (ITC)’s InnoHK. Dahua Lin is a PI of CPII under the InnoHK. 

## **References** 

- Andrea Agostinelli, Timo I Denk, Zalán Borsos, Jesse Engel, Mauro Verzetti, Antoine Caillon, Qingqing Huang, Aren Jansen, Adam Roberts, Marco Tagliasacchi, et al. 2023. Musiclm: Generating music from text. _arXiv preprint arXiv:2301.11325_ . 

- Jinze Bai, Shuai Bai, Yunfei Chu, Zeyu Cui, Kai Dang, Xiaodong Deng, Yang Fan, Wenbin Ge, Yu Han, Fei Huang, et al. 2023. Qwen technical report. _arXiv preprint arXiv:2309.16609_ . 

- Hangbo Bao, Shaohan Huang, Furu Wei, Lei Cui, Yu Wu, Chuanqi Tan, Songhao Piao, and Ming Zhou. 2019. Neural melody composition from lyrics. In _Natural Language Processing and Chinese Computing: 8th CCF International Conference, NLPCC 2019, Dunhuang, China, October 9–14, 2019, Proceedings, Part I 8_ , pages 499–511. Springer. 

- Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. 2020. Language models are few-shot learners. _Advances in neural information processing systems_ , 33:1877–1901. 

7116 

- Zheng Cai, Maosong Cao, Haojiong Chen, Kai Chen, Keyu Chen, Xin Chen, Xun Chen, Zehui Chen, Zhi Chen, Pei Chu, et al. 2024. Internlm2 technical report. _arXiv preprint arXiv:2403.17297_ . 

- Nicholas Carlini, Daphne Ippolito, Matthew Jagielski, Katherine Lee, Florian Tramer, and Chiyuan Zhang. 2022. Quantifying memorization across neural language models. _arXiv preprint arXiv:2202.07646_ . 

- Wei-Lin Chiang, Zhuohan Li, Zi Lin, Ying Sheng, Zhanghao Wu, Hao Zhang, Lianmin Zheng, Siyuan Zhuang, Yonghao Zhuang, Joseph E. Gonzalez, Ion Stoica, and Eric P. Xing. 2023. Vicuna: An opensource chatbot impressing gpt-4 with 90%* chatgpt quality. 

- Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian Gehrmann, et al. 2023. Palm: Scaling language modeling with pathways. _Journal of Machine Learning Research_ , 24(240):1–113. 

- Florian Colombo, Alexander Seeholzer, and Wulfram Gerstner. 2017. Deep artificial composer: A creative neural network model for automated melody generation. In _Computational Intelligence in Music, Sound, Art and Design: 6th International Conference, EvoMUSART 2017, Amsterdam, The Netherlands, April 19–21, 2017, Proceedings 6_ , pages 81–96. Springer. 

- Shuqi Dai, Huiran Yu, and Roger B Dannenberg. 2022. What is missing in deep music generation? a study of repetition and structure in popular music. _arXiv preprint arXiv:2209.00182_ . 

- Qixin Deng, Qikai Yang, Ruibin Yuan, Yipeng Huang, Yi Wang, Xubo Liu, Zeyue Tian, Jiahao Pan, Ge Zhang, Hanfeng Lin, et al. 2024. Composerx: Multi-agent symbolic music composition with llms. _arXiv preprint arXiv:2404.18081_ . 

- Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. 2018. Bert: Pre-training of deep bidirectional transformers for language understanding. _arXiv preprint arXiv:1810.04805_ . 

- Zhiyan Duan, Haotian Fang, Bo Li, Khe Chai Sim, and Ye Wang. 2013. The nus sung and spoken lyrics corpus: A quantitative comparison of singing and speech. In _2013 Asia-Pacific Signal and Information Processing Association Annual Summit and Conference_ , pages 1–9. IEEE. 

- Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi, et al. 2025. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. _arXiv preprint arXiv:2501.12948_ . 

- Rongjie Huang, Feiyang Chen, Yi Ren, Jinglin Liu, Chenye Cui, and Zhou Zhao. 2021. Multi-singer: Fast multi-singer singing voice vocoder with a largescale corpus. In _Proceedings of the 29th ACM International Conference on Multimedia_ , pages 3945– 3954. 

- Yu-Siang Huang and Yi-Hsuan Yang. 2020. Pop music transformer: Beat-based modeling and generation of expressive pop piano compositions. In _Proceedings of the 28th ACM international conference on multimedia_ , pages 1180–1188. 

- Zeqian Ju, Peiling Lu, Xu Tan, Rui Wang, Chen Zhang, Songruoyao Wu, Kejun Zhang, Xiang-Yang Li, Tao Qin, and Tie-Yan Liu. 2022. Telemelody: Lyric-tomelody generation with a template-based two-stage method. In _Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing_ , pages 5426–5437. 

- Taejun Kim and Juhan Nam. 2023. All-in-one metrical and functional structure analysis with neighborhood attentions on demixed audio. In _IEEE Workshop on Applications of Signal Processing to Audio and Acoustics (WASPAA)_ . 

- Piji Li, Haisong Zhang, Xiaojiang Liu, and Shuming Shi. 2020. Rigid formats controlled text generation. In _Proceedings of the 58th annual meeting of the association for computational linguistics_ , pages 742– 751. 

- Chin-Yew Lin. 2004. Rouge: A package for automatic evaluation of summaries. In _Text summarization branches out_ , pages 74–81. 

- Jinglin Liu, Chengxi Li, Yi Ren, Feiyang Chen, and Zhou Zhao. 2022. Diffsinger: Singing voice synthesis via shallow diffusion mechanism. In _Proceedings of the AAAI conference on artificial intelligence_ , volume 36, pages 11020–11028. 

- Ilya Loshchilov and Frank Hutter. 2019. Decoupled weight decay regularization. In _International Conference on Learning Representations_ . 

- Xichu Ma, Ye Wang, Min-Yen Kan, and Wee Sun Lee. 2021. Ai-lyricist: Generating music and vocabulary constrained lyrics. In _Proceedings of the 29th ACM International Conference on Multimedia_ , pages 1002– 1011. 

- Eric Malmi, Pyry Takala, Hannu Toivonen, Tapani Raiko, and Aristides Gionis. 2016. Dopelearning: A computational approach to rap lyrics generation. In _Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining_ , pages 195–204. 

- Meinard Müller. 2007. Dynamic time warping. _Information retrieval for music and motion_ , pages 69–84. 

- Itsuki Ogawa and Masanori Morise. 2021. Tohoku kiritan singing database: A singing database for statistical parametric singing synthesis using japanese pop songs. _Acoustical Science and Technology_ , 42(3):140–145. 

- OpenAI. 2022. Introducing chatgpt. 

- OpenAI. 2023. Gpt4 technical report. _arXiv preprint arXiv:2303.08774_ . 

7117 

- Long Ouyang, Jeffrey Wu, Xu Jiang, Diogo Almeida, Carroll Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, et al. 2022. Training language models to follow instructions with human feedback. _Advances in Neural Information Processing Systems_ , 35:27730–27744. 

- Alec Radford, Karthik Narasimhan, Tim Salimans, Ilya Sutskever, et al. 2018. Improving language understanding by generative pre-training. 

- Colin Raffel. 2016. Learning-based methods for comparing sequences, with applications to audio-to-midi alignment and matching. 

- Colin Raffel and Daniel PW Ellis. 2014. Intuitive analysis, creation and manipulation of midi data with pretty_midi. In _15th international society for music information retrieval conference late breaking and demo papers_ , pages 84–93. 

- Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J Liu. 2020. Exploring the limits of transfer learning with a unified text-to-text transformer. _The Journal of Machine Learning Research_ , 21(1):5485–5551. 

- Bidisha Sharma, Xiaoxue Gao, Karthika Vijayan, Xiaohai Tian, and Haizhou Li. 2021. Nhss: A speech and singing parallel database. _Speech Communication_ , 133:9–22. 

- Zhonghao Sheng, Kaitao Song, Xu Tan, Yi Ren, Wei Ye, Shikun Zhang, and Tao Qin. 2021. Songmass: Automatic song writing with pre-training and alignment constraint. In _Proceedings of the AAAI Conference on Artificial Intelligence_ , volume 35, pages 13798– 13805. 

- Hiroki Tamaru, Shinnosuke Takamichi, Naoko Tanji, and Hiroshi Saruwatari. 2020. Jvs-music: Japanese multispeaker singing-voice corpus. _arXiv preprint arXiv:2001.07044_ . 

- InternLM Team. 2023. Internlm: A multilingual language model with progressively enhanced capabilities. https://github.com/InternLM/InternLM. 

- Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yasmine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale, et al. 2023. Llama 2: Open foundation and fine-tuned chat models. _arXiv preprint arXiv:2307.09288_ . 

   - Jian Wu, Changran Hu, Yulong Wang, Xiaolin Hu, and Jun Zhu. 2019. A hierarchical recurrent neural network for symbolic melody generation. _IEEE transactions on cybernetics_ , 50(6):2749–2757. 

   - Ming Xu. 2023. Text2vec: Text to vector toolkit. https://github.com/shibing624/text2vec. 

   - Lanqing Xue, Kaitao Song, Duocai Wu, Xu Tan, Nevin L Zhang, Tao Qin, Wei-Qiang Zhang, and TieYan Liu. 2021. Deeprapper: Neural rap generation with rhyme and rhythm modeling. _arXiv preprint arXiv:2107.01875_ . 

   - Yi Yu, Abhishek Srivastava, and Simon Canales. 2021a. Conditional lstm-gan for melody generation from lyrics. _ACM Trans. Multimedia Comput. Commun. Appl._ , 17(1). 

   - Yi Yu, Abhishek Srivastava, and Simon Canales. 2021b. Conditional lstm-gan for melody generation from lyrics. _ACM Transactions on Multimedia Computing, Communications, and Applications (TOMM)_ , 17(1):1–20. 

   - Ruibin Yuan, Hanfeng Lin, Yi Wang, Zeyue Tian, Shangda Wu, Tianhao Shen, Ge Zhang, Yuhang Wu, Cong Liu, Ziya Zhou, et al. 2024. Chatmusician: Understanding and generating music intrinsically with llm. _arXiv preprint arXiv:2402.16153_ . 

   - Chen Zhang, Luchin Chang, Songruoyao Wu, Xu Tan, Tao Qin, Tie-Yan Liu, and Kejun Zhang. 2022a. Relyme: Improving lyric-to-melody generation by incorporating lyric-melody relationships. In _Proceedings of the 30th ACM International Conference on Multimedia_ , MM ’22, page 1047–1056, New York, NY, USA. Association for Computing Machinery. 

   - Lichao Zhang, Ruiqi Li, Shoutong Wang, Liqun Deng, Jinglin Liu, Yi Ren, Jinzheng He, Rongjie Huang, Jieming Zhu, Xiao Chen, et al. 2022b. M4singer: A multi-style, multi-singer and musical score provided mandarin singing corpus. _Advances in Neural Information Processing Systems_ , 35:6914–6926. 

   - Rongsheng Zhang, Xiaoxi Mao, Le Li, Lin Jiang, Lin Chen, Zhiwei Hu, Yadong Xi, Changjie Fan, and Minlie Huang. 2022c. Youling: an ai-assisted lyrics creation system. _arXiv preprint arXiv:2201.06724_ . 

   - Tianyi Zhang, Varsha Kishore, Felix Wu, Kilian Q Weinberger, and Yoav Artzi. 2019. Bertscore: Evaluating text generation with bert. In _International Conference on Learning Representations_ . 

- Yu Wang, Xinsheng Wang, Pengcheng Zhu, Jie Wu, Hanzhao Li, Heyang Xue, Yongmao Zhang, Lei Xie, and Mengxiao Bi. 2022. Opencpop: A high-quality open source chinese popular song corpus for singing voice synthesis. _arXiv preprint arXiv:2201.07429_ . 

- Jason Wei, Maarten Bosma, Vincent Y Zhao, Kelvin Guu, Adams Wei Yu, Brian Lester, Nan Du, Andrew M Dai, and Quoc V Le. 2021. Finetuned language models are zero-shot learners. _arXiv preprint arXiv:2109.01652_ . 

7118 

## **A SongCompose Dataset** 

This section introduces the compilation, creation, and statistical breakdown of our SongCompose dataset, which includes separate collections of lyrics, melodies, and lyric-melody pairs that synchronize lyrics with melodies at the word level. We aim to publicly release this three-fold dataset and following supervised fine-tuning dataset, providing a foundational resource for future research. 

### **A.1 Pure-lyric Dataset** 

We collect pure lyrics datasets from two online sources: (1) The Kaggle dataset<sup>2</sup> , comprising the lyrics of 150K songs labeled with Spotify Valence, a measure of the positiveness of the song. (2) The Music Lyric Chatbot dataset<sup>3</sup> , containing the lyrics of 140K Mandarin-language songs. After a series of lyric-cleaning processes, we gather high-quality lyrics from 283K songs, including 150K in English and 133K in Chinese. 

Table 7 provides a detailed breakdown of the dataset, including language distribution, average lines per song, words per line, and the count of unique words. 

### **A.2 Pure-melody Dataset** 

To organize the melody dataset into a text-based structure, we collect royalty-free MIDI files from various websites, e.g., _midiworld_ and _freemidi_ . Using MIDI files for our pure melody dataset offers inherent structural simplicity, enabling efficient extraction and manipulation of melodies without complex audio processing. Among our collection, 45K entries come from the LMD-matched MIDI dataset (Raffel, 2016), while approximately 80K are acquired through web crawling. 

For parsing MIDI files, we employ pretty_midi (Raffel and Ellis, 2014), a Python module designed for creating, manipulating, and analyzing MIDI files. We extract the "melody" or "vocal" tracks from these MIDI files. Since melody in MIDI is represented as a sequence of musical notes over time and each note has a specific pitch, start and end timestamp, we obtain a list of melody attribute triplets consisting of { _note pitch_ , _note duration_ , _rest duration_ }. 

- _Note pitch:_ The pitch of notes is represented by their corresponding MIDI note numbers, 

> 2https://www.kaggle.com/datasets/edenbd/ 

ranging from 0 to 127, with the number 60 predefined as Middle C. 

- _Note duration:_ A note’s duration is defined as the length of time in seconds that the note is played. This is computed from the start and end times of each note embedded within the MIDI files as follows: note-duration _k_ = note-end _k −_ note-start _k_ , where _k_ represents the note index number. 

- _Rest duration:_ The rest duration represents the silent period that follows the playing of a note. It can be calculated by rest-duration _k_ = note-start _k_ +1 _−_ note-end _k_ . 

We perform necessary data filtering to remove duplicate and poor-quality samples, leaving approximately 20K MIDI samples remaining. 

### **A.3 Paired Lyric-melody Dataset** 

To build paired data with precise alignment, We efficiently process web-scraped information on a large scale to create a paired dataset of 4K classic Chinese songs and 4K English songs, gathering vocal data from copyright-free websites like the Free Music Archive and ccMixter. As illustrated in Figure 5, the pipeline for collecting lyric-melody data is as follows: 

- (1) Source Data Crawling: We crawl the web to gather a large dataset of mp3 files and their corresponding lyric files, encompassing sentence-level timestamps. 

- (2) Lyrics Cleaning: We use GPT-4 to clean irrelevant details from lyric texts, such as song titles, artist names, and production information. 

- (3) Segment Slicing: To mitigate the challenges and error accumulation for long-time alignments, we slice the audio and lyrics into paired segments of approximately 10 seconds (roughly three sentences each) based on timestamps provided in the lyric files. 

- (4) Music Source Separation: We utilize UVR<sup>4</sup> , a public music separation tool, to separate the vocal from the accompaniment part in the original audio. 

- (5) Singing Voice Transcription: Using a singing voice wav input, we leverage an internal model to automatically generate the preliminary musical score, capturing note pitch and 

> 150k-lyrics-labeled-with-spotify-valence 

> 3https://github.com/liuhuanyong/ MusicLyricChatbot 

> 4https://github.com/Anjok07/ ultimatevocalremovergui 

7119 

|Language|#Song|#Line/#Song|#Word/#Line|#Unique word|
|---|---|---|---|---|
|English|150359|34.4|5.8|168669|
|Chinese|132930|28.0|8.7|7740|
|Total|283289|31.4|7.0|176399|



Table 7: Statistical details of the pure-lyric dataset. 



Figure 5: Pipeline of paired lyric-melody data collection. 

start-end times of each note. 

- (6) Word Boundary Annotation: We obtain the boundaries of each word in lyrics with an audio alignment tool, Montreal Forced Aligner<sup>5</sup> . 

- (7) Word-level Alignment: The dynamic time warping (DTW) (Müller, 2007) algorithm is utilized to align words and notes based on start-end times. 

For information at the phrase level, we use the All-In-One music structure analyzer (Kim and Nam, 2023) to extract it. Finally, we develop a dataset comprising 8K paired lyric-melody entries, with approximately 4K in Chinese and 4K in English. 

We also conduct the statistical analysis of the paired lyric-melody dataset shown in Figure 6. We find that most pitch numbers fall within the range of 50 to 80 and the majority of words are paired with a single note, and around 10% of words correspond to two or more notes. When examining note durations, we observe that they primarily vary between 0 to 1 second, and durations of rests are predominantly zero, reflecting a concise musical structure. 

### **A.4 Supervised Finetuning Data** 

To achieve the instruction-following capability, we create supervised fine-tuning data for SongComposer. For lyric-to-melody, melody-to-lyric, and 

5https://github.com/MontrealCorpusTools/ Montreal-Forced-Aligner 

song continuation tasks, we manually design the prompt templates in Figure 7, which serve as the foundation for compiling our QA pairs. For example, in the lyric-to-melody task, we start with the instruction prompt, such as "Please generate an appropriate melody for the provided lyrics." Then the pure-lyric version of a song follows the prompt. The response then utilizes the lyric-melody paired version of the song. For the song continuation task, we will additionally specify the number of lines by which we want the model to extend the song. To create the dataset for the final text-to-song task, we leverage the GPT-4 API. We feed the paired song data into the model and ask it to generate a prompt. We use a few-shot template to guide the output, as shown in Figure 8. Therefore, we can compile the text-to-song instruction set. 

## **B Details on Song-related Generation Tasks and Subjective Metrics** 

**Lyric-to-Melody Generation** asks to create a fitting melody based on the given lyrics. The melody is assessed on: (1) Harmony (HMY.): Evaluates the overall quality of the melody. (2) Melody-Lyric Compatibility (MLC.): Examines how well the generated melody fits the given lyrics. 

**Melody-to-Lyric Generation** aims to produce lyrics that match a provided melody. The lyrics are evaluated on: (1) Fluency (FLN.): Considers the grammatical correctness and semantic coherence of the generated lyrics. (2) Melody-Lyric Compatibility (MLC.): Examines how well the generated lyrics fit the given melody. 

**Song Continuation** involves extending a given song segment both melodically and lyrically. We evaluate the continuation quality on: (1) Overall Quality (OVL.): Measures the overall quality of the generated song in terms of its musical appeal. (2) Coherence to the Song Prompt (COH.): Analyzes the natural integration of the continuation with the provided song prompt, assessing coher- 

ence in melody, lyrics, and other musical elements. **Text-to-Song Generation** generates a complete 

7120 



Figure 6: Distribution of music attributes in our paired lyric-melody dataset. 

|**Lyric-**|**to-Melody：**|
|---|---|
|•<br>•<br>•|"Please generate an appropriate melody for the provided lyrics.”<br>"Given the following lyrics, create a suitable melody."<br>"Craft a melody that complements these lyrics."|
|•<br>•<br>|"Compose a tune in harmony with the accompanying lyrics."<br>"Generate a melody line that matches the given lyrics.”<br>|
|**Melo**|**dy-to-Lyric：**<br>|
|•<br>•<br>•<br>•<br>•|"Compose a set of lyrics that align with the provided melody."<br>"Given the following melody, create corresponding lyrics."<br>"Write lyrics that harmonize with this melody."<br>"Create lyrics to accompany the given melody."<br>"Construct a lyric sequence that matches the provided melody."|
|**Song**|**Continuation**：|
|•<br>•<br>•<br>•<br>•|"Based on the existing song script, please write an additional {} lines for the song."<br>"Using the existing song script as a basis, please compose an additional {} lines for the song."<br>"To further develop the current song script, write {} more lines."<br>"Please expand upon the present song script by crafting an extra {} lines."<br>"Continue the existing song script by adding {} additional lines."|



Figure 7: Instruction prompt templates for lyric-to-melody, melody-to-lyric, and song continuation tasks. 

song based on textual description, capturing its essence musically and lyrically. The evaluation focuses on: (1) Overall Quality (OVL.): Measures the overall quality of the generated song in terms of its musical appeal. (2) Relevance to the Text Input (REL.): Examines how well the generated song aligns with and derives relevance from the input text. 

## **C Details on Human Evaluation** 

**Participants’ Musical Background** . We recruit 30 participants, all of whom have formal music education backgrounds and relevant musical training (e.g., independent music producers, music school teachers and students, band members), ensuring that the evaluations come from knowledgeable perspectives. 

**Language Proficiency.** All participants are native Chinese speakers fluent in English, with strong abilities to understand and interpret lyrics in both languages. 

**Demographic Distribution.** Participants ranged 

in age from 20 to 30 years old, evenly split by gender (50% female, 50% male). All participants hold at least a bachelor’s degree or are currently undergraduate students. 

**Recruitment Process.** All participants are volunteers without financial incentives. 

**Task Description and Training.** Participants receive written instructions that include detailed examples and clearly defined evaluation criteria. They evaluate the generated samples based on two key dimensions: overall musical harmony and specific task-related challenges outlined in our study (see Appendix B for details). All evaluations are submitted through an online platform for efficient data collection. 

**Evaluation Criteria and Scale** . Participants rate the results on a scale from 1 to 5, defined explicitly as follows: 1 - very poor, 2 - poor, 3 - average, 4 - good, and 5 - excellent. 

**Sample Selection Strategy.** For each of the four tasks, we systematically select 10 test cases, ensuring coverage across various musical genres such 

7121 



Figure 8: The prompt on text-to-song dataset construction process for GPT-4, using few-show in-context learning instructions. 

as pop, rock, and ballad. Furthermore, half of the test cases are in English, while the other half are in Chinese. 

## **D More Information on Ablation Study** 

### **D.1 Visualization on Pitch Initialization** 

To further interpret the learned pitch tokens under different initialization methods, we visualize the embeddings in Figure 9. The average initialization distinguishes between pitch and rest tokens but fails to capture the inherent pitch information, resulting in a collapsed cluster. The Gaussian method fails to differentiate between pitch tokens and other tokens effectively and does not learn a discernible pattern. For the remaining two methods, both initialization methods result in distinct patterns. The interpolation method positions pitch tokens far away from other tokens, while the scalar method results in a pattern where the mean cluster still lies among the existing tokens. Therefore, scalar initialization stays closer to the existing semantic spaces which may lead to a better generation than interpolation method. 

### **D.2 Example on Song-level and Line-level Pair Format** 

In practice, the input of the song-level paired melody is formatted as follows: 

- “ _⟨_ bop _⟩⟨_ bol _⟩_ Chinese/English song. Total _{num}_ lines. The 1-st line: _w_ 1 _w_ 2 _· · ·_ The 2-nd line: _· · · ⟨_ eol _⟩ ⟨_ bom _⟩_ bpm is _{bpm}._ Total _{num}_ lines. The 1-st line: _⟨p_ 1 _⟩, d_ 1 _| ⟨_ rest _⟩, r_ 1 _| ⟨p_ 2 _⟩, d_ 2 _| ⟨_ rest _⟩, r_ 2 _· · ·_ The 2-nd line: _· · · ⟨_ eom _⟩⟨_ eop _⟩_ ” 

The input of the line-level paired melody is formatted as follows: 

- “ _⟨_ bop _⟩_ Chinese/English song. bpm is _{bpm}._ Total _{num}_ lines. 

- The 1-st line: _⟨p_ 1 _⟩, d_ 1 _| ⟨_ rest _⟩, r_ 1 _| ⟨p_ 2 _⟩, d_ 2 _| ⟨_ rest _⟩, r_ 2 _· · · ||w_ 1 _w_ 2 _· · ·_ The 2-nd line: _· · · ⟨_ eop _⟩_ ” 

### **D.3 Ablation on Independent Lyric and Melody Training** 

To explore the impact of specialized datasets on our model’s learning, we conduct training exper- 

7122 



Figure 9: The visualization of learned pitch tokens and other tokens with different initialization methods. We use Principal Component Analysis (PCA) to reduce the dimensionality of the embeddings to 2 dimensions. 

|Pure-lyric|Pure-melody|MD _↓_|BS _↑_|
|---|---|---|---|
|✗|✗|2.59|0.603|
|✗|✓|2.29|0.618|
|✓|✗|2.44|0.645|
|✓|✓|2.12|0.662|



Table 8: Ablation study on pretraining datasets. ✗ denotes the exclusion of a specific dataset, while ✓ indicates its inclusion in the training. Paired data are used in all settings. 

iments using paired data combined with different pure-lyric and pure-melody datasets. Table 8 demonstrates that omitting both the pure-lyric and pure-melody datasets significantly reduces performance, highlighting the critical importance of foundational melodic and lyrical knowledge in the training stages. 

Integrating either dataset individually results in notable improvements across tasks. Specifically, the pure-lyric dataset mainly enhances performance in the lyric-related generation, while the pure-melody dataset significantly boosts melody generation. This finding aligns with the intuitive understanding that each dataset enhances the model’s comprehension of its respective modality. Moreover, using both types of datasets together yields the best results, demonstrating a synergistic effect. 

## **E Tuple Format Examples** 

During the pretraining stage, we introduce three types of data. We give examples of what each format looks like. As illustrated in Figure 10, we present Chinese and English instances of pure lyrics. The structure for pure melody is exemplified in Figure 11. For lyric-melody pairs, bilingual versions are showcased in Figure 12. 

## **F Baseline Construction** 

### **F.1 GPT** 

We invoke the GPT API to retrieve baseline results. We utilize a few-shot prompt to offer a template and instruct the model to follow suit. The pseudocode is illustrated in Figure 13. 

### **F.2 Open Source LLM** 

For the open-source LLM, we select the base model as a fair comparison for all candidates. The prompt for the LLM is structured as follows: 

“system messages: _Q_ 1 _→ A_ 1 _, Q_ 2 _→ A_ 2 _, Q_ 3 _→_ ” 

where system messages are the same as the one for GPT, _Q_ 1 _, Q_ 2 _,_ and _A_ 1 _, A_ 2 are examples of the tasks we want the model to perform. We instruct the model to generate _A_ 3 as the continuation of this prompt. 

## **G Case Study: Evaluating Well-Structured Song Generation** 

To better validate SongComposer’s ability to generate well-structured songs, we conducted a case study. Figures 14 and 15 present examples of textto-song generation in Chinese and English, respectively. We used different colored boxes to highlight phrase-level repetitions, different colored circles to mark motif-level repetitions, and underlines to indicate lyrical repetitions. 

In these cases, we can observe distinct differences in SongComposer’s handling of verses and choruses. Figure 14 clearly exhibits phrase-level repetitions, while Figure 15 demonstrates significant motifs. Notably, our lyrics harmonize with the melody, particularly in segments where the melody repeats, demonstrating semantic alignment. 

7123 

**English:** "<bol> English song. Total 17 lines.\n<boverse> The 1-th line:well angel morning sivanna\n The 2-th line:well ain't been gone too far\n The 3-th line:but heading out towards ponoma \n<eoverse>\n<bochorus> The 4-th line:where you won't be alone\n The 5-th line:where there's'is thrift store manager in a poke camadee \n The 6-th line:and a gas mask on his arm\n<eochorus>\n<boother> The 7-th line:brick layer\n<eoother>\n<bochorus> The 8-th line:with a hat down on his feet\n The 9-th line:i'll say no more\n The 10-th line:i won't lead no calvary \n The 11-th line:how long\n The 12-th line:will you disregard the heat\n The 13-th line:half beat\n The 14th line:it's no misnomer though\n The 15-th line:i've the feeling that i better go\n The 16-th line:so\n<eochorus>\n<booutro> The 17th line:i slide right out the door oh\n<eooutro>\n<eol>" 

**Chinese:** "<bol> Chinese song. Total 28 lines.\n<boverse> The 1-th line:北风在吹着清冷的街道\n The 2-th line:街灯在拉开长长的影 子\n The 3-th line: 走过的路想过的事\n The 4-th line: 仿佛越来越远越来越长\n The 5-th line: 越来越多越难以抛开 \n<eoverse>\n<boverse> The 6-th line:多少平淡日子以来的夜晚\n The 7-th line:你曾是我渴望拥有的期盼\n<eoverse>\n<boverse> The 8-th line:没有人能挽回时间的狂流\n The 9-th line:没有人能誓言相许永不分离\n<eoverse>\n<bochorus> The 10-th line:没有人 能挽回时间的狂流\n The 11-th line:没有人能了解聚散之间的定义\n The 12-th line:太多遗憾太多伤感\n<eochorus>\n<bochorus> The 13-th line:留在心中像一道狂流\n<eochorus>\n<boverse> The 14-th line:没有人能挽回时间的狂流\n The 15-th line:没有人能 誓言相许永不分离\n The 16-th line:是我的错是你错过\n The 17-th line:喔\n<eoverse>\n<bochorus> The 18-th line:没有人能挽回 时间的狂流\n The 19-th line:没有人能了解聚散之间的定义\n The 20-th line:太多遗憾太多伤感\n<eochorus>\n<boverse> The 21th line:留在心中像一道狂流\n<eoverse>\n<boverse> The 22-th line:多少平淡日子以来的夜晚\n The 23-th line:你曾是我渴望拥有 的企盼\n The 24-th line:没有人\n<eoverse>\n<bochorus> The 25-th line:没有人\n The 26-th line:没有人能了解\n The 27-th line:没 有人能了解\n The 28-th line:没有人\n<eochorus>\n<eol>" 

Figure 10: Two examples of lyric data in English and Chinese with phrase-level tokens. 

" <bom> bpm is 143. Total 15 lines.\n<boverse> The 1-th line:<70>, 14 | <rest>, 12 | <67>, 2 | <rest>, 16 | <67>, 2 | <70>, 31 | <72>, 20 | <67>, 30 | <65>, 18 | <rest>, 14 | <68>, 28 | <67>, 25 | <65>, 9\n The 2-th line:<65>, 38 | <63>, 5 | <rest>, 48 | <68>, 3 | <67>, 2 | <68>, 6 | <67>, 3 | <68>, 8 | <68>, 18 | <66>, 4 | <66>, 9 | <61>, 11 | <rest>, 40 | <61>, 20\n The 3-th line:<64>, 25 | <61>, 46 | <rest>, 38\n<eoverse>\n<bochorus> The 4-th line:<69>, 16 | <68>, 1 | <67>, 11 | <rest>, 67 | <68>, 9 | <68>, 9 | <68>, 9 | <70>, 16 | <67>, 22\n The 5-th line:<68>, 3 | <rest>, 54 | <74>, 24 | <75>, 11 | <75>, 11 | <71>, 27 | <72>, 19 | <67>, 35 | <68>, 13 | <rest>, 49 | <65>, 20\n The 6-th line:<74>, 3 | <79>, 10 | <75>, 6\n<eochorus>\n<bochorus> The 7-th line:<77>, 13 | <70>, 17 | <67>, 27 | <68>, 12 | <rest>, 79 | <70>, 76 | <rest>, 256 | <70>, 22\n <eochorus>\n <boverse> The 8-th line:<70>, 8 | <68>, 21 | <rest>, 11 | <70>, 22 | <rest>, 16 | <68>, 5 | <rest>, 82 | <70>, 21 | <67>, 11 | <65>, 34 | <rest>, 232\n<eoverse>\n<boverse> The 9-th line:<70>, 11 | <rest>, 12 | <67>, 19 | <67>, 4 | <70>, 33 | <72>, 30 | <67>, 28 | <65>, 21 | <rest>, 9 | <68>, 32 | <67>, 23 | <65>, 8 | <65>, 47 | <rest>, 45\n The 10-th line:<67>, 16 | <68>, 5 | <68>, 5 | <rest>, 108\n<eoverse>\n<bochorus> The 11-th line:<61>, 1 | <61>, 1 | <rest>, 72\n The 12-th line:<68>, 22 | <67>, 1 | <67>, 1 | <rest>, 69 | <67>, 7 | <68>, 6 | <68>, 3 | <67>, 3 | <69>, 7 | <70>, 16 | <67>, 3 | <68>, 3\n The 13-th line:<67>, 21 | <rest>, 51 | <74>, 22 | <75>, 19 | <71>, 25 | <72>, 19 | <67>, 22 | <rest>, 92\n The 14-th line:<67>, 34 | <70>, 25 | <65>, 25 | <67>, 35 | <rest>, 59\n<eochorus>\n<bochorus> The 15-th line:<75>, 12 | <75>, 28 | <70>, 16 | <68>, 6 | <68>, 6 | <68>, 6 | <68>, 6 | <68>, 6 | <rest>, 256\n<eochorus>\n<eom>" 

Figure 11: An example of pure melody data with phrase-level tokens. 

7124 

**English:** " <bop> English song. bpm is 94. Total 16 lines.\n<boverse> The 1-th line:<70>,6,and | <69>,8,you | <67>,9,don't | <69>,8,seem | <70>,7,to | <72>,12,to1 | <74>,10,to2 | <67>,30,understand\n The 2-th line:<69>,3,a | <65>,18,a1 | <rest>,14 | <69>,15,shame | <67>,8,you | <69>,9,seemed | <70>,8,an | <72>,12,honest | <72>,22,honest1 | <70>,18,man | <69>,19,man1 | <rest>,15\n The 3-th line:<70>,8,and | <69>,8,all | <67>,7,the | <69>,9,fears | <70>,8,you | <72>,12,hold | <74>,11,so | <67>,28,dear | <69>,4,dear1\n The 4-th line:<65>,17,will | <rest>,14 | <70>,5,will1 | <69>,9,turn | <67>,9,to | <69>,6,whisper | <70>,9,whisper1 | <72>,12,in | <72>,11,your | <72>,11,your1 | <70>,19,ear | <69>,8,ear1 | <rest>,25\n The 5-th line:<67>,2,and | <67>,2,you | <74>,7,know | <74>,6,what | <72>,6,they | <74>,6,say | <72>,4,might | <74>,13,hurt | <72>,10,you\n The 6-th line:<67>,2,and | <67>,4,you | <74>,4,know | <74>,2,that | <74>,4,it | <74>,7,means | <72>,3,so | <74>,6,much | <72>,13,much1 | <rest>,11\n The 7-th line:<70>,7,and | <69>,8,you | <67>,7,don't | <69>,8,even | <70>,8,even1 | <72>,11,feel | <67>,11,a | <72>,13,a1 | <70>,19,thing | <69>,24,thing1 | <rest>,10\n<eoverse>\n<bochorus> The 8-th line:<79>,14,i | <77>,15,am | <72>,9,falling | <72>,9,i | <74>,19,am | <79>,7,fading | <77>,16,fading1\n The 9-th line:<72>,17,i | <74>,17,have | <79>,7,lost | <77>,10,it | <72>,23,it1 | <72>,13,all | <74>,7,all1 | <70>,11,all2 | <72>,33,all3 | <rest>,18\n The 10-th line:<77>,99,and | <74>,6,you | <77>,6,you1 | <70>,14,you2 | <67>,16,don't | <rest>,133 | <77>,7,seem | <74>,5,the | <77>,19,the1 | <74>,5,the2 | <77>,7,lying | <74>,5,kind | <77>,6,kind1 | <74>,4,kind2 | <77>,22,kind3 | <74>,16,kind4 | <77>,20,kind5 | <74>,8,kind6 | <72>,3,kind7 | <70>,6,kind8 | <67>,6,kind9 | <rest>,62\n The 11-th line:<79>,8,i | <77>,10,i1 | <72>,5,am | <72>,25,falling | <75>,1,i | <75>,1,am | <75>,1,fading | <rest>,11\n The 12-th line:<79>,6,i | <77>,12,am | <72>,22,drowning | <72>,10,drowning1 | <rest>,13\n The 13-th line:<79>,6,help | <77>,14,me | <72>,21,to | <74>,15,breathe | <70>,8,breathe1 | <70>,7,breathe2 | <70>,7,breathe3 | <74>,1,breathe4 | <75>,6,breathe5 | <77>,7,breathe6 | <74>,17,breathe7 | <79>,5,breathe8\n The 14-th line:<79>,14,i | <77>,14,am | <72>,20,hurting | <74>,18,hurting1 | <79>,7,i | <77>,10,have | <72>,19,lost | <72>,8,it | <72>,10,all\n The 15-th line:<79>,6,i | <77>,13,i1 | <72>,2,am | <72>,17,losing\n<eochorus>\n<booutro> The 16-th line:<74>,17,help | <70>,8,me | <70>,7,me1 | <70>,7,to | <77>,15,to1 | <74>,44,breathe | <72>,11,breathe1 | <rest>,27 | <72>,3,breathe2 | <rest>,256\n<eooutro>\n<eop>" 

**Chinese:** " <bop> Chinese song. bpm is 113. Total 12 lines.\n<boverse> The 1-th line:<70>,27,风| <70>,12,烟| <67>,19,烟1 | <75>,20, 滚| <70>,30,滚1 | <72>,9,滚| <67>,9,滚1 | <65>,9,唱| <63>,11,唱1 | <rest>,13 | <65>,19,唱2 | <67>,7,唱3 | <70>,9,英| <65>,9,英1 | <63>,7,英2 | <60>,20,英3 | <58>,26,雄\n<eoverse>\n<boverse> The 2-th line:<63>,26,四| <65>,12,面| <67>,18, 面1 | <70>,20,面2 | <72>,8,面3 | <70>,8,面4 | <67>,20,面5 | <70>,24,面6 | <rest>,19 | <70>,27,面7 | <67>,9,面8 | <65>,19, 面9 | <63>,7,面10 | <65>,4,青| <65>,4,山| <65>,4,侧| <67>,20,耳| <67>,20,听| <67>,20,侧| <rest>,24 | <67>,1,耳| <67>,1,听| <67>,1,；\n The 3-th line:<67>,27,晴| <70>,9,天| <60>,9,响| <60>,9,雷| <63>,41,敲| <70>,19,金| <67>,21,鼓 | <rest>,17\n The 4-th line:<67>,13,大| <70>,10,海| <72>,18,扬| <77>,20,波| <77>,18,作| <74>,9,和| <72>,12,和1 | <70>,39,声| <rest>,26\n The 5-th line:<75>,36,人| <74>,18,民| <72>,37,战| <67>,28,士| <rest>,12 | <70>,38,驱| <72>,14,虎 | <70>,7,豹| <72>,9,豹1\n<eoverse>\n<boverse> The 6-th line:<72>,17,舍| <75>,14,生| <77>,22,忘| <79>,51,忘1 | <77>,4,死 | <75>,12,死1 | <67>,53,保| <70>,12,保1 | <rest>,8 | <72>,16,保2 | <77>,17,保3 | <75>,8,保4 | <77>,8,和| <72>,21,和1 | <70>,118,平| <rest>,256\n<eoverse>\n<boverse> The 7-th line:<74>,16,英| <72>,15,雄| <74>,15,的| <76>,3,的1 | <77>,26,鲜 | <69>,50,血| <72>,10,染| <76>,21,红| <74>,9,了| <72>,61,它| <rest>,17\n<eoverse>\n<bochorus> The 8-th line:<72>,13,为| <74>,13,什| <77>,8,么| <77>,8,大| <79>,45,地| <81>,13,春| <77>,14,春1 | <76>,15,春2 | <74>,15,常| <72>,15,在| <74>,62,在1 | <rest>,16\n<eochorus>\n<bochorus> The 9-th line:<69>,10,为| <72>,12,什| <74>,13,么| <77>,37,么1 | <74>,7, 战| <72>,6,战1 | <69>,13,战2 | <72>,25,旗| <74>,10,美| <62>,24,美1 | <65>,19,如| <67>,6,如1 | <69>,51,画| <rest>,15\n<eochorus>\n<bochorus> The 10-th line:<74>,9,英| <72>,12,雄| <74>,12,的| <77>,24,鲜| <69>,25,血| <69>,17,染 | <72>,7,红| <76>,17,红1 | <74>,8,了| <72>,52,它| <rest>,16\n The 11-th line:<72>,11,为| <74>,13,什| <77>,13,麽| <79>,37,大| <81>,12,地| <77>,16,春| <76>,9,春1 | <74>,12,常| <72>,14,常1 | <74>,48,在| <rest>,15\n The 12-th line:<74>,12,英| <77>,12,雄| <79>,13,的| <81>,50,生| <76>,36,命| <74>,10,命1 | <rest>,8 | <72>,12,命2 | <69>,6,命3 | <72>,6,开| <74>,12,鲜| <77>,13,鲜1 | <79>,17,鲜2 | <77>,6,鲜3 | <79>,10,鲜4 | <81>,103,花| <rest>,13 | <77>,209,花1 | <rest>,54\n<eochorus>\n<eop> " 

Figure 12: Two examples of lyric-melody pair data in English and Chinese with phrase-level tokens. 

|messages = [ {"role":"system", "content": f""" You serve as an efficient and meticulous<br>assistant in addressing the task of lyric and melody composition in song generation. The<br>final output is represented in a three-part set format, each consisting of a musical note,<br>the note's duration and the corresponding lyrics. Duration is represented with unit of<br>sixteenth note, with greater values indicating longer durations, the maximum is 256.<br>Higher numbers signify extended durations. Please diligently follow this convention<br>when providing your response and strictly align the pattern with the sample provided<br>below. """} ]<br>forsampleinfewshot_samples:<br>messages.append({"role":"user", "content":sample['question']})<br>messages.append({"role";"assistant", "content":sample['answer']})|
|---|



Figure 13: The prompt construction process for GPT-3.5/GPT-4, using few-shot in-context learning instructions. 

7125 



<!-- Start of picture text -->
Compose a Chinese song about two people sharing their dreams and sorrows,<br>and finding strength in their companionship.<br>verse[<br>] chorus[<br>]<br><!-- End of picture text -->

Figure 14: A text-to-song example in Chinese, featuring clear phrase-level repetitions highlighted with different colored boxes. 

7126 

Write an energetic English song about a powerful movement that shakes the world and inspires everyone to join in. 





<!-- Start of picture text -->
verse[<br>]chorus[<br>]<br><!-- End of picture text -->

Figure 15: A text-to-song example in English, featuring prominent motif-level repetitions marked with different colored circles. 

7127
