---
title: "Aligning Language Models for Lyric-to-Melody Generation with Rule-Based Musical Constraints"
authors: "Hao Meng, Siyuan Zheng, Shuran Zhou, Qiangqiang Wang, Yang Song"
year: 2026
venue: "ICASSP 2026"
source_url: "https://arxiv.org/abs/2604.18489"
pdf_url: "https://arxiv.org/pdf/2604.18489.pdf"
code_url: "https://arain233.github.io/AligningMelody-demo"
relevance_note: >
  This recent work aligns a language model with rule-based musical constraints using preference optimization. Constraints cover rhythm, vocal range, and lyric alignment, which are natural places to enforce Pansori mode membership and singer tessitura. It suggests a post-training route when a fully annotated Korean corpus is too small for training from scratch.
---

# **ALIGNING LANGUAGE MODELS FOR LYRIC-TO-MELODY GENERATION WITH RULE-BASED MUSICAL CONSTRAINTS** 

_Hao Meng_<sup>1</sup> _Siyuan Zheng_<sup>1</sup> 

_Shuran Zhou_<sup>1</sup> _Qiangqiang Wang_<sup>1</sup> _Yang Song_<sup>1</sup> 

1Zuoyebang Education Technology, Beijing, China 

_{_ menghao05, zhengsiyuan02, zhoushuran, wangqiangqiang, songyang _}_ @zuoyebang.com 

## **ABSTRACT** 

Large Language Models (LLMs) show promise in lyric-to-melody generation, but models trained with Supervised Fine-Tuning (SFT) often produce musically implausible melodies with issues like poor rhythm and unsuitable vocal ranges, a phenomenon we term ”constraint violation”. To address this, we propose a novel alignment framework that instills musical knowledge without human annotation. We define rule-based musical constraints to automatically generate a preference dataset from an SFT model’s outputs. The model is then aligned through a sequential process, first using Direct Preference Optimization (DPO) on paired preference data, followed by Kahneman-Tversky Optimization (KTO) on unpaired negative samples. Experimental results demonstrate that our aligned model substantially reduces rule violations and outperforms strong baselines in both objective and subjective evaluations, generating melodies with substantially improved musicality and coherence. An interactive demo with audio comparisons is available at https: //arain233.github.io/AligningMelody-demo. 

**_Index Terms_ —** Lyric-to-melody generation, large language models, preference alignment, musical constraints, direct preference optimization 

## **1. INTRODUCTION** 

The advent of Large Language Models (LLMs) has catalyzed a paradigm shift across numerous domains of artificial intelligence, from natural language understanding to complex reasoning [1]. In the realm of creative arts, LLMs are increasingly being leveraged for generative tasks, spanning from large-scale raw audio generation [2] to the composition of symbolic music [3, 4]. Lyric-to-melody generation, a core challenge in automatic songwriting, has emerged as a particularly promising application area, offering significant value from providing creative inspiration to both amateur enthusiasts and professional musicians. 

Moreover, with the rise of voice-based interaction, singing is becoming a crucial component for more expressive voice agents. Consequently, leading conversational AIs like Step-Audio [5], GLM-4Voice [6], and Doubao [7], have incorporated this capability. However, while these models can vocalize simple phrases, they often produce musically implausible or aesthetically unappealing melodies when faced with creative or complex lyrics. This highlights that high-fidelity generation requires a nuanced understanding of both linguistic semantics and musical structure [8]. 

Early approaches to this task often relied on encoder-decoder architectures, such as SongMASS [9], or template-based systems like TeleMelody [10, 11], which aimed to bridge the gap between lyrics and melody through intermediate representations. More recently, the powerful sequence modeling capabilities of LLMs have 

been directly applied to this problem. Models like SongComposer [3] and SongGLM [4] have demonstrated that by fine-tuning a pretrained LLM on lyric-melody pairs, it can learn to generate coherent melodies in an end-to-end, autoregressive manner. 

Despite these advances, the standard Supervised Fine-Tuning (SFT) paradigm has a critical limitation: it learns to imitate the statistical patterns in the training data but lacks robust adherence to musical principles. Consequently, SFT-based models often generate melodies with musically implausible artifacts, or constraint violations [8, 3]. These include monotonous pitch sequences, rhythmically awkward note durations, melodies that fall outside a comfortable human vocal range, or failures to correctly align lyrics with notes. Such flaws render the generated music unsuitable for realworld deployment, such as providing inspiration for musicians or powering interactive voice agents. 

Therefore, to move beyond simple imitation and correct these flaws, it is essential to introduce a subsequent alignment stage that refines the model’s output based on human or expert-defined musical preferences [12]. To steer model behavior towards human preferences, Reinforcement Learning from Human Feedback (RLHF) [13] has become a standard alignment technique. However, RLHF is notoriously complex and computationally expensive, and its reliance on large-scale human annotation creates a significant bottleneck [14]. This work posits that for domains where basic symboliclevel principles–such as constraints on pitch range, note duration, and vocal register–are well-defined, expert knowledge can be codified into deterministic rules, providing a scalable and cost-effective alternative to human feedback. 

We introduce a novel framework for aligning LLMs for lyric-tomelody generation using rule-based musical constraints. Our main contributions are: 

- A comprehensive set of five rule-based musical constraints that formalize fundamental principles of melody writing, targeting common failure modes of generative models. 

- A fully automated pipeline for generating a large-scale preference dataset. By using our rules to evaluate the SFT model’s outputs, we create both paired (winner, loser) and unpaired (loser-only) data without any human intervention. 

- A sequential alignment strategy that first applies Direct Preference Optimization (DPO) and then Kahneman-Tversky Optimization (KTO) to effectively learn from the entire spectrum of preference signals. 

Extensive experiments demonstrating that our method substantially reduces musical errors and achieves state-of-the-art performance on both objective and subjective metrics, validating the efficacy of rule-based alignment as a scalable and cost-effective paradigm for instilling domain-specific knowledge into generative models. 



<!-- Start of picture text -->
Preference Data Generation<br>Rule-based  Direct Preference<br>Musical  Optimization<br>Contraints (DPO)<br>带你去看天荒地老 Aligned<br>•  Format Constraint Paired data Lyric2Melody<br>•  Lyric Constraint Model<br>Supervised Kahneman-Tversky<br>•  Note Constraint<br>Pretrained LLM Fine-Tuning(SFT) OptimizAtion<br>•  Duration Constraint<br>(KTO)<br>•  Register Constraint<br>Unpaired data<br><!-- End of picture text -->

**Fig. 1** . The overall framework of our proposed method. An LLM is first fine-tuned via SFT. Then, a preference dataset is automatically generated by evaluating the SFT model’s outputs against a set of rule-based musical constraints. Finally, the model is aligned using a sequential DPO and KTO process. 

## **2. METHOD** 

## **2.1. Framework Overview** 

Our proposed framework aligns a pretrained LLM for high-quality lyric-to-melody generation through a three-stage process, as illustrated in Figure 1. 

**1. Supervised Fine-Tuning (SFT):** We begin with a pretrained LLM and fine-tune it on a large corpus of paired lyric-melody data. This initial stage equips the model with the fundamental ability to map lyrical input to a melodic output in the specified symbolic format. 

**2. Preference Data Generation:** The SFT model is then used to generate multiple melody candidates for a large, diverse set of unseen lyrics. Each generated melody is evaluated against our set of rule-based musical constraints. Based on this evaluation, we automatically construct a preference dataset containing both paired data (a rule-compliant ”winner” and a rule-violating ”loser”) and unpaired data (collections of rule-violating outputs for prompts where no compliant melody was generated). 

**3. Sequential Alignment:** Finally, we perform a post-training alignment phase on the SFT model. We employ a sequential optimization strategy that first refines the model with DPO [15] on the paired data and then further tunes it with KTO [16] on the unpaired negative samples. This process fine-tunes the model to prefer musically plausible outputs, resulting in our final aligned Lyric2Melody model. 

## **2.2. Symbolic Melody Representation** 

We adopt a human-readable and machine-parsable symbolic format to represent melodies, drawing inspiration from previous works [3]. A melody is tokenized into a sequence of note events delimited by _|_ . Each note event N is formally defined as a tuple _N_ = ( _l, p, d_ ), where _l_ represents the lyric syllable (or - for a melisma), _p_ is the MIDI pitch number, and _d_ is the note duration in milliseconds. This structured representation ensures a precise alignment between the lyrical content and the melodic contour, providing a clear and effective format for the language model to process and generate. 

## erated melodies. 

**1. Format Constraint:** This is a fundamental syntactic check to ensure the model’s output adheres to the defined symbolic representation. The output must be correctly parsable into a sequence of ‘(lyric, pitch, duration)‘ tuples. 

**2. Lyric Constraint:** The generated melody must accurately correspond to the input lyrics. Let _Lin_ = ( _w_ 1 _, w_ 2 _, . . . , wm_ ) be the sequence of words in the input lyric. Let _Lout_ be the sequence of non-melisma lyric tokens extracted from the generated output. This constraint requires that _Lout_ is a valid segmentation of _Lin_ . 

**3. Note Constraint (Monotony Avoidance):** To prevent musically uninteresting melodies dominated by a single pitch, we constrain the amount of consecutive note repetition. Let _P_ = ( _p_ 1 _, p_ 2 _, . . . , pn_ ) be the sequence of pitches in the generated melody. The constraint is satisfied if the ratio of consecutive identical pitches does not exceed a threshold _τnote_ : 



where I( _·_ ) is the indicator function. 

**4. Duration Constraint (Rhythmic Plausibility):** This rule ensures that note durations are rhythmically sensible and performable. It comprises two conditions: 

- **Note Length:** Each note duration _di_ must fall within a perceptually valid range: _dmin ≤ di ≤ dmax_ . This prevents notes from being too short to be heard or unnaturally long. 

- **Final Note Length:** The final note of a musical phrase typically has a longer, more conclusive duration. We enforce a separate, longer range for the final note’s duration, _dn_ . 

**5. Register Constraint (Vocal Range):** To ensure the generated melody is singable by an average person, all pitches must lie within a typical human vocal range. Let _P_ be the pitch sequence. The constraint requires: 



where [ _pmin, pmax_ ] is a predefined MIDI note range (e.g., C4 to C6). 

## **2.3. Rule-based Musical Constraints** 

To formalize musical common sense, we define five categories of constraints that target frequent and perceptually jarring errors in gen- 

## **2.4. Sequential Alignment with DPO and KTO** 

Our alignment strategy is designed to maximize the learning signal extracted from the automatically generated preference data. For 

**Table 1** . Objective evaluation of different Lyric-to-Melody <u>generation methods on English and Chinese test sets.</u> 

|**Method**||**English**|||**Chinese**||
|---|---|---|---|---|---|---|
||**PD(%)**_↑_|**DD(%)**_↑_|**MD**_↓_|**PD(%)**_↑_|**DD(%)**_↑_|**MD**_↓_|
|SongMASS|30.11|19.61|**1.87**|-|-|-|
|TeleMelody|30.08|31.51|3.41|25.08|35.09|3.25|
|TeleMelody(RelyMe)|31.27|30.99|3.32|27.59|34.70|3.29|
|SongComposer|31.58|31.44|3.31|30.79|33.68|3.11|
|**Proposed**|**32.37**|**37.11**|2.63|**33.94**|**43.44**|**2.58**|



a given input lyric _x_ , we generate _k_ candidate melodies. If this set contains at least one rule-compliant melody _yw_ (winner) and at least one rule-violating melody _yl_ (loser), we form a preference pair ( _x, yw, yl_ ) for DPO training. However, for some prompts, the SFT model may fail to generate any rule-compliant melodies. A DPO-only approach would discard these instances, wasting valuable data about the model’s failure modes. To address this, we collect these rule-violating outputs as an unpaired dataset of ”undesirable” responses _{yu}_ and use KTO to learn from them in a subsequent training stage. This sequential approach ensures data efficiency and robustly targets the model’s weaknesses. 

**Direct Preference Optimization (DPO):** DPO directly optimizes the policy model _πθ_ to satisfy preferences by maximizing the likelihood of preferred responses over dispreferred ones, without an explicit reward model [15]. The loss function is defined as: 

**Table 2** . Mean Opinion Score (MOS) evaluation for overall musical quality. GT refers to ground truth recordings. 

|**Method**|**MOS**_↑_|
|---|---|
|GT|3.50|
|SongMASS|3.18|
|TeleMelody|3.09|
|TeleMelody(RelyMe)|3.26|
|SongComposer|2.92|
|Step-Audio-TTS|3.19|
|**Proposed**|**3.42**|



## **3. EXPERIMENT** 



where _π_ ref is a frozen copy of the initial SFT model, _β_ is a hyperparameter controlling the deviation from the reference policy, and _σ_ is the logistic function. 

**Kahneman-Tversky Optimization (KTO):** KTO is an alignment method that learns from binary labels of ”desirable” or ”undesirable” generations, rather than explicit pairs [16]. Since our unpaired dataset _D_ unpaired consists solely of undesirable samples, we use the corresponding part of the KTO loss function to discourage the model from producing such outputs: 



where _yu_ is an undesirable (rule-violating) response. 

Our alignment process is iterative. We first fine-tune the SFT model using the DPO loss on the paired dataset _D_ paired. Subsequently, the resulting model is further trained using the KTO loss on the unpaired dataset _D_ unpaired. This sequential approach first refines the model’s preferences with high-quality paired data and then robustly discourages common failure modes using the broader set of unpaired negative examples. 

## **3.1. Experimental Setup** 

**Datasets:** Our training data for the SFT stage consists of approximately 800k Chinese and 500k English sentence-level lyric-melody pairs, aggregated from the SongComposer dataset and proprietary sources. For evaluation, we curated a test set of 1000 sentences (500 Chinese, 500 English) from the GTSinger dataset, ensuring no overlap with the training set. The preference dataset for alignment was generated by prompting the SFT model with 20k unseen lyrics in both languages. The resulting dataset consisted of approximately 90% paired data for DPO and 10% unpaired data for KTO. **Evaluation Metrics:** We evaluate the models using both objective and subjective metrics. 

- **Objective Metrics:** Following previous work [10], we use three symbolic metrics that compare generated melodies to ground-truth references: Pitch Distribution Similarity (PD, % _↑_ ), Duration Distribution Similarity (DD, % _↑_ ), and Melody Distance (MD, _↓_ ). PD and DD measure the cosine similarity of pitch and duration histograms, respectively, while MD uses Dynamic Time Warping (DTW) to compute the distance between pitch contours. We process the melodic metrics with relative normalization to enhance the fairness of the evaluation. 

- **Subjective Metrics:** We conducted a Mean Opinion Score (MOS) test. Melodies were synthesized into singing voice audio using a custom-trained vocoder. Ten volunteers with musical backgrounds rated the sampled 20 audio clips on a scale of 1 to 5 based on overall musical quality, including melodiousness and rhythmic appeal. 

**Baselines:** We compare our method against several state-of-the-art lyric-to-melody generation systems: SongMASS [9], TeleMelody [10], TeleMelody optimized based on RelyMe [11], and SongCom- 

**Table 3** . Ablation study of the alignment components on English and Chinese test sets. 

|**Method**||**English**|||**Chinese**||
|---|---|---|---|---|---|---|
||**PD(%)**_↑_|**DD(%)**_↑_|**MD**_↓_|**PD(%)**_↑_|**DD(%)**_↑_|**MD**_↓_|
|**Proposed**|**32.37**|37.11|**2.63**|**33.94**|**43.44**|**2.58**|
|DPO|31.22|37.25|2.77|30.83|40.98|2.87|
|KTO|31.62|**37.96**|2.77|28.64|40.53|3.10|
|SFT|30.42|36.46|2.95|27.00|40.02|3.12|



poser [3]. For the MOS evaluation, we also include the end-toend singing voice generation model Step-Audio-TTS [5] as a strong audio-domain baseline. 

**Implementation Details:** Our model is based on the Qwen2.5-0.5B pretrained LLM [17]. The SFT stage was run for 500,000 steps. For the alignment stage, we set the DPO/KTO scaling factor _β_ to 0.1 and used the Adam optimizer with a learning rate of 1 _×_ 10<sup>_−_6</sup> . All models were trained on 8 NVIDIA A800 GPUs. The vocoder for audio synthesis was trained on an internal high-quality singing dataset based on the TechSinger[18] architecture. 

## **3.2. Main Results** 

Table 1 presents the objective evaluation results. Our proposed method consistently outperforms all baselines on PD and DD for both English and Chinese, indicating that the generated melodies more closely match the pitch and rhythm characteristics of humancomposed music. It is worth noting that while SongMASS achieves the lowest MD on the English set, its significantly lower DD score suggests this may be an artifact of the DTW alignment algorithm rather than a reflection of superior rhythmic quality. Our model, in contrast, demonstrates a more balanced and robust performance across all metrics, highlighting its ability to generate melodies that are holistically closer to human compositions. This underscores the importance of the subjective MOS evaluation, which captures the integrated perceptual quality of the music. 

The results of the subjective MOS evaluation are shown in Table 2. This evaluation, which directly assesses perceptual quality, provides the most compelling evidence of our method’s effectiveness. Our proposed model achieves a MOS of 3.42, significantly surpassing all baseline methods. Notably, this score is very close to the ground truth (GT) audio, which received a score of 3.50, indicating that the melodies generated by our aligned model are perceived by human experts as being of nearly human-level quality. 

## **3.3. Ablation Studies and Analysis** 

To dissect the contributions of our sequential alignment strategy, we conducted an ablation study, the results of which are presented in Table 3. The full proposed method (SFT+DPO+KTO) achieves the best overall performance, confirming the synergistic benefit of our sequential alignment strategy. Both DPO-only and KTO-only alignment provide substantial improvements over the SFT baseline, demonstrating that both components are effective at enhancing musical quality. Interestingly, KTO alone yields the highest DD score, suggesting it is particularly effective at penalizing the rhythmically implausible durations that constitute a large portion of the unpaired negative data. However, the combination in our proposed model yields the best results, particularly in PD and MD, confirming the value of first refining preferences with DPO before robustly pruning failure modes with KTO. 



<!-- Start of picture text -->
2000 Method<br>SFT<br>1750 DPO<br>KTO<br>1500 PROPOSED<br>1250<br>1000<br>750<br>500<br>250<br>0<br>1 (Format) 2 (Lyric) 3 (Note) 4 (Duration) 5 (Register)<br>Rule Type<br>Violation Frequency<br><!-- End of picture text -->

**Fig. 2** . Frequency of rule violations on a held-out test set. Our proposed method substantially reduces violations across all rule types compared to the SFT baseline and ablated models. 

To directly verify that our alignment process successfully teaches the model to follow the specified musical rules, we analyzed the frequency of rule violations on a held-out set of lyrics. Figure 2 shows the violation counts for each rule category across different models. The SFT baseline commits a large number of errors, particularly for Duration and Register constraints. This is expected, as these rules define wide valid ranges (e.g., typical vocal range or acceptable note lengths), making it statistically probable for unconstrained generations to fall outside these boundaries. Both DPO and KTO individually reduce these violations, but our full proposed method achieves the most dramatic reduction across all five categories. This provides direct evidence that the improvements in objective and subjective scores are driven by the model’s learned adherence to fundamental musical principles. 

## **4. CONCLUSION** 

In this paper, we addressed the critical challenge of musical plausibility in LLM-based lyric-to-melody generation. We introduced a novel alignment framework that uses codified musical constraints to auto-generate preference data for a sequential DPO-KTO process. Our approach instills musical domain knowledge into the LLM, substantially reducing compositional errors and achieving state-of-theart results. Evaluations show the generated melodies are superior in symbolic metrics and human expert perception. This work validates the potential of rule-based alignment as a scalable and effective alternative to human feedback for developing specialized, high-quality models. Future work could explore expanding the rule set to encompass more complex harmonic and structural principles or enabling interactive rule definition for user-controllable melody generation. 

## **5. REFERENCES** 

- [1] Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al., “Language models are few-shot learners,” _Advances in neural information processing systems_ , vol. 33, pp. 1877–1901, 2020. 

- [2] Prafulla Dhariwal, Heewoo Jun, Christine Payne, Jong Wook Kim, Alec Radford, and Ilya Sutskever, “Jukebox: A generative model for music,” _arXiv preprint arXiv:2005.00341_ , 2020. 

- [3] Shuangrui Ding, Zihan Liu, Xiaowen Dong, Pan Zhang, Rui Qian, Conghui He, Dahua Lin, and Jiaqi Wang, “Songcomposer: A large language model for lyric and melody composition in song generation,” _arXiv preprint arXiv:2402.17645_ , 2024. 

- [4] Jiaxing Yu, Xinda Wu, Yunfei Xu, Tieyao Zhang, Songruoyao Wu, Le Ma, and Kejun Zhang, “Songglm: Lyric-to-melody generation with 2d alignment encoding and multi-task pretraining,” _arXiv preprint arXiv:2402.18107_ , 2024. 

- [5] Ailin Huang, Bingxin Li, Bruce Wang, Boyong Wu, Chao Yan, Chengli Feng, Heng Wang, Hongyu Zhou, Hongyuan Wang, Jingbei Li, et al., “Step-audio-aqaa: a fully end-toend expressive large audio language model,” _arXiv preprint arXiv:2506.08967_ , 2025. 

- [6] Aohan Zeng, Zhengxiao Du, Mingdao Liu, Kedong Wang, Shengmin Jiang, Lei Zhao, Yuxiao Dong, and Jie Tang, “Glm4-voice: Towards intelligent and human-like end-to-end spoken chatbot,” _arXiv preprint arXiv:2412.02612_ , 2024. 

   - [13] Paul F Christiano, Jan Leike, Tom Brown, Miljan Martic, Shane Legg, and Dario Amodei, “Deep reinforcement learning from human preferences,” _Advances in neural information processing systems_ , vol. 30, 2017. 

   - [14] Long Ouyang, Jeffrey Wu, Xu Jiang, Diogo Almeida, Carroll Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, et al., “Training language models to follow instructions with human feedback,” _Advances in neural information processing systems_ , vol. 35, pp. 27730– 27744, 2022. 

   - [15] Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D Manning, and Chelsea Finn, “Direct preference optimization: Your language model is secretly a reward model,” _Advances in Neural Information Processing Systems_ , vol. 36, 2023. 

   - [16] Kawin Ethayarajh, Winnie Xu, Niklas Muennighoff, Dan Jurafsky, and Douwe Kiela, “Kto: Model alignment as prospect theoretic optimization,” _arXiv preprint arXiv:2402.01306_ , 2024. 

   - [17] An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoran Wei, et al., “Qwen2. 5 technical report,” _arXiv preprint arXiv:2412.15115_ , 2024. 

   - [18] Wenxiang Guo, Yu Zhang, Changhao Pan, Rongjie Huang, Li Tang, Ruiqi Li, Zhiqing Hong, Yongqi Wang, and Zhou Zhao, “Techsinger: Technique controllable multilingual singing voice synthesis via flow matching,” in _Proceedings of the AAAI Conference on Artificial Intelligence_ , 2025, vol. 39, pp. 23978–23986. 

- [7] Ye Bai, Haonan Chen, Jitong Chen, Zhuo Chen, Yi Deng, Xiaohong Dong, Lamtharn Hantrakul, Weituo Hao, Qingqing Huang, Zhongyi Huang, et al., “Seed-music: A unified framework for high quality and controlled music generation,” _arXiv preprint arXiv:2409.09214_ , 2024. 

- [8] Ziwei Ji, Nayeon Lee, Rita Frieske, Tiezheng Yu, Dan Su, Yan Xu, Etsuko Ishii, Ye Jin Bang, Andrea Madotto, and Pascale Fung, “Survey of hallucination in natural language generation,” _ACM computing surveys_ , vol. 55, no. 12, pp. 1–38, 2023. 

- [9] Zhonghao Sheng, Kaitao Song, Xu Tan, Yi Ren, Wei Ye, Shikun Zhang, and Tao Qin, “Songmass: Automatic song writing with pre-training and alignment constraint,” in _Proceedings of the AAAI Conference on Artificial Intelligence_ , 2021, vol. 35, pp. 13798–13805. 

- [10] Zeqian Ju, Peiling Lu, Xu Tan, Rui Wang, Chen Zhang, Songruoyao Wu, Kejun Zhang, Xiang-Yang Li, Tao Qin, and Tie-Yan Liu, “Telemelody: Lyric-to-melody generation with a template-based two-stage method,” in _Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing_ , 2022, pp. 5426–5437. 

- [11] Chen Zhang, Luchin Chang, Songruoyao Wu, Xu Tan, Tao Qin, Tie-Yan Liu, and Kejun Zhang, “Relyme: Improving lyric-to-melody generation by incorporating lyric-melody relationships,” in _Proceedings of the 30th ACM International Conference on Multimedia_ , 2022, pp. 1047–1056. 

- [12] Daniel M Ziegler, Nisan Stiennon, Jeffrey Wu, Tom B Brown, Alec Radford, Dario Amodei, Paul Christiano, and Geoffrey Irving, “Fine-tuning language models from human preferences,” _arXiv preprint arXiv:1909.08593_ , 2019.
