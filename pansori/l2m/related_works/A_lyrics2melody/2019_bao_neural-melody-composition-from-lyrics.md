---
title: "Neural Melody Composition from Lyrics"
authors: "Hangbo Bao, Shaohan Huang, Furu Wei, Lei Cui, Yu Wu, Chuanqi Tan, Songhao Piao, Ming Zhou"
year: 2019
venue: "NLPCC 2019"
source_url: "https://arxiv.org/abs/1809.04318"
pdf_url: "https://arxiv.org/pdf/1809.04318.pdf"
code_url: "https://www.microsoft.com/en-us/research/publication/neural-melody-composition-from-lyrics/"
relevance_note: >
  This early lyrics-to-melody system jointly predicts notes and lyric-note alignment from text. Its two-encoder hierarchical decoder is a useful baseline for separating syllable structure from melodic realization. The aligned note sequence is conceptually close to a Pansori-to-DiffSinger score, although it does not model Korean modes or ornamentation.
---

# **Neural Melody Composition from Lyrics** 

**Hangbo Bao**<sup>1</sup><sup>_∗_</sup> **, Shaohan Huang**<sup>2</sup> **, Furu Wei**<sup>2</sup> **, Lei Cui**<sup>2</sup> **, Yu Wu**<sup>3</sup> **, Chuanqi Tan**<sup>3</sup> , **Songhao Piao**<sup>1</sup> , **Ming Zhou**<sup>2</sup> 

1School of Computer Science, Harbin Institute of Technology, Harbin, China 

2Microsoft Research, Beijing, China 

3State Key Laboratory of Software Development Environment, Beihang University, Beijing, China addf400@foxmail.com, _{_ shaohanh,fuwei,lecu,mingzhou _}_ @microsoft.com, wuyu@buaa.edu.cn, tanchuanqi@nlsde.buaa.edu.cn, piaosh@hit.edu.cn 

#### **Abstract** 

In this paper, we study a novel task that learns to compose music from natural language. Given the lyrics as input, we propose a melody composition model that generates lyricsconditional melody as well as the exact alignment between the generated melody and the given lyrics simultaneously. More specifically, we develop the melody composition model based on the sequence-to-sequence framework. It consists of two neural encoders to encode the current lyrics and the context melody respectively, and a hierarchical decoder to jointly produce musical notes and the corresponding alignment. Experimental results on lyrics-melody pairs of 18,451 pop songs demonstrate the effectiveness of our proposed methods. In addition, we apply a singing voice synthesizer software to synthesize the “singing” of the lyrics and melodies for human evaluation. Results indicate that our generated melodies are more melodious and tuneful compared with the baseline method. 



Figure 1: A fragment of a Chinese song “Drunken Concubine (new version)”. The blue rectangles indicate rests, some intervals of silence in a piece of melody. The red rectangles indicate the alignment between the lyrics and the melody, meaning a mapping from syllable of lyrics to musical notes. Pinyin indicates the syllables for each Chinese character. We can observe that the second Chinese character ‘ `恨` ’ (hate) aligns one note ‘E5’ and the last Chinese character ‘ `恋` ’ (love) aligns two notes ‘C5’ and ‘A4’ in melody, which describes the “one-to-many” relationship in the alignment between the lyrics and melody. 

## **Introduction** 

We study the task of melody composition from lyrics, which consumes a piece of text as input and aims to compose the corresponding melody as well as the exact alignment between generated melody and the given lyrics. Specifically, the output consists of two sequences of musical notes and lyric syllables<sup>1</sup> with two constraints. First, each syllable in the lyrics at least corresponds to one musical note in the melody. Second, a syllable in the lyrics may correspond to a sequence of notes, which increases the difficulty of this task. Figure 1 shows a fragment of a Chinese song. For instance, the last Chinese character ‘ `恋` ’ (love) aligns two notes ‘C5’ and ‘A4’ in the melody. 

There are several existing research works on generating lyrics-conditional melody (Ackerman and Loker 2017; Scirea et al. 2015; Monteith, Martinez, and Ventura 2012; Fukayama et al. 2010). These works usually treat the melody 

> _∗_ Contribution during internship at Microsoft Research. Copyright _⃝_ c 2019, Association for the Advancement of Artificial Intelligence (www.aaai.org). All rights reserved. 

1A syllable is a word or part of a word which contains a single vowel sound and that is pronounced as a unit. Chinese is a monosyllabic language which means words (Chinese characters) predominantly consist of a single syllable (https://en.wikipedia. org/wiki/Monosyllabic_language). 

composition task as a classification or sequence labeling problem. They first determine the number of musical notes by counting the syllables in the lyrics, and then predict the musical notes one after another by considering previously generated notes and corresponding lyrics. However, these works only consider the “one-to-one” alignment between the melody and lyrics. According to our statistics on 18,451 Chinese songs, 97 _._ 9% songs contains at least one syllable that corresponds to multiple musical notes (i.e. “one-to-many” alignment), thus the simplification may introduce bias into the task of melody composition. 

In this paper, we propose a novel melody composition model which can generate melody from lyrics and well handle the “one-to-many” alignment between the generated melody and the given lyrics. For the given lyrics as input, we first divide the input lyrics into sentences and then use our model to compose each piece of melody from the sentences one by one. Finally, we merge these pieces to a complete melody for the given lyrics. More specifically, it consists of two encoders and one hierarchical decoder. The first encoder encodes the syllables in current lyrics into an array of hidden vectors with a bi-directional recurrent neural network (RNN) and the second encoder leverages an attention mechanism to convert the context melody into a dynamic context 

vector with a two-layer bi-directional RNN. In the decoder, we employ a three-layer RNN decoder to produce the musical notes and the alignment jointly, where the first two layers are to generate the pitch and duration of each musical note and the last layer is to predict a label for each generated musical note to indicate the alignment. 

We collect 18,451 Chinese pop songs and generate the lyrics-melody pairs with precise syllable-note alignment to conduct experiments on our methods and baselines. Automatic evaluation results show that our model outperforms baseline methods on all the metrics. In addition, we leverage a singing voice synthesizer software to synthesize the “singing” of the lyrics and melodies and ask human annotators to manually judge the quality of the generated pop songs. The human evaluation results further indicate that the generated lyrics-conditional melodies from our method are more melodious and tuneful compared with the baseline methods. 

The contributions of our work in this paper are summarized as follows. 

- To the best of our knowledge, this paper is the first work to use end-to-end neural network model to compose melody from lyrics. 

- We construct a large-scale lyrics-melody dataset with 18,451 Chinese pop songs and 644,472 lyrics-contextmelody triples, so that the neural networks based approaches are possible for this task. 

- Compared with traditional sequence-to-sequence models, our proposed method can generate the exact alignment as well as the “one-to-many” alignment between the melody and lyrics. 

- The human evaluation verifies that the synthesized pop songs of the generated melody and input lyrics are melodious and meaningful. 

## **Preliminary** 

We first introduce some basic definitions from music theory and then give a brief introduction to our lyrics-melody parallel corpus. Table 1 lists some mathematical notations used in this paper. 

### **Concepts from Music Theory** 

Melody can be regarded as an ordered sequence of many musical notes. The basic unit of melody is the musical note which mainly consists of two attributes: pitch and duration. The pitch is a perceptual property of sounds that allows their ordering on a frequency-related scale, or more commonly, the pitch is the quality that makes it possible to judge sounds as “higher” and “lower” in the sense associated with musical melodies<sup>2</sup> . Therefore, we use a sequence of numbers to represent the pitch. For example, we represent ‘C5’ and ‘Eb6’ as 72 and 87 respectively based on the MIDI<sup>3</sup> . A rest is an 

2https://en.wikipedia.org/wiki/Pitch_ (music) 

3https://newt.phys.unsw.edu.au/jw/notes. html 

Table 1: Notations used in this paper 

|Notations|Description|
|---|---|
|_X_<br>|the sequence of syllables in given lyrics|
|_x_<sup>_j_</sup>|the_j_-th syllable in_X_|
|_M_<br>|the sequence of musical notes in context melody<br>|
|_m_<sup>_i_</sup><br><br>|the_i_-th musical note in_M_<br>|
|_m_<sup>_i_</sup><br>_pit_<sup>_, mi_</sup><br>_dur_|the pitch and duration of_m_<sup>_i_</sup>, respectively|
|_Y_<br>|the sequence of musical notes in predicted melody|
|_y_<sup>_i_</sup>|the_i_-th musical note in_Y_<br>|
|_y<i_<br><br><br>|the previously predicted musical notes_{y_<sup>1</sup>_, ..., y_<sup>_i−_1</sup>_}_in_Y_<br>|
|_y_<sup>_i_</sup><br>_pit_<sup>_, yi_</sup><br>_dur_<sup>_, yi_</sup><br>_lab_|the pitch, duration and label of_y_<sup>_i_</sup>, respectively<br>|
|_Pitch_|the pitch sequence comprised of each_y_<sup>_i_</sup><br>_pit_ <sup>in</sup><sup>_Y_</sup><br>|
|_Duration_|the duration sequence comprised of each_y_<sup>_i_</sup><br>_dur_ <sup>in</sup><sup>_Y_</sup><br>|
|_Label_<br>|the label sequence comprised of each_y_<sup>_i_</sup><br>_lab_ <sup>in</sup><sup>_Y_</sup>|
|_h_<sup>_j_</sup><br>_lrc_<br>|the_j_-th hidden state in output of lyrics encoder|
|_h_<sup>_i_</sup><br>_con_<br>_c_<sup>_i_</sup><br>|the_i_-th hidden state in output of context melody encoder<br>the dynamic context vector at time step_i_|
|_c_<sup>_i_</sup><br>_con_<br>_R_|the_i_-th melody context vector from context melody encoder<br>indicates the rest, specially|



|An example of a sheet music:<br>**~~~~**<br>**~~~~**<br>**~~~~**<br>**~~~~**<br>**~~~~**<br>**~~~~**<br>**~~~~**<br>**~~~~**<sup>**~~~~**</sup><br>**~~~~**<br>**~~~~**<br>**~~~~**<sup>**~~4~~**</sup>**~~4 ~~**<sup>**~~~~**</sup><br>**~~~~**<br>**E5**<br>**A4**<br>**A4**<br>**B4**<br>**D5**<br>**E4**<br>**G4**<br>**A4**<br>**C5**<br>**G4**<br>**E4**<br>rest<br>rest|**~~~~**<br>**D5**|**~~~~**<br>**~~~~**<br>**A4**<br>**C5**|**~~~~**<br>**~~~~**<br>**~~~~**<br>**C5**<br>**C5**<br>**G4**|**~~~~**<br>**A4**|
|---|---|---|---|---|
|**恨**<br>**爱**<br>**hèn**<br>**ài**<br>**茫**<br>**两**<br>**茫**<br>**máng**<br>**liǎng**<br>**máng**<br>**问**<br>**wèn**<br>Lyrics:<br>Pinyin:<br>It is so far away between love and hate            When do|**君**<br>**jūn**<br>you|**何**<br>**hé**<br>want to|**恋**<br>**时**<br>**liàn**<br>**shí**<br>fall in love|again|
|Lyrics-melody aligned data:|||||
|Pinyin<br>`ai<br>h`en<br>liˇang<br>m´ang<br>m´ang<br>w`en<br>Lyrics<br>`爱`<br>`恨`<br>`两`<br>`茫`<br>`茫`<br>`问`|j¯un<br>`君`|h´e<br>`何`|sh´ı<br>`时`|li`an<br>`恋`|
|_Pitch_<br>R A4<br>E5<br>D5 B4<br>A4 C5 A4<br>G4 E4 G4<br>R E4<br>_Duration_<br>1<br>4<br>1<br>4<br>1<br>4<br>1<br>8<br>1<br>8<br>1<br>8<br>1<br>16<br>1<br>16<br>1<br>8<br>1<br>8<br>1<br>2<br>1<br>4<br>1<br>4<br>_Label_<br>0 1<br>1<br>0 1<br>0 0<br>1<br>0 0 1<br>0 1|D5<br>1<br>4<br>1|C5 A4<br>1<br>8<br>1<br>8<br>0 1|<br>G4 C5<br>1<br>8<br>1<br>8<br>0 1|C5 A4<br>1<br>4<br>1<br>2<br>0 1|



Figure 2: An illustration for lyrics-melody aligned data. The _Pitch_ and the _Duration_ respectively represent the pitch and duration of each musical note. In addition, the _Label_ provides the information on alignment between the lyrics and melody. To be specific, a musical note is assigned with label 1 that denotes it is a boundary of the musical note subsequence aligned to the corresponding syllable otherwise it is assigned with label 0. Additionally, we always align the rests with their latter syllables. 

interval of silence in a piece of music and we use ‘ _R_ ’ to represent it and treat it as a special pitch. Duration is a particular time interval to describe the length of time that the pitch or tone sounds<sup>4</sup> , which is to judge how long or short a musical note lasts. 

### **Lyrics-Melody Parallel Corpus** 

Figure 2 shows an example of a lyrics-melody aligned pair with precise syllable-note alignment, where each Chinese character of the lyrics aligns with one or more notes in the melody. 

The generated melody consists of three sequences _Pitch_ , _Duration_ and _Label_ where the _Label_ sequence represents the alignment between melody and lyrics. We are able to re- 

4https://en.wikipedia.org/wiki/Duration_ (music) 



<!-- Start of picture text -->
0 1 1 0 1 0 1 0 1 Label<br>Label Layer<br>¼ ¼ ¼ ⅛ ⅛ ⅛ ⅛ ¼ ½ Duration<br>Duration Layer<br>𝑅 𝐸4 𝐷5 𝐶5 𝐴4 𝐺4 𝐶5 𝐶5 𝐴4 Pitch<br>Pitch Layer<br>Attention Melody Decoder<br>¼ ¼ ⅛ ½ Context Melody  Lyrics Encoder<br>... Encoder<br>𝑅 A 4 𝐸4 𝐺4<br>问 君 何 时 恋 Lyrics<br>... wèn jūn hé shí liàn Pinyin<br><!-- End of picture text -->

Figure 3: An illustration of Songwriter. The lyrics encoder and context melody encoder encode the syllables of given lyrics and the context melody into two arrays of hidden vectors, respectively. For decoding the _i_ -th musical note _y_<sup>_i_</sup> , Songwriter uses attention mechanism to obtain a context vector _c_<sup>_i_</sup> _con_<sup>fromthecontextmelodyencoder(greenarrows)andcountshowmany</sup> label 1 has been produced in previously musical notes to obtain _h_<sup>_j_</sup> _con_<sup>to represent the current syllable corresponding to</sup><sup>_yi_from</sup> the lyrics encoder (red arrows) to melody decoder. In melody decoder, the pitch layer and duration layer first predict the pitch _ypit_<sup>_i_and duration</sup><sup>_y_</sup> _dur_<sup>_i_of</sup><sup>_yi_, then the label layer predicts a label</sup><sup>_y_</sup> _lab_<sup>_i_for</sup><sup>_yi_to indicate the alignment.</sup> 

build the sheet music with them. _Pitch_ sequence represents the pitch of each musical note in melody and ‘ _R_ ’ represents the rest in _Pitch_ sequence specifically. Similarly, _Duration_ sequence represents the duration of each musical note in melody. _Pitch_ and _Duration_ consist of a complete melody but do not include information on the alignment between the given lyrics and corresponding melody. 

_Label_ contains the information of alignment. Each item of the _Label_ is labeled as one of _{_ 0 _,_ 1 _}_ to indicate the alignment between the musical note and the corresponding syllable in the lyrics. To be specific, a musical note is assigned with label 1 that denotes it is a boundary of the musical note sub-sequence, which aligned to the corresponding syllable, otherwise it is assigned with label 0. We can split the musical notes into the _n_ parts by label 1, where _n_ is the number of syllables of the lyrics, and each part is a musical note subsequence. Then we can align the musical notes to their corresponding syllables sequentially. Additionally, we always align the rests to their latter syllables. For instance, we can observe that the second rest aligns to the Chinese character ‘ `问` ’ (ask). 

## **Task Definition** 

Given lyrics as the input, our task is to generate the melody and alignment that make up a song with the lyrics. We can formally define this task as below: 

The input is a sequence _X_ = ( _x_<sup>1</sup> _, ..., x_<sup>_|X|_</sup> ) representing the syllables of lyrics. The output is a sequence _Y_ = 

( _y_<sup>1</sup> _, ..., y_<sup>_|Y |_</sup> ) representing the predicted musical notes for corresponding lyrics, where the _y_<sup>_i_</sup> = _{ypit_<sup>_i, y_</sup> _dur_<sup>_i, y_</sup> _lab_<sup>_i}_.In</sup> addition, the output sequence _Y_ should satisfy the following restriction: 



which restricts the generated melody can be exactly aligned with the given lyrics. 

## **Approach** 

In this section, we present the end-to-end neural networks model, termed as **Songwriter** , to compose a melody which aligns exactly to the given input lyrics. Figure 3 provides an illustration of Songwriter. 

### **Overview** 

Given lyrics as the input, we first divide the lyrics into sentences and then use Songwriter to compose each piece of the melody sentence by sentence. For each sentence in lyrics, Songwriter takes the syllables in the sentence lyrics and the context melody, which are some previous predicted musical notes, as input and then predicts a piece of melody. When the last piece of melody has been predicted, we merge these pieces of melody to make a complete song with the given lyrics. This procedure can be considered as a sequence generation problem with two sequences as input, syllables of the current lyrics _X_ and the context melody _M_ . We develop 

our melody composition model based on a modified RNN encoder-decoder (Cho et al. 2014a) to support multiple sequences as input. 

Songwriter employs two neural encoders, lyrics encoder and context melody encoder, to respectively encode the syllables of the current lyrics _X_ and the context melody _M_ , and leverages a hierarchical melody decoder to produce musical notes and the alignment _Y_ . To be specific, the lyrics encoder and context melody encoder encode _X_ and _M_ into two arrays of hidden vectors, respectively. At the time step _i_ , melody decoder obtains a context vector _c_<sup>_i_</sup> _con_<sup>fromthe</sup> context melody encoder and a hidden vector _h_<sup>_j_</sup> _lrc_<sup>fromthe</sup> lyrics encoder to produce the _i_ -th musical note _y_<sup>_i_</sup> . _c_<sup>_i_</sup> _con_<sup>is</sup> computed dynamically by the attention mechanism from the output of the context melody encoder. _h_<sup>_j_</sup> _lrc_<sup>isoneofout-</sup> put hidden vectors of the lyrics encoder, which represents the _j_ -th syllable _x_<sup>_j_</sup> in the current lyrics. In the melody decoder, which is a three-layer RNN, the pitch layer and duration layer first predict the pitch _ypit_<sup>_i_and duration</sup><sup>_y_</sup> _dur_<sup>_i_, then</sup> the label layer predicts a label _ylab_<sup>_i_of</sup><sup>_yi_to indicate the align-</sup> ment. 

### **Gated Recurrent Units** 

We use Gated Recurrent Unit (GRU) (Cho et al. 2014b) instead of basic RNN. We describe the mathematical model of the GRU as follows: 



where **Whz** , **Wxz** , **bz** , **Whr** , **Wxr** , **br** , **Wh** , **Wx** and **b** are parameters to be learned in GRU, _◦_ is an element-wise multiplication, _σ_ ( _·_ ) is a logistic sigmoid function, _r_<sup>_i_</sup> and _z_<sup>_i_</sup> are the gates and _h_<sup>_i_</sup> is the hidden state at time step _i_ . 

### **Lyrics Encoder** 

We use a bi-directional RNN (Schuster and Paliwal 1997) built by two GRUs to encode the syllables of lyrics which concatenates the syllable feature embedding and word embedding as input _X_ = _{x_<sup>1</sup> _, ..., x_<sup>_|X|_</sup> _}_ to the GRU encoders: 



Then, the lyrics encoder outputs an array of hidden vectors _{h_<sup>1</sup> _lrc_<sup>_, ..., h|_</sup> _lrc_<sup>_X|}_to represent the information of each syllable</sup> in the lyrics. 

### **Context Melody Encoder** 

We use the context melody encoder to encode the context melody _M_ = _{m_<sup>1</sup> _, ..., m_<sup>_|M|_</sup> _}_ . The encoder is a two-layer 

RNN that encodes pitch, duration and label of a musical note respectively at each time step. Each layer is a bi-directional RNN which is built by two GRUs. For the first layer, we describe the forward directional GRU and the backward directional GRU at time step _i_ as follows: 



where _m_<sup>_i_</sup> _pit_<sup>isthepitchattributeof</sup><sup>_i_-thnote</sup><sup>_mi_.Then,we</sup> concatenate them into one vector: 



The bottom layer encodes the output of the first layer and the duration attribute of melody. The employment can be described as follows: 



We concatenate the two output arrays of vectors to an array of vectors to represent the context melody sequence: 



### **Melody Decoder** 

The decoder predicts the next note _y_<sup>_i_</sup> from all previously predicted notes _{y_<sup>1</sup> _, ..., y_<sup>_i−_1</sup> _}_ ( _y<i_ , for short), the context musical notes _M_ = _{m_<sup>1</sup> _, ..., m_<sup>_|M|_</sup> _}_ and the syllables _X_ = _{x_<sup>1</sup> _, ..., x_<sup>_|X|_</sup> _}_ of given lyrics. We define the conditional probability when decoding _i_ -th note as follows: 





We use a three-layer RNN as decoder to respectively decode the pitch, duration and label of a musical note at each time step. We define the conditional probabilities of each layer in the decoder: 





where _gp_ ( _·_ ), _gd_ ( _·_ ) and _gl_ ( _·_ ) are nonlinear functions that output the probabilities of _ypit_<sup>_i_,</sup><sup>_y_</sup> _dur_<sup>_i_and</sup><sup>_y_</sup> _lab_<sup>_i_respectively.</sup> 

_s_<sup>_i_</sup> _pit_<sup>,</sup><sup>_s_</sup> _dur_<sup>_i_and</sup><sup>_si_</sup> _lab_<sup>are respectively the corresponding hidden</sup> states of each layer. _c_<sup>_i_</sup> is a dynamic context vector representing the _M_ and _X_ . We introduce the employment of _c_<sup>_i_</sup> before _s_<sup>_i_</sup> _pit_<sup>,</sup><sup>_s_</sup> _dur_<sup>_i_and</sup><sup>_si_</sup> _lab_<sup>:</sup> 



where _c_<sup>_i_</sup> _con_<sup>is a context vector from context melody encoder</sup> and _h_<sup>_j_</sup> _lrc_<sup>isoneofoutputhiddenvectorsoflyricsencoder,</sup> which represent the _xj_ that should be aligned to the current predicting _y_<sup>_i_</sup> . In particular, we set _c_<sup>_i_</sup> _con_<sup>asazerovectorif</sup> there is no context melody as input. From our representation method for lyrics-melody aligned pairs, it is not difficult to understand how to get the _x_<sup>_j_</sup> that _y_<sup>_i_</sup> should be aligned to: 



_c_<sup>_i_</sup> _con_<sup>isrecomputedateachstepbyalignmentmodel(Bah-</sup> danau, Cho, and Bengio 2014) as follows: 



where _h_<sup>_t_</sup> _con_<sup>is one hidden vector from the output of melody</sup> encoder and the weight _αi,t_ is computed by: 



where **va** , **Wa** and **Ua** are learnable parameters. Finally, we obtain the _c_<sup>_i_</sup> and then employ the _s_<sup>_i_</sup> _p_<sup>,</sup><sup>_s_</sup> _d_<sup>_i_,</sup><sup>_si_</sup> _l_<sup>and</sup><sup>_si_as follows:</sup> 





### **Objective Function** 

Given a training dataset with _n_ lyrics-context-melody = = triples _D {X_<sup>(</sup><sup>_i_)</sup> _, M_<sup>(</sup><sup>_i_)</sup> _, Y_<sup>(</sup><sup>_i_)</sup> _}_<sup>_n_</sup> _i_ =1<sup>,where</sup><sup>_X_(</sup><sup>_i_)</sup> _{x_<sup>(</sup><sup>_i_)1</sup> _, ..., x_<sup>(</sup><sup>_i_)</sup><sup>_|X_(</sup><sup>_i_)</sup><sup>_|_</sup> _}_ , _M_<sup>(</sup><sup>_i_)</sup> = _{m_<sup>(</sup><sup>_i_)1</sup> _, ..., m_<sup>(</sup><sup>_i_)</sup><sup>_|M_(</sup><sup>_i_)</sup><sup>_|_</sup> _}_ and _Y_<sup>(</sup><sup>_i_)</sup> = _{y_<sup>(</sup><sup>_i_)1</sup> _, ..., y_<sup>(</sup><sup>_i_)</sup><sup>_|Y_(</sup><sup>_i_)</sup><sup>_|_</sup> _}_ . In addition, _∀_ ( _i, j_ ), _y_<sup>(</sup><sup>_i_)</sup><sup>_j_</sup> = ( _ypit_<sup>(</sup><sup>_i_)</sup><sup>_j, y_</sup> _dur_<sup>(</sup><sup>_i_)</sup><sup>_j, y_</sup> _lab_<sup>(</sup><sup>_i_)</sup><sup>_j_). Our training objective is to minimize the</sup> negative log likelihood loss _L_ with respect to the learnable model parameter _θ_ : 



## **Experiments** 

### **Dataset** 

We crawled 18,451 Chinese pop songs, which include melodies with the duration over 800 hours in total, from an online Karaoke app. Then preprocess the dataset with rules as described in Zhu et al. (2018) to guarantee the reliability of the melodies. For each song, we convert the melody to C major or A minor that can keep all melodies in the same tune and we set BPM (Beats Per Minute) to 60 to calculate the duration of each musical note in the melody. We further divide the lyrics into sentences with their corresponding musical notes as lyrics-melody pairs. Besides, we set a window size as 40 to the context melody and use the previously musical notes as the context melody for each lyrics-melody pair to make up lyrics-context-melody triples. Finally, we obtain 644,472 triples to conduct our experiments. We randomly choose 5% songs for validating, 5% songs for testing and the rest of them for training. 

### **Baselines** 

As melody composition task can generally be regarded as a sequence labeling problem or a machine translation problem, we select two state-of-the-art models as baselines. 

- **CRF** A modified sequence labeling model based on CRF (Lafferty, McCallum, and Pereira 2001) which contains two layers for predicting _Pitch_ and _Duration_ , respectively. For “one-to-many” relationships, this model uses some special tags to represent a series of original tags. For instance, if a syllable aligns two notes ‘C5’ and ’A4’, we use a tag ‘C5A4’ to represent them. 

- **Seq2seq** A modified attention based sequence to sequence model which contains two encoders and one decoder. Compared with Songwriter, Seq2seq uses attention mechanism (Bahdanau, Cho, and Bengio 2014) to capture information on the given lyrics. Seq2seq may not guarantee the alignment between the generated melody and syllables in given lyrics. To avoid this problem, Seq2seq model stops predicting when the number of the label 1 in predicted musical notes is equal to the number of syllables in the given lyrics. 

### **Implementation** 

**Model Size** For all the models used in this paper, the number of recurrent hidden units is set to 256. In the context melody encoder and melody decoder, we treat the _pitch_ , _duration_ , and _label_ as tokens and use word embedding to represent them with 128, 128, and 64 dimensions, respectively. In the lyrics encoder, we use GloVe (Pennington, Socher, and Manning 2014) to pre-train a char-level word embedding with 256 dimensions on a large Chinese lyrics corpus and use Pinyin<sup>5</sup> as the syllable features with 128 dimensions. 

**Parameter Initialization** We use two linear layers with the last backward hidden states of the context melody encoder to respectively initialize the hidden states of the pitch 

5https://en.wikipedia.org/wiki/Pinyin 

<u>Table 2: Automatic evaluation results</u> 

||||||Teacher|-forcing|||||Samp|ling|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
||||Pitch|||Duration|||Label||||
||PPL|P|R|F1|P|R|F1|P|R|F1|BLEU|DW|
|CRF|/|41.23|42.02|40.98|49.82|53.12|50.84|/|/|/|2.02|25.53|
|Seq2seq|2.21|54.76|55.01|54.56|64.66|67.88|65.33|93.14|93.06|92.60|3.96|37.04|
|**Songwriter**|**2.01**|**63.23**|**63.24**|**62.90**|**69.18**|**71.28**|**69.69**|**93.54**|**93.61**|**93.31**|**6.63**|**38.31**|



layer and duration layer in the melody decoder in Songwriter and Seq2seq. We use zero vectors to initialize the hidden states in the lyrics encoder and context melody encoder. 

**Training** We use Adam (Diederik P. Kingma 2015) with an initial learning rate of 0 _._ 001 and an exponential decay rate of 0 _._ 9999 as the optimizer to train our models with batch size as 64, and we use the cross entropy as the loss function. 

### **Automatic evaluation** 

We use two modes to evaluate our model and baselines. 

- **Teacher-forcing** : As in (Roberts et al. 2018), models use the ground truth as input for predicting the next-step at each time step. 

- **Sampling** Models predict the melody from given lyrics without any ground truth. 

- **Metrics** We use the _F_ 1 score to the automatic evaluation from Roberts et al. (2018). Additionally, we select three automatic metrics for our evaluation as follows. _•_ **Perplexity (PPL)** This metric is a standard evaluation measure for language models and can measure how well a probability model predicts samples. Lower PPL score is better. 

- **(weighted) Precision** , **Recall** and **F1**<sup>6</sup> These metrics measure the performance of predicting the different attributes of the musical notes. 

- **BLEU** This metric (Papineni et al. 2002) is widely used in machine translation. We use it to evaluate our predicted pitch. Higher BLEU score is better. 

- **Duration of Word (DW)** This metric checks the sum of the duration of all notes which aligned to one word is equal to the ground truth. Higher DW score is better. 

**Results** The results of the automatic evaluation are shown in Table 2. We can see that our proposed method outperforms all models in all metrics. As Songwriter performs better than Seq2seq, it shows that the exact information of the syllables (Eq. (22)) can enhance the quality of predicting the corresponding musical notes relative to attention mechanism in traditional Seq2seq models. In addition, the CRF model demostrates lower performance in all metrics. In CRF 

> 6We calculate these metrics by scikit-learn with the parameter average set as ‘weighted’: http://scikit-learn.org/ stable/modules/classes.html#module-sklearn. metrics 

model, we use a special tag to represent multiple musical notes if a syllable aligns more than one musical note, which will produce a large number of different kinds of tags and result in the CRF model is difficult to learn from the sparse data. 

### **Human evaluation** 

Similar to the text generation and dialog response generation (Zhang and Lapata 2014; Schatzmann, Georgila, and Young 2005), it is challenging to accurately evaluate the quality of music composition results with automatic metrics. To this end, we invite 3 participants as human annotators to evaluate the generated melodies from our models and the ground truth melodies of human creations. We randomly select 20 lyrics-melody pairs, the average duration of each melody approximately 30 seconds, from our testing set. For each selected pair, we prepare three melodies, ground truth of human creations and the generated results from Songwriter and Seq2seq. Then, we synthesized all melodies with the lyrics by NiaoNiao<sup>7</sup> using default settings for the generated songs and ground truth, which is to eliminate the influences of other factors of singing. As a result, we obtain 3 (annotators) _×_ 3 (melodies) _×_ 20 (lyrics) samples in total. The human annotations are conducted in a blind-review mode, which means that human annotators do not know the source of the melodies during the experiments. 

**Metrics** We use the metrics from previous work on human evaluation for music composition as shown below. We also include an _emotion_ score to measure the relationship between the generated melody and the given lyrics. The human annotators are asked to rate a score from 1 to 5 after listening to the songs. Larger scores indicate better quality in all the three metrics. 

- **Emotion** Does the melody represent the emotion of the lyrics? 

- **Rhythm** (Zhu et al. 2018; Watanabe et al. 2018) When listening to the melody, are the duration and pause of words natural? 

- **Overall** (Watanabe et al. 2018) What is the overall score of the melody? 

> 7A singing voice synthesizer software which can synthesize Chinese song, http://www.dsoundsoft.com/product/ niaoeditor/ 

Table 3: Human evaluation results in blind-review mode 

|Model|Overall|Emotion|Rhythm|
|---|---|---|---|
|Seq2seq|3.28|3.52|2.66|
|**Songwriter**|**3.83**|**3.98**|**3.52**|
|Human|4.57|4.50|4.17|



**Results** Table 3 shows the human evaluation results. According to the results, Songwriter outperforms Seq2seq in all metrics, which indicates its effectiveness over the Seq2seq baseline. On the “Rhythm” metrics, human annotators give significantly lower scores to Seq2seq than Songwriter, which shows that the generated melodies from Songwriter are more natural on the pause and duration of words than the ones generated by Seq2seq. The results further suggest that using the exact information of syllables (Eq. (22)) is more effective than the soft attention mechanism in traditional Seq2seq models in the melody composition task. We can also observe from Table 3 that the gaps between the system generated melodies and the ones created by human are still large on all the three metrics. It remains an open challenge for future research to develop better algorithms and models to generate melodies with higher quality. 

## **Related Work** 

A variety of music composition works have been done over the last decades. Most of the traditional methods compose music based on music theory and expert domain knowledge. Chan, Potter, and Schubert (2006) design rules from music theory to use music clips to stitch them together in a reasonable way. With the development of machine learning and the increase of public music data, data-driven methods such as Markov chains model (Pachet and Roy 2011) and graphic model (Pachet, Papadopoulos, and Roy 2017) have been introduced to compose music. 

Recently, deep learning has been revealed the potentials for musical creation. Most of these deep learning approaches use the recurrent neural network (RNN) to compose the music by regarding as a sequence. The MelodyRNN (Waite 2016) model, proposed by Google Brain Team, uses looking back RNN and attention RNN to capture the long-term dependency of melody. Chu, Urtasun, and Fidler (2016) propose a hierarchical RNN based model which additionally incorporates knowledge from music theory into the representation to compose not only the melody but also the drums and chords. Some recent works have also started exploring various generative adversarial networks (GAN) models to compose music (Mogren 2016; Yang, Chou, and Yang 2017; Dong et al. 2017). Brunner et al. (2018) design recurrent variational autoencoders (VAEs) with a hierarchical decoder to reproduce short musical sequences. 

Generating a lyrics-conditional melody is a subset of music composition but under more restrictions. Early works first determine the number of musical notes by counting the syllables in lyrics and then predict the musical notes one after another by considering previously generated notes and corresponding lyrics. Fukayama et al. (2010) use dy- 

namic programming to compute a melody from Japanese lyrics, the calculation needs three human well-designed constraints. Monteith, Martinez, and Ventura (2012) propose a melody composition pipeline for given lyrics. For each given lyrics, it first generates hundreds of different possibilities for rhythms and pitches. Then it ranks these possibilities with a number of different metrics in order to select a final output. Scirea et al. (2015) employ Hidden Markov Models (HMM) to generate rhythm based on the phonetics of the lyrics already written. Then a harmonical structure is generated, followed by generation of a melody matching the underlying harmony. Ackerman and Loker (2017) design a co-creative automatic songwriting system ALYSIA base on machine learning model using random forests, which analyzes the lyrics features to generate one note at a time for each syllable. 

## **Conclusion and Future Work** 

In this paper, we propose a lyrics-conditional melody composition model which can generate melody and the exact alignment between the generated melody and the given lyrics. We develop the melody composition model under the encoder-decoder framework, which consists of two RNN encoders, lyrics encoder and context melody encoder, and a hierarchical RNN decoder. The lyrics encoder encodes the syllables of current lyrics into a sequence of hidden vectors. The context melody leverages an attention mechanism to encode the context melody into a dynamic context vector. In the decoder, it uses two layers to produce musical notes and another layer to produce alignment jointly. Experimental results on our dataset, which contains 18,451 Chinese pop songs, demonstrate our model outperforms baseline models. Furthermore, we leverage a singing voice synthesizer software to synthesize “singing” of the lyrics and generated melodies for human evaluation. Results indicate that our generated melodies are more melodious and tuneful. For future work, we plan to incorporate the emotion and the style of lyrics to compose the melody. 

## **References** 

Ackerman, M., and Loker, D. 2017. Algorithmic songwriting with alysia. In _International Conference on Evolutionary and Biologically Inspired Music and Art_ , 1–16. Springer. 

Bahdanau, D.; Cho, K.; and Bengio, Y. 2014. Neural machine translation by jointly learning to align and translate. _CoRR_ abs/1409.0473. 

Brunner, G.; Konrad, A.; Wang, Y.; and Wattenhofer, R. 2018. Midi-vae: Modeling dynamics and instrumentation of music with applications to style transfer. In _Proc. Int. Society for Music Information Retrieval Conf_ . 

Chan, M.; Potter, J.; and Schubert, E. 2006. Improving algorithmic music composition with machine learning. In _Proceedings of the 9th International Conference on Music Perception and Cognition, ICMPC_ . 

Cho, K.; van Merrienboer, B.; Gulcehre, C.; Bahdanau, D.; Bougares, F.; Schwenk, H.; and Bengio, Y. 2014a. Learning phrase representations using rnn encoder–decoder for statistical machine translation. In _Proceedings of the 2014 Conference on Empirical_ 

_Methods in Natural Language Processing (EMNLP)_ , 1724–1734. Doha, Qatar: Association for Computational Linguistics. 

Cho, K.; van Merrienboer, B.; G¨ulc¸ehre, C¸ .; Bahdanau, D.; Bougares, F.; Schwenk, H.; and Bengio, Y. 2014b. Learning phrase representations using RNN encoder-decoder for statistical machine translation. In _Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing, EMNLP 2014, October 25-29, 2014, Doha, Qatar, A meeting of SIGDAT, a Special Interest Group of the ACL_ , 1724–1734. 

Chu, H.; Urtasun, R.; and Fidler, S. 2016. Song from pi: A musically plausible network for pop music generation. _arXiv preprint arXiv:1611.03477_ . 

Diederik P. Kingma, J. B. 2015. Adam: A method for stochastic optimization. _In Proceedings of the International Conference on Learning Representations (ICLR)_ . 

model. In _Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long Papers)_ , volume 1, 163–172. 

Yang, L.-C.; Chou, S.-Y.; and Yang, Y.-H. 2017. Midinet: A convolutional generative adversarial network for symbolic-domain music generation. _arXiv preprint arXiv:1703.10847_ . 

Zhang, X., and Lapata, M. 2014. Chinese poetry generation with recurrent neural networks. In _EMNLP_ , 670–680. 

Zhu, H.; Liu, Q.; Yuan, N. J.; Qin, C.; Li, J.; Zhang, K.; Zhou, G.; Wei, F.; Xu, Y.; and Chen, E. 2018. Xiaoice band: A melody and arrangement generation framework for pop music. In _Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining_ , 2837–2846. ACM. 

Dong, H.-W.; Hsiao, W.-Y.; Yang, L.-C.; and Yang, Y.-H. 2017. Musegan: Symbolic-domain music generation and accompaniment with multi-track sequential generative adversarial networks. _arXiv preprint arXiv:1709.06298_ . 

Fukayama, S.; Nakatsuma, K.; Sako, S.; Nishimoto, T.; and Sagayama, S. 2010. Automatic song composition from the lyrics exploiting prosody of the japanese language. In _Proc. 7th Sound and Music Computing Conference (SMC)_ , 299–302. 

Lafferty, J.; McCallum, A.; and Pereira, F. C. 2001. Conditional random fields: Probabilistic models for segmenting and labeling sequence data. 

Mogren, O. 2016. C-rnn-gan: Continuous recurrent neural networks with adversarial training. _arXiv preprint arXiv:1611.09904_ . Monteith, K.; Martinez, T. R.; and Ventura, D. 2012. Automatic generation of melodic accompaniments for lyrics. In _ICCC_ , 87–94. Pachet, F., and Roy, P. 2011. Markov constraints: steerable generation of markov sequences. _Constraints_ 16(2):148–172. 

Pachet, F.; Papadopoulos, A.; and Roy, P. 2017. Sampling variations of sequences for structured music generation. In _Proceedings of the 18th International Society for Music Information Retrieval Conference (ISMIR’2017), Suzhou, China_ , 167–173. 

Papineni, K.; Roukos, S.; Ward, T.; and Zhu, W.-J. 2002. Bleu: a method for automatic evaluation of machine translation. In _Proceedings of the 40th annual meeting on association for computational linguistics_ , 311–318. Association for Computational Linguistics. 

Pennington, J.; Socher, R.; and Manning, C. 2014. Glove: Global vectors for word representation. In _Proceedings of the 2014 conference on empirical methods in natural language processing (EMNLP)_ , 1532–1543. 

Roberts, A.; Engel, J.; Raffel, C.; Hawthorne, C.; and Eck, D. 2018. A hierarchical latent vector model for learning long-term structure in music. _arXiv preprint arXiv:1803.05428_ . 

Schatzmann, J.; Georgila, K.; and Young, S. 2005. Quantitative evaluation of user simulation techniques for spoken dialogue systems. In _6th SIGdial Workshop on DISCOURSE and DIALOGUE_ . Schuster, M., and Paliwal, K. 1997. Bidirectional recurrent neural networks. _Trans. Sig. Proc._ 45(11):2673–2681. Scirea, M.; Barros, G. A.; Shaker, N.; and Togelius, J. 2015. Smug: Scientific music generator. In _ICCC_ , 204–211. 

Waite, E. 2016. Generating long-term structure in songs and stories. _Magenta Bolg_ . 

Watanabe, K.; Matsubayashi, Y.; Fukayama, S.; Goto, M.; Inui, K.; and Nakano, T. 2018. A melody-conditioned lyrics language
