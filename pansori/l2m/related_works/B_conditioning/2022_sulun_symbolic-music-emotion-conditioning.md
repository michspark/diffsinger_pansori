---
title: "Symbolic Music Generation Conditioned on Continuous-Valued Emotions"
authors: "Serkan Sulun, Matthew E. P. Davies, Paula Viana"
year: 2022
venue: "arXiv preprint"
source_url: "https://arxiv.org/abs/2203.16165"
pdf_url: "https://arxiv.org/pdf/2203.16165.pdf"
code_url: null
relevance_note: >
  This paper conditions symbolic music generation on continuous valence and arousal rather than a single categorical label. The same continuous-control framing can represent expressive Pansori style, intensity, or ornament density alongside a discrete mode. It is useful for distinguishing mode identity from performance affect in a DiffSinger input pipeline.
---

Received March 19, 2022, accepted April 13, 2022, date of publication April 22, 2022, date of current version May 2, 2022. _Digital Object Identifier 10.1109/ACCESS.2022.3169744_ 

# **Symbolic music generation conditioned on continuous-valued emotions** 

## **SERKAN SULUN**<sup>**1**</sup> **, MATTHEW E. P. DAVIES**<sup>**2**</sup> **, and PAULA VIANA**<sup>**1,3**</sup> **(Senior Member, IEEE)** 

1Institute for Systems and Computer Engineering, Technology and Science (INESC TEC), 4200-465 Porto, Portugal 

2University of Coimbra, Centre for Informatics and Systems of the University of Coimbra, Department of Informatics Engineering, 3030-290 Coimbra, Portugal 

3Polytechnic of Porto, School of Engineering, 4200-072 Porto, Portugal 

Corresponding author: Serkan Sulun (e-mail: serkan.sulun@inesctec.pt). 

The work of Serkan Sulun was supported by the “la Caixa” Foundation under Grant 100010434 and Grant LCF/BQ/DI19/11730032. The work of Matthew E. P. Davies was supported by FCT—Foundation for Science and Technology, I.P., through the Project MERGE through the National Funds (PIDDAC) through the Portuguese State Budget under Grant PTDC/CCI-COM/3171/2021; and in part by the European Social Fund through the Regional Operational Program Centro 2020 Project CISUC under Grant UID/CEC/00326/2020. 



**ABSTRACT** In this paper we present a new approach for the generation of multi-instrument symbolic music driven by musical emotion. The principal novelty of our approach centres on conditioning a stateof-the-art transformer based on continuous-valued valence and arousal labels. In addition, we provide a new large-scale dataset of symbolic music paired with emotion labels in terms of valence and arousal. We evaluate our approach in a quantitative manner in two ways, first by measuring its note prediction accuracy, and second via a regression task in the valence-arousal plane. Our results demonstrate that our proposed approaches outperform conditioning using control tokens which is representative of the current state of the art. 



**INDEX TERMS** music generation, MIDI, transformers, emotion, affective computing 

emotion “calm” having high valence and low arousal values, and “annoyed” having low valence and high arousal values. 

### **I. INTRODUCTION** 

_Affective algorithmic composition_ (AAC) deals with automatic composition of music based on specific emotions [1]. The use cases of AAC include composing soundtracks for videos and video games [2], neurofeedback training for medical use [3] and developing brain-computer music interfacing systems [4]. Although the relationship between music and emotion is well-studied [5], choosing the “optimal” emotion model to investigate this relationship is still a debated subject [6]. Existing work on AAC mostly uses approaches that belong to two main categories of emotion models, namely categorical and dimensional [1]. Categorical emotion models use discrete labels such as happy, sad, angry, and surprised [7]. The studies on dimensional approaches argue that categorical approaches are insufficient for modeling the complexities and subtleties of human emotions, and propose using continuousvalued coordinates that locate points on a low-dimensional space [8]. 

The early works on AAC used various melodic, harmonic, and rhythmic features to target specific emotions (see the overview in [1]). However, in these works, the correspondence between emotions and musical features was only approximate, and it was generally established using discrete features and categorical emotions [10], [11]. The advent of deep learning enabled using complex models on large labeled datasets and eliminated the necessity of using intermediate features [12]. Recent AAC models are trained on datasets containing symbolic music and emotion labels, in an end-toend fashion [13]–[15]. However, these works could only use a very small number of categorical emotion labels, possibly due to the small sizes of their training datasets. 

In this work, we introduce an AAC model that can be conditioned on continuous coordinates on the valence-arousal plane. This approach enables the representation of complex emotions with their subtleties. To this end, we combine several datasets, resulting in a labeled MIDI dataset two orders of magnitude greater than existing labeled MIDI datasets. Using this dataset, we successfully train large transformer models [16] on a single GPU, to generate multi-instrument symbolic music conditioned on emotion. To the best of our 

The most common dimensional emotion model is Russell’s _circumplex model of affect_ , which is a two-dimensional model consisting of valence (unpleasantness vs. pleasantness) and arousal (relaxed vs. aroused) dimensions [9]. Russell also maps categorical emotions onto this valence-arousal plane, providing its exemplary usages, such as the categorical 

1 

VOLUME 10, 2022 

Sulun _et al._ : Symbolic music generation conditioned on continuous-valued emotions 



knowledge, this is the first music generation model that can be conditioned on both valence and arousal simultaneously, therefore enabling conditioning on an arbitrary emotion from the widely-used circumplex model of affect. The main contributions of our work are as follows: 

- We create a symbolic music dataset with continuousvalued labels. These labels can be mapped onto the valence-arousal plane, bridging symbolic music and perceived emotion. Although this dataset has weak labels, it is two orders of magnitude larger than the existing datasets [13], [15], [17]. 

- We propose multiple architectures for conditional symbolic music generation which outperform the state-ofthe-art architecture in quantitative evaluation. 

- Our proposed models additionally allow the usage of continuous condition values, with the capability of dynamic conditioning in which a user could arbitrarily change the condition values throughout the generation. 

The remainder of the paper is structured as follows. In Section II, we discuss the existing work on sequence modeling, symbolic music and musical emotion datasets. In Section III, we explain pipeline of dataset creation, model implementation, training and inference. In Section IV we mention methods of evaluation. Finally in Section V we present and discuss the quantitative results. 

### **II. RELATED WORK** 

### **_A. GENERIC SEQUENCE MODELING_** 

Symbolic music can be represented as sequential data, similar to text. Hence, the same models can, in principle, be used for both natural language processing (NLP) and symbolic music processing. One of the oldest neural network architectures for sequence modeling is the recurrent neural network (RNN), where a single input sample (token) is processed at each timestep. The network is trained by calculating the gradient of the error across each timestep, using the algorithm named _backpropogation through time_ . However, RNNs aren’t very successful in modeling long sequences, because as the sequence grows longer, the backpropagated gradients can approach zero. This problem is named _vanishing gradient problem_ . Long short-term memory (LSTM) networks alleviate this problem by using specialized gates [18]. A similar flavor of RNN named gated recurrent unit (GRU) can achieve similar performance to LSTM, using a simpler architecture with fewer parameters [19]. But even these new flavors of RNN aren’t efficient in processing long sequences, and they tend to “forget” the old input samples as the sequence grows longer. The attention mechanism addresses this problem by explicitly modeling the dependencies between all pairs of input samples [20]. Finally, the transformer model achieved the current state-of-the-art results in sequence processing by incorporating the attention mechanism in a multi-headed and multi-layered architecture [16]. 

The original transformer implementation had an encoder and a decoder network, and it was tested on the task of 

machine translation. It is common to use encoder-decoder architectures for machine translation, where the encoder processes the source text and the decoder generates the output [21]. Since the task of language modeling involves generating text from scratch, it can be seen as analogous to music generation, hence both tasks can be categorized under the task of _sequence generation_ . Because there are no separate source and target sequences, state-of-the-art language models only consist of a decoder [22]. Sequence-generating neural networks are trained with input and target sequences, which belong to the same domain. Specifically, the target sequence is one timestep shifted version of the input sequence, hence for each input token, the network predicts the next token. 

### **_B. CONDITIONAL NATURAL LANGUAGE PROCESSING_** 

Although it is a loosely used term, _conditioning_ refers to controlling a model’s output by providing auxiliary inputs, i.e., conditions. The conditions can belong to the same domain as the input and the target, so it can be possible to train the model using unlabeled data. Alternatively, they can also belong to different domains, such as the labels of a labeled dataset. Even the earliest neural networks for natural language processing made use of conditioning. Mikolov and Zweig developed a language model using conditions such as topic and genre, where a conditioning vector was created using a linear layer and concatenated with the hidden state of the recurrent neural network (RNN) [23]. Sennrich et al. developed an encoder-decoder RNN model for translation from English to German, conditioned on politeness [24]. To achieve this they used control tokens specifying the user’s preference for a formal or informal translation. Conditional Transformer Language (CTRL) model feeds control tokens which denote domain, style, topics, etc., into a large transformer, obtaining state-of-the-art results in conditional language modeling [25]. Krishna et al. performed style transfer by generating paraphrases, and showed that training separate models for each style outperforms training a single model that uses style-specific control tokens [26]. Sheng et al. identified triggers, i.e. subsequences that generate biased text when fed as inputs, and use them as primers to induce or balance bias in language modeling [27]. Smith et al. [28] investigated controlling the style of dialogue generation, by comparing three methods, namely, retrieve-and-refine [29], inference-time iterative refinement [30] and conditional generation using control tokens [25]. They showed that conditional generation using control tokens outperforms other methods. 

While the majority of the works in the literature use categorical variables, such as control tokens, to control language modeling, the problem of image captioning can be formulated as a text generation task based on images, which are non-categorical variables. Here, the input image is usually processed with a convolutional neural network, and the resulting features are used for conditioning a separate language model. While earlier works used RNN as the language model [31], state-of-the-art models replaced it with a transformer 

2 

VOLUME 10, 2022 

Sulun _et al._ : Symbolic music generation conditioned on continuous-valued emotions 



[32]. Zhu et al. compared different conditioning methods and observed similar performances [32]. These methods include, feeding the spatial image features into the cross-attention layer of the decoder [33], combining image feature with each word embedding, and feeding the image feature before the word embeddings [31]. 

### **_C. SYMBOLIC MUSIC GENERATION_** 

State-of-the-art symbolic music generators make use of large unlabeled symbolic music datasets. The Lakh MIDI dataset [34] is a collection of 176581 unlabeled multi-instrument MIDI files, 45129 of which have been matched to 31034 entries in the Million Song Dataset [35]. To the best of our knowledge, there are only three publicly available symbolic music datasets with emotion labels, although their sample sizes are very small. VGMIDI consists of 204 video game soundtracks played by piano and has continuous-valued labels for valence and arousal [13]. Panda et al. have created a music dataset with discrete emotion labels. The dataset mostly contains audio files and emotion labels, but for 193 samples, the MIDI files are available [17]. The EMOPIA dataset contains clips extracted from 387 songs and annotated using discrete labels corresponding to the four quadrants of the two-dimensional circumplex model of affect [15]. 

Early works employing neural networks for music generation used recurrent neural networks [36]. However, the recent advent of the transformer model has enabled the usage of much longer dependencies. The music transformer built upon the transformer model by incorporating relative positional information, obtaining state-of-the-art results in symbolic music generation [37]. 

It should be noted that any sequence generator can be conditioned using a sub-sequence as a _primer_ at inference time. In symbolic music generation, this corresponds to feeding some melody to the model and predicting the melody that follows it. In this method, the condition and the target belong to the same domain, hence the models can be trained using unlabelled data. Other symbolic music generation tasks that utilize same-domain conditioning are accompaniment generation [38], [39], interpolation [40], inpainting [41], [42], and style transfer [43], [44]. MidiNet can generate melodies that are conditioned on chords, by training on a private dataset that includes chord information [45]. OpenAI’s MuseNet model, the state-of-the-art, is trained on a combination of datasets, and the generation can be conditioned on specific artist names, genres, or styles, using primer control tokens [46]. 

It is also possible to use low-level symbolic music features for conditioning [47]–[49]. These features such as tempo, note density, pitch range, and tonal tension, can be calculated automatically, hence there is no need for a labeled dataset. Tan and Herremans aimed at compensating for the small size of the labeled VGMIDI dataset, hence they augmented it with the unlabeled MAESTRO (MIDI and Audio Edited for Synchronous TRacks and Organization) dataset [50] using 

low-level rhythm and note density features to infer the highlevel arousal feature [51]. 

The creators of the VGMIDI dataset also devised a method for symbolic music generation conditioned on emotion [13]. Using a genetic algorithm, they fine-tuned the weights of a pretrained LSTM. This was done separately for positive and negative valence conditions, resulting in two models. Both Zhao et al. and Hung et al. generated symbolic music conditioned on four categorical emotions belonging to the four quadrants of the valence-arousal plane [14], [15]. Zhao et al. [14] labeled the piano-midi dataset [52] using categorical labels, and trained a biaxial LSTM [53] on this labeled dataset. Hung et al. [15], the creators of the EMOPIA dataset, trained a transformer model that is conditioned using control tokens [25]. 

### **_D. SPOTIFY AUDIO FEATURES_** 

The _Spotify for Developers_ application programming interface (API) allows users to access audio features for a given song from Spotify’s private database [54]. These audio features are both low- and high-level and are namely danceability, energy, key, loudness, mode, speechiness, acousticness, instrumentalness, liveness, valence, and tempo. The highlevel features such as valence are estimated using machine learning algorithms that are trained on data labeled by experts [55], [56]. 

### **III. METHODOLOGY** 

### **_A. LAKH-SPOTIFY DATASET_** 

To create a dataset that contains pairs of MIDI files and high-level labels, we use the Spotify for Developers API and obtain audio features for the samples from the Lakh MIDI dataset (LMD). In particular, we use the _LMD-matched_ subset, since its samples are matched to the entries in the Million Song Dataset (MSD) [35], hence we can use the metadata from MSD to search Spotify’s database. Using the track ID for each MIDI file, we first obtain the song title, artist name, and Echo Nest song ID. Using the Echo Nest song IDs, and another dataset named _Million Song Dataset Echo Nest mapping archive_ [57], we also obtained Spotify track IDs. 

Next, for each MIDI sample, we conducted a search using the Spotify for Developers API. The query for the search was the associated Spotify ID. If the Spotify ID was not available, we used the artist name and the song title as the query. The entire dataset creation pipeline can be seen in Figure 1. 

Because the Spotify features belong to the audio versions of each track, they can only be considered “weak” labels for the MIDI versions. Thus, to improve our dataset, we also included the low-level MIDI features such as note density, i.e., number of notes per second, the estimated tempo, and the number of instruments. These low-level features can also be used to model the arousal dimension of the circumplex model of affect [1], [51]. 

For completeness, we derived the low-level MIDI features for the entire Lakh MIDI dataset, labeled as _LMD-full_ , where 

3 

VOLUME 10, 2022 

Sulun _et al._ : Symbolic music generation conditioned on continuous-valued emotions 





<!-- Start of picture text -->
Spotify<br>matchedLMD Track ID MSD Echo Nest EchoNest Spotify ID SpotifyAPI features<br>song ID<br>MIDI Artist name,<br>features Song title<br><!-- End of picture text -->

**FIGURE 1.** Dataset creation pipeline. The MIDI features are note density, estimated tempo, and the Spotify features are danceability, energy, key, loudness, mode, speechiness, acousticness, instrumentalness, liveness, valence, and tempo. 

**TABLE 1.** Our dataset compared to other MIDI dataset with emotion labels. 

|Dataset|Number of<br>songs|Average duration|Label type|
|---|---|---|---|
|Panda et al. [17]|193|216.1 s.|Categorical<br>(discrete)|
|Ferreira and<br>Whitehead[13]|204|112.4 s.|Dimensional<br>(continuous)|
|Hung et al. [15]|387|102.3 s.|Categorical<br>(discrete)|
|Ours|34791|223.7 s.|Dimensional<br>(continuous)|



not all the samples are necessarily mapped to the entries in the MSD. The LMD-full dataset consists of 178561 MIDI files. Upon investigation, we found that 174270 of those are valid, and we discarded the remaining corrupt or empty files. The Lakh MIDI dataset was constructed by downloading MIDI files from publicly-available sources on the internet and then keeping the unique files according to their hash values. But upon examination, we saw that MIDI files with different hash values could still have the same musical content, possibly due to the difference in their metadata. To further filter the data to keep the MIDI files with unique musical content, we converted the MIDI files to piano rolls, using the pretty_midi packages, and then re-calculated the hash values. As a result, we ended up with 152968 MIDI files with unique musical content. 

The matched split of the Lakh MIDI dataset, namely _LMDmatched_ , consists of 31034 tracks from the MSD matched with 116189 MIDI files from the LMD. Multiple MIDI files can be matched to the same track, and multiple tracks can be matched to the same MIDI file. Since our overall aim is to create a MIDI dataset with labels, we only kept MIDI files with unique musical content as we have done for the _LMD-full_ data split. Furthermore, we only kept the best matching track from the MSD for each MIDI file, based on the matching scores, in order to have only one set of labels for each MIDI file. As we have also done with _LMD-full_ , after keeping valid MIDI files with unique musical content, we ended up with 36545 MIDI files that are matched with entries from the MSD. Based on the metadata from the MSD, we searched Spotify’s dataset and were able to obtain audio features for 34791 MIDI files. 

**Listing 1.** A sample entry from proposed dataset. 

- " cc992d0d8e82d09b7fe2466cf851497a " : { " m i d i _ f e a t u r e s " : { " n o t e _ d e n s i t y " : 30.364985431879415 , " tempo " : 84.000084000084 , " n _ i n s t r u m e n t s " : 10 

- } , " m at c h e d _f e a t u re s " : { " t r a c k _ i d " : "TRUHHPK12903CBA84F" , " match_score " : 0.7362919446232072 , " song_id " : "SOSYWZT12AB0187E45" , " t i t l e " : " In The Summertime " , " a r t i s t " : "Mungo J e r r y " , " r e l e a s e " : " Uber 30 −das r o c k t ! " , " s p o t i f y _ i d " : "5VPOrzHyuULaiCKnwQNNCN" , " s p o t i f y _ t i t l e " : " In The Summertime " , " s p o t i f y _ a r t i s t " : "Mungo J e r r y " , " spotify_album " : " Uber 30 −das r o c k t ! " , " s p o t i f y _ a u d i o _ f e a t u r e s " : { " d a n c e a b i l i t y " : 0.681 , " energy " : 0.509 , " key " : 4 , " loudness " : −8.504 , "mode " : 1 , " s p e e c h i n e s s " : 0.0461 , " a c o u s t i c n e s s " : 0.497 , " i n s t r u m e n t a l n e s s " : 2.72 e −06 , " l i v e n e s s " : 0.188 , " valence " : 0.963 , " tempo " : 82.614 , " type " : " a u d i o _ f e a t u r e s " , " id " : "5VPOrzHyuULaiCKnwQNNCN" , " u r i " : 

- " s p o t i f y : t r a c k :5VPOrzHyuULaiCKnwQNNCN" , " t r a c k _ h r e f " : " h t t p s : / / api . s p o t i f y . c 

- om/ v1 / t r a c k s /5VPOrzHyuULaiCKnwQNNCN" , " a n a l y s i s _ u r l " : " h t t p s : / / api . s p o t i f y . c 

- om/ v1 / audio −a n a l y s i s /5VPOrzHyuULaiCKnwQNNCN" , " duration_ms " : 210387 , " t i m e _ s i g n a t u r e " : 4 

- } 

- } } 

In its complete form, we created a dataset which we name the _Lakh-Spotify dataset_ , that is supplementary to LMDmatched dataset. We show a sample entry and the included features in Listing 1. While the precise implementation details for their retrieval are not publicly available, an explanation of the Spotify audio features can be found in the online documentation<sup>1</sup> . A comparison between our dataset and existing MIDI datasets with emotion labels is shown in Table 1. 

### **_B. EMOTION-BASED MUSIC GENERATION_** 

1) Training data and pre-processing 

For our music generation task, we first pre-train our nonconditional vanilla model on the Lakh Pianoroll Dataset 

> 1https://developer.spotify.com/documentation/web-api/reference/ 

4 

VOLUME 10, 2022 

Sulun _et al._ : Symbolic music generation conditioned on continuous-valued emotions 



(LPD) [39], specifically the LPD-5-full subset. This subset is created by merging the individual tracks in the MIDI files into five common categories: drums; piano; guitar; bass; and strings. We chose to use this dataset to have a finite number of tokens since we represent the instruments explicitly, using separate note-on and note-off tokens for each instrument, similar to Payne et al. [46] and Donahue et al. [58]. After preprocessing, the non-conditional training data split has 96119 songs. 

To train our conditional models, we first transfer the available weights from the vanilla model and then finetune on the LPD-5-matched dataset, namely the 5-instrument piano roll counterpart of the LMD-matched dataset. Since we previously generated low- and high-level labels for this dataset as explained in Section III-A, we used these labels for conditioning. After pre-processing, the conditional training data split has 27361 songs. 

Before tokenization, we convert the piano rolls into MIDI, using the Pypianoroll package [59]. We use the pretty_midi package for processing the MIDI data [60]. For tokenization, we use the event-based MIDI representation [61]. During pre-processing, we filter out MIDI note-on and note-off events that have a pitch outside the range of the piano, i.e., lower than 21 and higher than 108, since these notes aren’t audible using standard MIDI soundfonts. We use 125 time shift tokens spanning the range from 8 ms. up to 1 s., in increments of 8 ms., as done by Oore et al. [61]. Adding a <START> token denoting the beginning of a sequence, and a <PAD> token to pad the sequences when necessary, we end up with 1007 tokens for our vanilla (non-conditional) model. 

The training input sequences are fixed-sized chunks, extracted from the MIDI sequences. With a probability of 0 _._ 5 the beginning of a chunk corresponds to the beginning of a random bar, and the <START> token is inserted at the beginning. Otherwise, the chunk is extracted from a completely random location, and <START> token is not used. We found that this process is necessary to be able to generate sequences that are longer than the training input length, during inference. We transpose the pitches of all instruments except drums, by a randomly chosen integer value between _−_ 3 and 3 inclusive. We chose this relatively narrow range of values to avoid any possible altering of the emotional character of the songs. Using these two methods to create the inputs, the effective training data size becomes much larger than the number of songs in the training data split. 

We use two conditioning values to model valence and arousal, the valence feature from Spotify’s database and the MIDI note density averaged over the number instruments respectively. Our preliminary experiments showed that using the Spotify audio feature for valence for conditional generation did yield meaningful output, but the energy feature wasn’t as useful as the arousal feature. This is because both energy and arousal features are very sensitive to timbre, and the MIDI format is inadequate for representing timbre. As a solution, we used the note density of the MIDI files as the conditioning arousal feature for music generation, as 

suggested by Williams et al. [1], and obtained satisfactory results in terms of musical coherence, similar to Tan and Herremans [51]. In its original form, Spotify’s valence feature takes values between 0 and 1. For consistency with the twodimensional circumplex model of affect and normalization purposes, we shifted and scaled both conditioning elements to take values between _−_ 1 and 1. 

To create the testing data split, we ordered the file names from the LPD-matched subset alphabetically, and reserved the last 5%, resulting in 1437 songs. We stress that this testing data is not used during the non-conditional pre-training or conditional fine-tuning. 

When pre-processing the entire dataset, we filtered out the songs that contain fewer than 3 instrument tracks. We then removed samples that constitute outliers considering their valence and arousal values. The threshold values for outliers were found by multiplying the interquartile range by 1 _._ 5, then subtracting this value from the first quartile and adding this value to the third quartile. Concerning the distribution of valence values, we noticed a large peak located exactly at _−_ 1 _._ 0 (corresponding to 0 _._ 0 in its original form), possibly due to invalid values, and hence we also removed those samples. 

### 2) Models 

The backbone of our models is the music transformer [37], which is a decoder-only transformer using relative position embeddings. It has 20 layers and a feature dimension of 768. Each layer has 16 heads and a feed-forward layer with a dimension of 3072. Overall, our model has around 145 million parameters. 

We experimented with different methods for conditioning the music generation process on the emotion features. We first implemented the current state-of-the-art approach in conditional sequence generation [15], [25], [46], which we name _discrete-token_ , where we put the valence and arousal values into discrete bins and then converted them into control tokens. In detail, we quantize the condition values using 5 equal-sized bins, where the central bin index is 0. We chose the number of bins to model typical verbal quantifiers _very low_ , _low_ , _moderate_ , _high_ and _very high_ . The control tokens belonging to valence and arousal are placed before the music tokens, i.e., concatenated in the sequence dimension, only if the sample was taken from the beginning of a certain bar. The resulting sequence is then fed into the transformer. One of the disadvantages of this model is that, during inference, after the generation length reaches the input length, the inputs are truncated from the beginning, hence the control tokens are not fed. Another disadvantage is the information loss due to the binning of continuous values. 

In our next approach, named _continuous-token_ , we use the normalized condition values in their continuous form. We feed each value to a separate linear layer, creating condition vectors that have the same length as the music token embeddings. Next, the condition vectors and music token embeddings are concatenated in the sequence dimension and fed into the transformer. During inference, and even after the 

5 

VOLUME 10, 2022 

Sulun _et al._ : Symbolic music generation conditioned on continuous-valued emotions 





<!-- Start of picture text -->
VANILLA  DISCRETE–TOKEN  CONTINUOUS–TOKEN  CONTINUOUS–CONCATENATED<br> 0.73  0.73  0.73<br>-0.14  -0.14 -0.14<br>Embedding Discretize Linear Embedding Linear<br>layer into bins  layers  layer layers<br>Embedding<br>Repeat layer<br>in sequence<br>dimension<br>Music<br>transformer Embedding<br>layer<br>Music<br>transformer<br>Music<br>transformer<br>Music<br>transformer<br>Music tokens Condition values  Condition tokens<br>Feature<br><START>  Valence = 0.73 <V1> vector<br>DRUMS_ON_43 Arousal = -0.14 <A0><br>TIMESHIFT_16<br>...<br><!-- End of picture text -->

**FIGURE 2.** Models. 

generation length reaches the input length, we still insert the condition vectors at the beginning of the input sequence. 

Our final approach is named _continuous-concatenated_ , where we create a single vector for the two normalized continuous condition values, repeat this vector in the sequence dimension, and concatenate it with every music token embedding. The lengths of the conditioning vectors and token embeddings are 192 and 576 respectively so that the total feature length of the transformer input is constant across models. All conditional models are trained by fine-tuning the pretrained vanilla (non-conditional) model. The representations of the models can be seen in Figure 2. 

### **_C. IMPLEMENTATION DETAILS_** 

We implemented our models using the Pytorch library [62] and trained them on a single NVIDIA Quadro RTX 6000 GPU. We used the Adam optimizer [63] with a learning rate of 2 _e−_ 5. Our preliminary experiments confirmed the findings of Donahue et al. [58], that common learning rates for language modeling tasks, about 2 _e−_ 4, are too high for MIDI generation tasks. We reduced the learning rate to 2 _e−_ 6 when the training loss plateaued and kept training until convergence. We used gradient clipping at a norm of 1, with 

a dropout rate of 0 _._ 1, a batch size of 4, and an input length of 1216. We used an autoregressive mask to prevent the model from attending to future tokens. 

### **_D. INFERENCE_** 

At inference, and before the generation starts, the input sequence only consists of the <START> token, except for the _discrete-token_ model where we also prepend two condition tokens for valence and arousal. For the models _continuoustoken_ and _continuous-concatenated_ , the condition values are fed in parallel at every timestep, as explained in Section III-B2. We generate the output autoregressively, where the generated token is appended to the input sequence, forming the input sequence for the next timestep. When the maximum input length of 1216 is reached, we use the last 1216 tokens of the generated sequence as the input, so that the maximum input length is not exceeded. We use nucleus sampling with _p_ = 0 _._ 7 from the temperature adjusted softmax distribution [64], with a temperature of 1 _._ 2. To avoid excessive repetitions, if the number of tokens in the nucleus in the previous step was less than 3, we increase the temperature slightly. 

Changing the condition values throughout generation allows dynamic conditioning. Although it does not form the 

6 

VOLUME 10, 2022 

Sulun _et al._ : Symbolic music generation conditioned on continuous-valued emotions 



main focus of this work, we informally experimented with changing the conditions smoothly and linearly, and provide a set of representative sound examples in the online supporting material, described in Section IV. 

### **IV. EVALUATION** 

The evaluation of music generation models is a constantly evolving area of investigation and currently no consensus exists. In lieu of pursuing a subjective listening experiment which may be complex to replicate, we instead opt for objective, quantitative approaches to evaluation. 

We evaluate our models using the metrics negative loglikelihood (NLL), top-1, and top-5 accuracies. While measuring top- _n_ accuracy, for each token, the model’s output is considered accurate if the ground-truth class is within the top _n_ probabilities of the model’s output. The evaluation configuration is the same as the training, namely using chunks with a length of 1216, and calculating the loss for every single token in the target sequence. This is much more challenging than only predicting the next token given the full sequence, since, at the extreme, the model tries to predict the first note of a song, only given the <START> token. We ensure that the entirety of the test split is used by sequentially taking non-overlapping chunks, resulting in 1836 chunks overall. 

We additionally perform a quantitative evaluation on samples generated by our conditional models, by analyzing their emotional content, as done by Hung et al. [15]. To this end, we first train a regression model to predict the emotion values of the samples from the training data split. The architecture of the regression model is a music transformer with 8 layers, and the final layer outputs two continuous values, namely the valence and the arousal. Then using the trained conditional generation models, we perform inference using a collection of conditions, and later predict the emotional content of the generated samples using the trained regression model. As the error metric, we use the normalized _L_ 1-distance between the predictions of the regression model and the conditions that were fed during inference. To make a fair comparison against the _discrete-token_ model, the condition values are chosen as the midpoints of the bins used by the discrete condition tokens, namely _−_ 0 _._ 8, _−_ 0 _._ 4, 0, 0 _._ 4, and 0 _._ 8. Using a combination of 5 values for valence, and 5 values for arousal, we end up with a collection of 25 condition value pairs. For each model and each condition, we generate 8 samples without “cherry-picking” and report the average error. Each sample has 4096 tokens. The regression model takes inputs with a length of 1216, similar to the generator. Samples are fed into the regression model using a sliding window with 50% overlap, and outputs are averaged. The overall scheme for evaluating generated samples is visualized in Figure 3. 

We also make the generated samples available online<sup>2</sup> . As explained previously, using the conditional models, we generate 200 samples for each. Since the generated melodies have a fixed number of tokens, their durations in time are 



<!-- Start of picture text -->
Trained conditional  Trained<br>Conditions Generation<br>generation model  regression model<br>Predictions<br>Normalized<br>L1 distance<br>Error<br><!-- End of picture text -->

**FIGURE 3.** Evaluation of inference. 

inversely proportional to their tempo. The melodies generated with the lowest arousal conditions are on average 159 _._ 6 seconds long. We also generate 200 more samples using the vanilla model, with no conditioning. To demonstrate the dynamic conditioning ability of our models qualitatively, we additionally generate 4 samples per model, using the _continuous-token_ and _continuous-concatenated_ models. Overall, we present 804 samples. The midi files are rendered into mp3 format using the Fluidsynth software<sup>3</sup> and FluidR3_GM soundfont<sup>4</sup> . 

### **V. RESULTS AND DISCUSSION** 

The performance of the models according to the prediction accuracy-based evaluation can be seen in Table 2. The _continuous-concatenated_ model outperforms other models, including the state-of-the-art _discrete-token_ model, across all metrics, by a considerable margin especially for negative loglikelihood and top-1 accuracy. 

**TABLE 2.** Performance of the models during evaluation. NLL refers to negative log-likelihood, where lower is better. Top-1 and Top-5 refer to the accuracy, where higher is better. 

|Model|NLL|Top-1|Top-5|
|---|---|---|---|
|vanilla|0.7445|0.7784|0.9513|
|discrete-token|0.7375|0.7885|0.9536|
|continuous-token|0.7122|0.7895|0.9545|
|continuous-concatenated|**0.7075**|**0.7913**|**0.9548**|



In Table 3 we show the results for the regression-based evaluation and demonstrate that _continuous-concatenated_ model outperforms others in terms of its ability to convey emotion. Note, here the vanilla approach is not included since it is not conditioned on any emotion information. 

When considering the difference in performance among the presented models, we speculate that the main shortcoming of the discrete-token and continuous-token models, as opposed to the _continuous-concatenated_ model, is that they attribute the same importance to the condition values as the tokens in the sequence. We argue that while each token in the sequence is more useful in making local predictions, i.e., predicting the tokens that are near, the condition values have 

> 3https://www.fluidsynth.org/ 

> 4https://archive.org/details/fluidr3-gm-gs 

2serkansulun.com/midi 

7 

VOLUME 10, 2022 

Sulun _et al._ : Symbolic music generation conditioned on continuous-valued emotions 



**TABLE 3.** Performance of the conditional models during inference. Error refers to the normalized _L_ 1 distance between conditions fed during inference and the output of the trained regression which consumes the generated samples. 

|Model|Error|
|---|---|
|discrete-token|0.2164|
|continuous-token|0.1951|
|continuous-concatenated|**0.1948**|



which can combine lower quality raw audio generation with audio enhancement techniques, e.g., [67]–[69], as well as exploring hybrid approaches which simultaneously leverage symbolic and audio data. 

### **ACKNOWLEDGEMENT** 

The graphics card used for this research was donated by the NVIDIA Corporation. 

a global usage since they directly affect the entire generated sample. Our proposed _continuous-concatenated_ model can fully exploit the condition information by incorporating it into every single embedding of the input sequence for the transformer. Both our proposed methods can additionally use continuous-valued conditions, and thus allow much finer control over the generation process. These methods also permit the user to change the conditions throughout the generation, theoretically creating more complex and progressive compositions. 

Overall, we take a step towards establishing a more explicit connection between emotion and symbolic music. We identify the main challenge as the lack of symbolic music data paired with emotion labels. To tackle this, we augment the Lakh MIDI dataset, one of the largest symbolic music datasets available, with continuous-valued labels from the Spotify Developers API. While low-level features such as note density can loosely represent arousal, it is challenging to derive a similar representation for the valence dimension, especially using continuous-valued labels. We show that the valence values in our proposed dataset are indeed useful in bridging this gap, allowing us to generate long, coherent, multi-instrument symbolic music based on continuousvalued conditions taken arbitrarily from the valence-arousal plane. 

For reproducibility and to help future research, we opensource our dataset and the code that we used to prepare it<sup>5</sup> . In the NLP community, training large transformers from scratch is a rare practice that is typically replaced by transfer learning, namely by fine-tuning open-source pre-trained models. However, a similar phenomenon does not exist in the field of symbolic music generation. Thus, we additionally open-source our trained models to allow other researchers to cut down on the time and resources for training, with transfer learning. To the best of our knowledge, ours are the largest open-source symbolic music generation models, that are trained on the largest multi-instrument symbolic music dataset, in the literature. 

In future work we intend to investigate the potential for conditional music generation directly in the audio domain. In this way we seek to build upon existing models such as WaveNet [65], SampleRNN [66], and Jukebox [67]. One particular limitation in raw audio generation is the audio quality of the output, and the considerable computational demands of generating high resolution audio signals. On this basis, we envisage the potential for a two-stage approach 

> 5https://github.com/serkansulun/midi-emotion 

### **REFERENCES** 

- [1] D. Williams, A. Kirke, E. R. Miranda, E. Roesch, I. Daly, and S. Nasuto, “Investigating affect in algorithmic composition systems,” Psychology of Music, vol. 43, no. 6, pp. 831–854, 2015. 

- [2] D. Williams, A. Kirke, J. Eaton, E. Miranda, I. Daly, J. Hallowell, E. Roesch, F. Hwang, and S. J. Nasuto, “Dynamic game soundtrack generation in response to a continuously varying emotional trajectory,” in Audio Engineering Society Conference: 56th International Conference: Audio for Games, 2015. 

- [3] R. R. Pratt, H.-H. Abel, and J. Skidmore, “The effects of neurofeedback training with background music on eeg patterns of add and adhd children,” International Journal of Arts Medicine, vol. 4, no. 1, pp. 24–31, 1995. 

- [4] E. R. Miranda, W. L. Magee, J. J. Wilson, J. Eaton, and R. Palaniappan, “Brain-computer music interfacing (bcmi): From basic research to the real world of special needs,” Music & Medicine, vol. 3, no. 3, pp. 134–140, 2011. 

- [5] P. N. Juslin and J. A. Sloboda, Music and Emotion: Theory and Research. New York, NY, USA: Oxford University Press, 2001. 

- [6] T. Eerola and J. K. Vuoskoski, “A comparison of the discrete and dimensional models of emotion in music,” Psychology of Music, vol. 39, no. 1, pp. 18–49, 2011. 

- [7] P. Ekman, Unmasking the face; a guide to recognizing emotions from facial clues. Englewood Cliffs, N.J: Prentice-Hall, 1975. 

- [8] H. Gunes, B. Schuller, M. Pantic, and R. Cowie, “Emotion representation, analysis and synthesis in continuous space: A survey,” in 2011 IEEE International Conference on Automatic Face & Gesture Recognition (FG), pp. 827–834, 2011. 

- [9] J. A. Russell, “A circumplex model of affect.,” Journal of personality and social psychology, vol. 39, no. 6, p. 1161, 1980. 

- [10] K. Hevner, “The affective value of pitch and tempo in music,” The American Journal of Psychology, vol. 49, no. 4, pp. 621–630, 1937. 

- [11] D. S. Levi, Melodic Expression, Melodic Structure, and Emotion. Ph.D. dissertation, Department Graduate Fac. Political Social Sci., New School Social Res., New York, NY, USA, 1979. 

- [12] A. Krizhevsky, I. Sutskever, and G. E. Hinton, “Imagenet classification with deep convolutional neural networks,” in Advances in Neural Information Processing Systems, pp. 1097–1105, 2012. 

- [13] L. Ferreira and J. Whitehead, “Learning to generate music with sentiment,” in Proceedings of the 20th International Society for Music Information Retrieval Conference, ISMIR 2019, Delft, the Netherlands, November 4- 8, 2019, pp. 384–390, 2019. 

- [14] K. Zhao, S. Li, J. Cai, H. Wang, and J. Wang, “An emotional symbolic music generation system based on lstm networks,” in 2019 IEEE 3rd Information Technology, Networking, Electronic and Automation Control Conference (ITNEC), pp. 2039–2043, 2019. 

- [15] H.-T. Hung, J. Ching, S. Doh, N. Kim, J. Nam, and Y.-H. Yang, “Emopia: A multi-modal pop piano dataset for emotion recognition and emotionbased music generation,” in Proceedings of the 22nd International Society for Music Information Retrieval Conference, ISMIR 2021, Online, November 7-12, 2021, pp. 318–325, 2021. 

- [16] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and I. Polosukhin, “Attention is all you need,” in Advances in Neural Information Processing Systems, pp. 5998–6008, 2017. 

- [17] R. Panda, R. Malheiro, B. Rocha, A. Oliveira, and R. P. Paiva, “Multimodal music emotion recognition: A new dataset, methodology and comparative analysis,” in International Symposium on Computer Music Multidisciplinary Research, 2013. 

- [18] S. Hochreiter and J. Schmidhuber, “Long short-term memory,” Neural computation, vol. 9, no. 8, pp. 1735–1780, 1997. 

- [19] K. Cho, B. van Merriënboer, D. Bahdanau, and Y. Bengio, “On the properties of neural machine translation: Encoder–decoder approaches,” 

8 

VOLUME 10, 2022 

Sulun _et al._ : Symbolic music generation conditioned on continuous-valued emotions 



in Proceedings of SSST-8, Eighth Workshop on Syntax, Semantics and Structure in Statistical Translation, pp. 103–111, 2014. 

- [20] D. Bahdanau, K. Cho, and Y. Bengio, “Neural machine translation by jointly learning to align and translate,” in 3rd International Conference on Learning Representations, ICLR 2015, San Diego, CA, USA, May 7-9, 2015, Conference Track Proceedings, 2015. 

- [21] K. Cho, B. van Merrienboer, Ç. Gülçehre, D. Bahdanau, F. Bougares, H. Schwenk, and Y. Bengio, “Learning phrase representations using rnn encoder-decoder for statistical machine translation,” in Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing, EMNLP 2014, October 25-29, 2014, Doha, Qatar, A Meeting of SIGDAT, a Special Interest Group of the ACL, pp. 1724–1734, 2014. 

- [22] T. B. Brown, B. Mann, N. Ryder, M. Subbiah, J. Kaplan, P. Dhariwal, A. Neelakantan, P. Shyam, G. Sastry, A. Askell, S. Agarwal, A. HerbertVoss, G. Krueger, T. Henighan, R. Child, A. Ramesh, D. M. Ziegler, J. Wu, C. Winter, C. Hesse, M. Chen, E. Sigler, M. Litwin, S. Gray, B. Chess, J. Clark, C. Berner, S. McCandlish, A. Radford, I. Sutskever, and D. Amodei, “Language models are few-shot learners,” in Advances in Neural Information Processing Systems 33: Annual Conference on Neural Information Processing Systems 2020, NeurIPS 2020, December 6-12, 2020, Virtual, 2020. 

- [23] T. Mikolov and G. Zweig, “Context dependent recurrent neural network language model,” in 2012 IEEE Spoken Language Technology Workshop (SLT), pp. 234–239, 2012. 

- [24] R. Sennrich, B. Haddow, and A. Birch, “Controlling politeness in neural machine translation via side constraints,” in NAACL HLT 2016, the 2016 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, San Diego California, USA, June 12-17, 2016, pp. 35–40, 2016. 

- [25] N. S. Keskar, B. McCann, L. R. Varshney, C. Xiong, and R. Socher, “Ctrl: A conditional transformer language model for controllable generation,” arXiv preprint arXiv:1909.05858, 2019. 

- [26] K. Krishna, J. Wieting, and M. Iyyer, “Reformulating unsupervised style transfer as paraphrase generation,” in Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP), pp. 737–762, 2020. 

- [27] E. Sheng, K.-W. Chang, P. Natarajan, and N. Peng, “Towards controllable biases in language generation,” in Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: Findings, EMNLP 2020, Online Event, 16-20 November 2020, vol. EMNLP 2020 of Findings of ACL, pp. 3239–3254, 2020. 

- [28] E. M. Smith, D. Gonzalez-Rico, E. Dinan, and Y.-L. Boureau, “Controlling style in generated dialogue,” arXiv preprint arXiv:2009.10855, 2020. 

- [29] J. Weston, E. Dinan, and A. H. Miller, “Retrieve and refine: Improved sequence generation models for dialogue,” in Proceedings of the 2nd International Workshop on Search-Oriented Conversational AI, SCAI@EMNLP 2018, Brussels, Belgium, October 31, 2018, pp. 87–92, 2018. 

- [30] S. Dathathri, A. Madotto, J. Lan, J. Hung, E. Frank, P. Molino, J. Yosinski, and R. Liu, “Plug and play language models: A simple approach to controlled text generation,” in 8th International Conference on Learning Representations, ICLR 2020, Addis Ababa, Ethiopia, April 26-30, 2020, 2020. 

- [31] O. Vinyals, A. Toshev, S. Bengio, and D. Erhan, “Show and tell: Lessons learned from the 2015 mscoco image captioning challenge,” IEEE transactions on pattern analysis and machine intelligence, vol. 39, no. 4, pp. 652– 663, 2016. 

- [32] X. Zhu, L. Li, J. Liu, H. Peng, and X. Niu, “Captioning transformer with stacked attention modules,” Applied Sciences, vol. 8, no. 5, p. 739, 2018. 

- [33] K. Xu, J. Ba, R. Kiros, K. Cho, A. Courville, R. Salakhudinov, R. Zemel, and Y. Bengio, “Show, attend and tell: Neural image caption generation with visual attention,” in International Conference on Machine Learning, pp. 2048–2057, 2015. 

- [34] C. Raffel, Learning-Based Methods for Comparing Sequences, with Applications to Audio-to-Midi Alignment and Matching. Ph.D. dissertation, Dept. Graduate School Arts Sci., Columbia Univ., New York, NY, USA, 2016. 

- [35] T. Bertin-Mahieux, D. P. Ellis, B. Whitman, and P. Lamere, “The million song dataset,” in Proceedings of the 12th International Conference on Music Information Retrieval (ISMIR 2011), 2011. 

- [36] D. Eck and J. Schmidhuber, “A first look at music composition using lstm recurrent neural networks,” Istituto Dalle Molle Di Studi Sull Intelligenza Artificiale, vol. 103, p. 48, 2002. 

- [37] C.-Z. A. Huang, A. Vaswani, J. Uszkoreit, I. Simon, C. Hawthorne, N. Shazeer, A. M. Dai, M. D. Hoffman, M. Dinculescu, and D. Eck, 

- “Music transformer: Generating music with long-term structure,” in International Conference on Learning Representations, 2018. 

- [38] C.-Z. A. Huang, T. Cooijmans, A. Roberts, A. C. Courville, and D. Eck, “Counterpoint by convolution,” in Proceedings of the 18th International Society for Music Information Retrieval Conference, ISMIR 2017, Suzhou, China, October 23-27, 2017, pp. 211–218, 2017. 

- [39] H.-W. Dong, W.-Y. Hsiao, L.-C. Yang, and Y.-H. Yang, “Musegan: Multi-track sequential generative adversarial networks for symbolic music generation and accompaniment,” in Thirty-Second AAAI Conference on Artificial Intelligence, pp. 34–41, 2018. 

- [40] A. Roberts, J. H. Engel, C. Raffel, C. Hawthorne, and D. Eck, “A hierarchical latent vector model for learning long-term structure in music,” in Proceedings of the 35th International Conference on Machine Learning, ICML 2018, Stockholmsmässan, Stockholm, Sweden, July 10-15, 2018, vol. 80 of Proceedings of Machine Learning Research, pp. 4361–4370, 2018. 

- [41] K. Chen, C.-i. Wang, T. Berg-Kirkpatrick, and S. Dubnov, “Music sketchnet: Controllable music generation via factorized representations of pitch and rhythm,” in Proceedings of the 21st International Society for Music Information Retrieval Conference, ISMIR 2020, Oct. 2020. 

- [42] J. Ens and P. Pasquier, “Flexible generation with the multi-track music machine,” in Proceedings of the 21st International Society for Music Information Retrieval Conference, ISMIR 2020, Oct. 2020. 

- [43] K. Choi, C. Hawthorne, I. Simon, M. Dinculescu, and J. H. Engel, “Encoding musical style with transformer autoencoders,” in Proceedings of the 37th International Conference on Machine Learning, ICML 2020, 1318 July 2020, Virtual Event, vol. 119 of Proceedings of Machine Learning Research, pp. 1899–1908, 2020. 

- [44] Z. Wang, D. Wang, Y. Zhang, and G. Xia, “Learning interpretable representation for controllable polyphonic music generation,” in Proceedings of the 21th International Society for Music Information Retrieval Conference, ISMIR 2020, Montreal, Canada, October 11-16, 2020, pp. 662–669, 2020. 

- [45] L.-C. Yang, S.-Y. Chou, and Y.-H. Yang, “Midinet: A convolutional generative adversarial network for symbolic-domain music generation,” in Proceedings of the 18th International Society for Music Information Retrieval Conference, ISMIR 2017, Suzhou, China, October 23-27, 2017, pp. 324–331, 2017. 

- [46] Payne, Christine, “Musenet,” Apr. 2019. Accessed: 2022-02-15, Available: https://openai.com/blog/musenet. 

- [47] R. Guo, I. Simpson, T. Magnusson, C. Kiefer, and D. Herremans, “A variational autoencoder for music generation controlled by tonal tension,” in Proceedings of the 2020 Joint Conference on AI Music Creativity, 2020. 

- [48] A. Pati and A. Lerch, “Latent space regularization for explicit control of musical attributes,” in ICML Machine Learning for Music Discovery Workshop (ML4MD), Extended Abstract, Long Beach, CA, USA, 2019. 

- [49] R. Yang, D. Wang, Z. Wang, T. Chen, J. Jiang, and G. Xia, “Deep music analogy via latent representation disentanglement,” in Proceedings of the 20th International Society for Music Information Retrieval Conference, ISMIR 2019, Delft, the Netherlands, November 4-8, 2019, pp. 596–603, 2019. 

- [50] C. Hawthorne, A. Stasyuk, A. Roberts, I. Simon, C.-Z. A. Huang, S. Dieleman, E. Elsen, J. H. Engel, and D. Eck, “Enabling factorized piano music modeling and generation with the maestro dataset,” in 7th International Conference on Learning Representations, ICLR 2019, New Orleans, LA, USA, May 6-9, 2019, 2019. 

- [51] H. H. Tan and D. Herremans, “Music fadernets: Controllable music generation based on high-level features via low-level feature modelling,” in Proceedings of the 21st International Society for Music Information Retrieval Conference, ISMIR 2020, Oct. 2020. 

- [52] B. Krueger, “Classical piano midi page.” Accessed: 2022-02-15, Available: http://www.piano-midi.de. 

- [53] D. D. Johnson, “Generating polyphonic music using tied parallel networks,” in Computational Intelligence in Music, Sound, Art and Design (J. Correia, V. Ciesielski, and A. Liapis, eds.), vol. 10198 of Lecture Notes in Computer Science, pp. 128–143, Springer, 2017. 

- [54] Spotify, “Spotify for developers.” Accessed: 2022-02-15, Available: https: //developer.spotify.com. 

- [55] P. Skidén, “New endpoints: Audio features, recommendations and user taste.” Accessed: 2022-02-15, Available: https://developer.spotify.com/community/news/2016/03/29/ audio-features-recommendations-user-taste. 

- [56] The Echo Nest, “Plotting music’s emotional valence, 1950-2013.” Accessed: 2022-02-15, Available: https://blog.echonest.com/post/ 66097438564/plotting-musics-emotional-valence-1950-2013, Archived: 

9 

VOLUME 10, 2022 

Sulun _et al._ : Symbolic music generation conditioned on continuous-valued emotions 



https://web.archive.org/web/20180604003930/https://blog.echonest.com/ post/66097438564/plotting-musics-emotional-valence-1950-2013. 

- [57] AcousticBrainz, “Million song dataset echo nest mapping archive.” Accessed: 2022-02-15, Available: https://labs.acousticbrainz.org/ million-song-dataset-echonest-archive/. 

- [58] C. Donahue, H. H. Mao, Y. E. Li, G. W. Cottrell, and J. J. McAuley, “Lakhnes: Improving multi-instrumental music generation with crossdomain pre-training,” in Proceedings of the 20th International Society for Music Information Retrieval Conference, ISMIR 2019, Delft, The Netherlands, November 4-8, 2019, pp. 685–692, 2019. 

- [59] H.-W. Dong, W.-Y. Hsiao, and Y.-H. Yang, “Pypianoroll: Open source python package for handling multitrack pianoroll,” Proc. ISMIR. Latebreaking paper, 2018. 

- [60] C. Raffel and D. P. Ellis, “Intuitive analysis, creation and manipulation of midi data with pretty midi,” in 15th International Society for Music Information Retrieval Conference Late Breaking and Demo Papers, pp. 84–93, 2014. 

**MATTHEW E. P. DAVIES** received the B.Eng. degree in computer systems with electronics from King’s College London, U.K., in 2001 and the Ph.D. degree in electronic engineering from Queen Mary University of London, U.K., in 2007. From 2007 until 2011, he was a post-doctoral researcher in the Centre for Digital Music, QMUL. In 2013, he worked in the Media Interaction Group, National Institute of Advanced Industrial Science and Technology (AIST). From 2014-2019 



he coordinated the Sound and Music Computing Group at INESC TEC, and is currently a researcher in the Centre for Informatics and Systems of the University of Coimbra (CISUC). His main research interests include music information retrieval, evaluation methodology, and creative music systems. 

- [61] S. Oore, I. Simon, S. Dieleman, D. Eck, and K. Simonyan, “This time with feeling: Learning expressive musical performance,” Neural Computing and Applications, vol. 32, no. 4, pp. 955–967, 2020. 

- [62] A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan, T. Killeen, Z. Lin, N. Gimelshein, L. Antiga, A. Desmaison, A. Köpf, E. Yang, Z. DeVito, M. Raison, A. Tejani, S. Chilamkurthy, B. Steiner, L. Fang, J. Bai, and S. Chintala, “Pytorch: An imperative style, high-performance deep learning library,” in Advances in Neural Information Processing Systems 32: Annual Conference on Neural Information Processing Systems 2019, NeurIPS 2019, 8-14 December 2019, Vancouver, BC, Canada, pp. 8024– 8035, 2019. 

- [63] D. P. Kingma and J. Ba, “Adam: A method for stochastic optimization,” in 3rd International Conference on Learning Representations, ICLR 2015, San Diego, CA, USA, May 7-9, 2015, Conference Track Proceedings, 2015. 

- [64] A. Holtzman, J. Buys, L. Du, M. Forbes, and Y. Choi, “The curious case of neural text degeneration,” in 8th International Conference on Learning Representations, ICLR 2020, Addis Ababa, Ethiopia, April 26-30, 2020, 2020. 

- [65] A. van den Oord, S. Dieleman, H. Zen, K. Simonyan, O. Vinyals, A. Graves, N. Kalchbrenner, A. W. Senior, and K. Kavukcuoglu, “Wavenet: A generative model for raw audio,” in The 9th ISCA Speech Synthesis Workshop, Sunnyvale, CA, USA, 13-15 September 2016, p. 125, 2016. 

- [66] S. Mehri, K. Kumar, I. Gulrajani, R. Kumar, S. Jain, J. Sotelo, A. C. Courville, and Y. Bengio, “Samplernn: An unconditional end-to-end neural audio generation model,” in 5th International Conference on Learning Representations, ICLR 2017, Toulon, France, April 24-26, 2017, Conference Track Proceedings, 2017. 

- [67] P. Dhariwal, H. Jun, C. Payne, J. W. Kim, A. Radford, and I. Sutskever, “Jukebox: A generative model for music,” arXiv preprint arXiv:2005.00341, 2020. 

- [68] V. Kuleshov, S. Z. Enam, and S. Ermon, “Audio super-resolution using neural networks,” in 5th International Conference on Learning Representations, ICLR 2017, Toulon, France, April 24-26, 2017, Workshop Track Proceedings, OpenReview.net, 2017. 

- [69] S. Sulun and M. E. P. Davies, “On filter generalization for music bandwidth extension using deep neural networks,” IEEE J. Sel. Top. Signal Process., vol. 15, no. 1, pp. 132–142, 2021. 

**SERKAN SULUN** received the B.S. degree in electronics engineering from Sabanci University, Istanbul, Turkey, in 2014 and the M.S. degree in electrical and electronics engineering from Koc University, Istanbul, Turkey in 2018. He is currently pursuing the Ph.D. degree in electrical and computer engineering at the University of Porto, while working at Institute for Systems and Computer Engineering, Technology and Science (INESC TEC), in Porto, Portugal. His main research 



**PAULA VIANA** , (Senior Member, IEEE) received the Ph.D. degree in Electrical and Computer Engineering from University of Porto, in 2008. She is currently a Coordinator Professor with the School of Engineering, Polytechnic of Porto, and the Head of the Multimedia Communication Technologies at INESC TEC. She has over 30 years of experience in the area of multimedia content analysis and management, computer vision, and multimedia metadata. She has been coordinating the participation of INESC TEC in several national and European projects. She is the author of several publications, an active reviewer for journals, conferences and of European and Portuguese research projects. She has been involved in the organization of several scientific events, including the Immersive Media Experiences Workshop Series (2013–2015) at ACM Multimedia. 



interest is multimedia signal processing using machine learning; specifically MIDI, audio, image, and video processing using deep neural networks. 

10 

VOLUME 10, 2022
