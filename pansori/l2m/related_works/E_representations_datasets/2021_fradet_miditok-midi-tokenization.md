---
title: "MidiTok: A Python package for MIDI file tokenization"
authors: "Nathan Fradet, Jean-Pierre Briot, Fabien Chhel, Amal El Fallah Seghrouchni, Nicolas Gutowski"
year: 2021
venue: "ISMIR 2021 Late-Breaking Demo"
source_url: "https://archives.ismir.net/ismir2021/latebreaking/000005.pdf"
pdf_url: "https://archives.ismir.net/ismir2021/latebreaking/000005.pdf"
code_url: "https://github.com/Natooz/MidiTok"
relevance_note: >
  MidiTok unifies several symbolic tokenizations including MIDI-Like, REMI, Compound Word, Octuple, and MuMIDI. It is useful for testing representations without reimplementing tokenization and for comparing lyric-aligned event layouts. Pansori experiments can use it as a baseline before adding custom mode and sigimsae event types.
---

# **MIDITOK: A PYTHON PACKAGE FOR MIDI FILE TOKENIZATION** 

**Nathan Fradet**<sup>1</sup><sup>_,_4</sup> **Jean-Pierre Briot**<sup>1</sup> **Fabien Chhel**<sup>2</sup> **Amal El Fallah Seghrouchni**<sup>1</sup> **Nicolas Gutowski**<sup>3</sup> 

1 Sorbonne University, CNRS, LIP6, F-75005 Paris, France 

2 ESEO-TECH / ERIS, 49100 Angers, France 

3 University of Angers, LERIA, 49000 Angers, France 

4 Aubay, Boulogne-Billancourt, France 

nathan.fradet@lip6.fr 

## **ABSTRACT** 

This article presents _MidiTok_ , a Python package to encode MIDI files into sequences of tokens to be used with sequential Deep Learning models like Transformers or Recurrent Neural Networks. It allows researchers and developers to encode datasets with various strategies built around the idea that they share common parameters. This key idea makes it easy to :1) optimize the size of the vocabulary and the elements it can represent w.r.t. the MIDI specifications; 2) compare tokenization methods to see which performs best in which case; 3) measure the relevance of additional information like chords or tempo changes. Code and documentation of _MidiTok_ are on Github<sup>1</sup> . 

## **1. INTRODUCTION** 

From recent progress in Neural NLP have emerged models and methods, such as Transformer and attention mechanisms, which are also used in most recent music-related models [1]. Using symbolic Music with these models requires, as for text, to _tokenize_ this data, i.e. transform it into sequences of tokens to be encoded in embedding vectors afterwards. Lately, research in the field of symbolic music generation highlighted the importance of how music is encoded, i.e. how the notes, its attributes, time and other information are transformed into tokens, grouped and arranged for specific purposes. Most papers legitimately praise the benefits of their encoding strategy compared with others, but sometimes without explicitly stating their key differences or similarities. For this purpose, we created _MidiTok_ , an open-source Python package reproducing the most popular tokenization methods with common parameters, allowing the encoding of symbolic music with different strategies, while representing the exact same information with the same accuracy. 

> 1 github.com/Natooz/MidiTok. MidiTok can be installed with pip. 

> © N. Fradet. Licensed under a Creative Commons Attribution 4.0 International License (CC BY 4.0). **Attribution:** N. Fradet, “MidiTok: A Python package for MIDI file tokenization”, in _Extended Abstracts for the Late-Breaking Demo Session of the 22nd Int. Society for Music Information Retrieval Conf.,_ Online, 2021. 



**Figure 1** . A sheet music and two token representations. 

## **2. TOKENIZATION METHODS** 

_MidiTok_ features the most known tokenization methods. Thus we introduce them below and point to the related articles for details. 

_Midi-Like_ [2], which encodes MIDI messages (Note On, Note Off, Time-shift...) as distinct tokens. 

_Structured MIDI Encoding_ introduced with the Piano Inpainting Application [3]. It is similar to Midi-Like but with Duration tokens instead of Note Off, and a recurring pattern of token type successions. 

_REMI_ in the Pop Music Transformer [4], represents time with Bar and Position tokens, allowing a model to easily understand recurring music patterns. 

_Compound Word_ in CP Transformer [5] is similar to REMI, but uses the associative properties of embeddings to group tokens together. Hence, it reduces the length of the sequence which thus reduces the complexity of the model. This is especially useful for softmax attention mechanism with quadratic complexity. 

_Octuple_ [6], similarly to Compound Word, groups tokens together, and includes the current bar and position, tempo and track information to each embedding. 

_MuMIDI_ introduced with PopMAG [7], groups tokens of each note’s attributes and includes a beat and bar wise positional encoding. 

The motivation of our work is twofold: 1) Take advantage of each best tokenization method, 2) Benefit from a fair comparison framework (see Section 3). 

A.t.o.w. MidiTok only considers 4/4 time signature, i.e. bars are always considered with 4 beats. 

## **3. COMMON TOKENIZATION PARAMETERS** 

In _MidiTok_ , each tokenization method contains four parameters ensuring that notes and their attributes are represented with the same precision. Figure 2 shows the common operation flow of _MidiTok_ . The following flexible parameters allow to reduce the length of a vocabulary _V_ , which is often desired to reduce the perplexity of a model’s predictions: 

- pitch_range: Specifies the minimum and maximum pitch values. Whereas pitch can take values from 0 to 127, the General MIDI 2 specifications<sup>2</sup> details the recommended pitch ranges for each program (i.e., instrument). In _MidiTok_ the default pitch range starts from 21 to 108, which covers every recommended pitch values from the specifications. 

- nb_velocities: Is the number _n_ of velocity values to represent. The velocities of a MIDI, from 0 to 127, will be quantized into _n_ values. 

- beat_res: Specifies the sample rates per beat and the beat ranges to apply them. This parameter is given as a map, for instance {(0,4): 8, (4,12): 4 } where beats 1 to 4 will be quantized at 8 samples per beat, and beats 5 to 12 at 4 samples per beat. This allows the creation of accurate duration and time-shift values for short notes and less accurate values for longer notes. The latter tend to occur less often in most cases. 

- additional_tokens: Represents the additional tokens to be included, they are described in the next Section. 



<!-- Start of picture text -->
Tokenize Save<br>? ?<br>Load and<br>* .mid - MIDI  M Tokens  x * .json<br>quantize<br>6 6<br>Convert Load<br><!-- End of picture text -->

**Figure 2** . The main operation flow of MidiTok. 

## **4. ADDITIONAL TOKENS** 

Similarly to the featured encoding methods, _MidiTok_ proposes to include additional tokens within the sequences. We depict them below: 

- chord: Indicates that a chord is being played at the current time step. In _MidiTok_ we designed a simple and efficient time-step based algorithm to detect chords. 

are within a music part, instead of just moving in time. 

- tempo: Informs of the current tempo. This additional token type operates with two parameters: the tempo range (minimum and maximum tempo) and the number of tempo values to quantize this range. 

Furthermore, MidiTok offers to include program tokens in the vocabulary if ones need them, for multitrack tasks for instance. We plan to include Control Change messages to bring further more expressive information and allow a model to generate MIDI effects such as the sustain pedal or modulation wheel. 

## **5. CASE STUDY AND FUTURE WORK** 

This section presents a short case study of _MidiTok_ . When using transformer networks, sequence length is a well known bottleneck due to the quadratic complexity of the dot product attention mechanism. With this concern in mind, researchers found ways to reduce sequence lengths, creating methods like _Compound Word_ [5] or _Octuple_ [6]. 

We tokenized the MetaMIDI<sup>3</sup> [8] and GiantMIDI [9] datasets with four methods and measured the average sequence lengths, reported in Table 1. We used pitches from 21 to 108, 32 velocities, beat resolutions of {(0,8): 8, (8,16): 4, (16,32): 2} and no additional tokens. 

We first notice that the CP Word strategy reduces the length by more than half in every case. Other strategies give similar results, which depends on the characteristics of the MIDI files. MIDI-Like will be shorter than Structured for MIDIs with chords, and vice versa. 

These numbers are however to be considered depending on other criteria. We begin to see efficient transformers [10, 11] taking benefit of the kernel trick to reduce the complexity of attention from _O_ ( _L_<sup>2</sup> ) to _O_ ( _L_ ) with very few assumptions. These models are used in [3, 5] and show good results that could question the interest of sequence length reduction strategies. With these questions, our current research aims to measure which tokenization methods perform best for various cases, tasks, attention mechanisms, positional encodings and datasets. 

**Table 1** . Average length of token sequences. 

|Dataset|M-Like|Structured|REMI|CP Word|
|---|---|---|---|---|
|MetaMIDI|1772|1791|1701|806|
|GiantMIDI|13281|14269|12761|5626|



## **6. CONCLUSION** 

- rest: Acts as a "Time-Shift" event moving the time from section where no note is being played. Rests are key elements in music as they are part of the overall texture. Similarly to sheet music where rests help a musician to read, it might be beneficial to explicitly inform a deep learning model where the rests 

> 2 See the MIDI Manufacturers Association website 

This article presents _MidiTok_ , a convenient package for tokenizing MIDI files featuring multiple strategies with common and flexible parameters. We expect it to facilitate the task of tokenizing MIDI files for research topics such as symbolic music generation or information retrieval. 

> 3 Actually a subset of 33,027 distinct MIDI files from a weighted graph matching of the MIDI-Audio scores. 

## **7. ACKNOWLEDGEMENT** 

We thank Eric Remilleret and Didier Giot for their support, and Aubay for funding this work. 

- [11] A. Katharopoulos, A. Vyas, N. Pappas, and F. Fleuret, “Transformers are rnns: Fast autoregressive transformers with linear attention,” in _International Conference on Machine Learning_ . PMLR, 2020, pp. 5156–5165. 

## **8. REFERENCES** 

- [1] J.-P. Briot, G. Hadjeres, and F.-D. Pachet, _Deep Learning Techniques for Music Generation_ , ser. Computational Synthesis and Creative Systems. Springer International Publishing, 2020. [Online]. Available: https://www.springer.com/gp/book/9783319701622 

- [2] S. Oore, I. Simon, S. Dieleman, D. Eck, and K. Simonyan, “This time with feeling: Learning expressive musical performance,” _Neural Computing and Applications_ , vol. 32, p. 955967, 2018. 

- [3] G. Hadjeres and L. Crestel, “The piano inpainting application,” in _arXiv: 2107.05944_ , 2021. 

- [4] Y.-S. Huang and Y.-H. Yang, “Pop music transformer: Beat-based modeling and generation of expressive pop piano compositions,” ser. MM ’20. New York, NY, USA: Association for Computing Machinery, 2020, p. 11801188. [Online]. Available: https: //doi.org/10.1145/3394171.3413671 

- [5] W.-Y. Hsiao, J.-Y. Liu, Y.-C. Yeh, and Y.-H. Yang, “Compound word transformer: Learning to compose full-song music over dynamic directed hypergraphs.” AAAI Conference on Artificial Intelligence, 2021. 

- [6] M. Zeng, X. Tan, R. Wang, Z. Ju, T. Qin, and T.-Y. Liu, “Musicbert: Symbolic music understanding with large-scale pre-training,” in _arXiv: 2106.05630_ , 2021. 

- [7] Y. Ren, J. He, X. Tan, T. Qin, Z. Zhao, and T.-Y. Liu, “Popmag: Pop music accompaniment generation,” in _Proceedings of the 28th ACM International Conference on Multimedia_ , ser. MM ’20. New York, NY, USA: Association for Computing Machinery, 2020, p. 11981206. [Online]. Available: https: //doi.org/10.1145/3394171.3413721 

- [8] J. Ens and P. Pasquier, “Building the metamidi dataset: Linking symbolic and audio musical data,” in _Proceedings of 22st International Conference on Music Information Retrieval, ISMIR_ , 2021. 

- [9] Q. Kong, B. Li, J. Chen, and Y. Wang, “Giantmidipiano: A large-scale midi dataset for classical piano music,” in _Transactions of the International Society for Music Information Retrieval, ISMIR_ , 2021. 

- [10] K. M. Choromanski, V. Likhosherstov, D. Dohan, X. Song, A. Gane, T. Sarlos, P. Hawkins, J. Q. Davis, A. Mohiuddin, L. Kaiser, D. B. Belanger, L. J. Colwell, and A. Weller, “Rethinking attention with performers,” in _International Conference on Learning Representations_ , 2021. [Online]. Available: https://openreview.net/forum?id=Ua6zuk0WRH
