---
title: "Radif Corpus: A Symbolic Dataset for Non-Metric Iranian Classical Music"
authors: "Maziar Kanani, Seán O’Leary, James McDermott"
year: 2025
venue: "ISMIR 2025"
source_url: "https://arxiv.org/abs/2507.10456"
pdf_url: "https://arxiv.org/pdf/2507.10456.pdf"
code_url: "https://zenodo.org/records/17811549"
relevance_note: >
  The Radif Corpus represents non-metric Iranian classical music with dastgah/avaz labels, quarter tones, and pitch bends. It is a useful non-Western analogue for representing modal identity when a fixed Western key is insufficient. Its non-metric and microtonal decisions provide design ideas for Pansori phrase timing and ornament-aware symbolic data.
---

# **Radif Corpus: A Symbolic Dataset for Non-metric Iranian Classical Music** 

Maziar Kanani<sup>1</sup> , Seán O’Leary<sup>2</sup> , James McDermott<sup>1</sup> 

1University of Galway, Ireland 

2Technological University Dublin, Ireland 

m.kanani1@universityofgalway.ie sean.oleary@tudublin.ie james.mcdermott@universityofgalway.ie 

## **Abstract** 

Non-metric music forms the core of the repertoire in Iranian classical music. _Dastg¯ahi_ music serves as the underlying theoretical system for both Iranian art music and certain folk traditions. At the heart of Iranian classical music lies the _radif_ , a foundational repertoire that organizes melodic material central to performance and pedagogy. 

In this study, we introduce a digital corpus representing the complete non-metrical _radif_ repertoire, covering all 13 existing components of this repertoire. We provide MIDI files (about 281 minutes in total) and data spreadsheets describing notes, note durations, intervals, and hierarchical structures for 228 pieces of music. We faithfully represent the tonality including quarter-tones, and the non-metric aspect. Furthermore, we provide supporting basic statistics, and measures of complexity and similarity over the corpus. 

Our corpus provides a platform for computational studies of Iranian classical music. Researchers might employ it in studying melodic patterns, investigating improvisational styles, or for other tasks in music information retrieval, music theory, and computational (ethno)musicology. 

## **1 Introduction** 

While ethnic music traditions from around the world have recently gained more attention in computational research, many still lack the necessary datasets to support such studies. Iran, with its rich diversity of ethnic and folk musical traditions, offers great potential for computational analysis that reflects its regional musical identity. 

In this work, we take a step toward by introducing a dataset specifically focused on Iranian non-metric classical music, aiming to support and inspire future studies in this area. We begin by introducing Iranian classical music and its core repertoire, the _radif_ . After reviewing previously published datasets, we present our own dataset in 

detail. Finally, we provide a statistical and visual overview of the dataset, which can serve as a useful reference for researchers and practitioners. 

### **1.1 Foundations of Iranian Classical Music** 

Iranian classical music comes from a larger style of music called _dastg¯ahi_ music. This term describes the theoretical framework underlying Iranian classical music and certain styles of Iranian folk music, such as _bakhti¯ari_ . The core repertoire of Iranian classical music is _radif_ (literally "order"), a structured collection of melodies transmitted across generations and foundational to performance and pedagogy. 

_Radif_ is a collection of melodies organized into a specific sequence, typically divided into 12 subcategories (traditionally 13). Out of these, seven are primary subcategories known as _dastg¯ah_ , and five (respectively six) are secondary, referred to as _¯av¯az_ , which can also be considered as smaller _dastg¯ah_ and serve as subcategories for the primary seven. Each of these subcategories is known for its distinctive characteristics. They are typically recognized based on their main mode (Introduced in the first _g¯usheh_ ), the functional roles of their tones within that mode, and the specific sequence of _g¯ushehs_ within them. 

The _dastg¯ahs_ are: _shur_ , _seg¯ah_ , _nav¯a_ , _hom¯ay¯un_ , _chah¯arg¯ah_ , _m¯ah¯ur_ , and _r¯astpanjg¯ah_ . 

The _¯av¯azes_ are: _bay¯at-e-kord_ , _bay¯at-e-tork_ (also referred to as _bay¯at-e-zand_ ), _dasht¯ı_ , _ab¯u’at¯a_ , _afsh¯ar¯ı_ , and _bay¯at-eesfah¯an_ . 

Among the six _¯av¯azes_ , _bay¯at-e-esfah¯an_ is a subcategory of the _hom¯ay¯un_ , while the remaining are subcategories of the _shur_ . In many accounts, _radif_ is considered to have 5 _¯av¯azes_ , as _bay¯at-e-kord_ is often omitted. The reason is that most experts dispute the requirement of recognizing it as a independent _¯av¯az_ . In this study, we have included _bay¯at-ekord_ to ensure a complete representation. 

Each of these subcategories comprises pieces called _g¯ushehs_ . These _g¯ushehs_ can range from being as brief as 

1 

a single sentence to as extensive as a full composition, with performances lasting several minutes. 

_G¯ushehs_ can be divided into three types: modal, melodic, and rhythmic. Modal _g¯ushehs_ are played to introduce a mode as a small framework for improvisation. Melodic _g¯ushehs_ introduce a specific melody and its variations, where that specific melody remains fixed in different performance versions. Rhythmic _g¯ushehs_ represent a specific rhythm and its variations. The same _g¯usheh_ names may appear in different _dastg¯ahs_ or _¯av¯azes_ . _Kereshmeh_ is a rhythmic _g¯usheh_ that appears multiple times in the _radif_ , sharing the same rhythmic pattern in each case. Another example is _haz¯ın_ , a melody that is performed in different modes; it is classified as a melodic _g¯usheh_ . _Qaracheh_ is an example of a modal _g¯usheh_ that appears in more than one _dastg¯ah_ . 

The term _¯av¯az_ has three meanings: 1) broadly, it refers to singing; 2) more generally, it refers to Iranian non-metric music; and 3) more specifically, it signifies the segments of _radif_ that are smaller than a _dastg¯ah_ . This study focuses on the third definition, though the other two meanings are clarified where relevant. 

Non-metric music refers to musical organization that lacks regular meter while potentially maintaining other temporal structures [1]. The distinction between non-metric music and free-rhythm music centers on the preservation of proportional durational relationships. [2] defines free rhythm as “the rhythm of music without perceived periodic organization,” encompassing music where temporal organization serves non-rhythmic goals such as text transmission or melodic exposition. We consider that **non-metric music** maintains relative proportional relationships between note durations despite lacking metrical organization, while **freerhythm music** may abandon proportional consistency entirely. 

Tsuge discusses the concept of non-metric music and emphasizes its greater importance in Iranian music compared to other traditions [3]. He explains that the rhythmic structure of _¯av¯az_ (second definition) music is mainly based on the poetic rhythm system, where a repeating pattern of different number and size of syllables shapes its rhythm. This structure is closely connected to the nature of the Persian (Farsi) language and its classical poetry system which plays a significant role in how the melody is formed and perceived. Kanani and Azadehfar [4] described the key _¯av¯az_ (second definition) patterns commonly found in non-metric traditional Iranian vocal music. 

The exact origins of the _radif_ system in Iranian music are not clearly defined. Some sources, like Bruno Nettl, believe it originated in the 17th century, while others suggest the 18th century as the starting point [5–7]. What is clear, however, is that _radif_ developed from the late Safavid era (1670s-1730s) through to the mid-Q¯aj¯ar period (1850s). 

The lack of precise dating can be linked to the oral tradition of this music and the absence of recording technology at the time. 

It is believed that _radif_ was created to support the teaching of musical modes and to enhance skills in improvisation and modulation within Iranian art music [8]. The same _radif_ can be interpreted differently by different musicians, and once a student becomes a master, they are able to develop their own version of the _radif_ . Over time, many prominent music masters have created their own interpretations, leading to different versions of _radif_ . These musicians developed their _radif_ based on their personal understanding, experience, and expression of Iranian modes, either for their own performances or to teach younger learners. Traditionally, _radif_ was passed down orally from master to student, preserving its legacy and technical details through generations. 

The version of _radif_ curated by musician and educator M¯ırz¯a ’Abdoll¯ah has become the most widely used choice in private lessons, university music education and conservatories over the past century. Initially, it was mainly associated with the _t¯ar_ and _set¯ar_ instruments, but today, it has been adapted and performed on many key Iranian instruments, including _kamancheh_ , _sant¯ur_ , _ney_ , _q¯an¯un_ , _o¯ud_ , and _qeychak_ . 

### **1.2 Exploring Datasets** 

In recent years, the creation and sharing of digital music corpora has gained significant attention among researchers in areas such as music information retrieval, computational musicology, and natural language processing. Various studies have demonstrated that well-curated datasets can facilitate analysis of both symbolic and audio musical features, thereby promoting new insights into musical traditions [9,10], styles, and technologies. 

Many music information retrieval (MIR) corpora are primarily audio-based, with annotations for pitch, timing, structural information, etc., e.g. [11, 12], while others are symbolic / score-based. Of the latter, some are based on automated reading of paper scores [13]. Ours differs in that we have manually written the digital score. 

Considering other musical traditions in the geographical region, there is no symbolic corpus available for Arabic Maq¯am music, whereas a symbolic corpus does exist for Turkish Makams, known as SymbTr [14]. 

There are some audio datasets related to these musical traditions, such as the _Dunya_ corpus, which includes Turkish Makam [15], Carnatic, Hindustani [16], Beijing Opera [17], and Arab-Andalusian music [18]. The Dunya corpus is part of a larger project called CompMusic [19]. 

In [20], the authors introduce a MIDI dataset for the M¯ırz¯a ’Abdoll¯ah _radif_ , which, to the best of our knowledge, 

2 

is the first study of its kind in this field. Furthermore, in our previous work, we introduced the Shour Corpus [21], which is used in our study on discovering patterns and producing meaningful variations through grammatical representation (compression) in this musical style. 

KUG Dastg¯ahi [22] and [23] are two audio datasets for Iranian music. Nava [24] is an audio dataset designed for Iranian instrument recognition, while Ar-MGC is a dataset for Arabic music genre classification [25]. 

### **1.3 Our Contribution** 

A symbolic dataset encompassing the full _radif_ along with multiple representations, hierarchical structure, and statistical metadata has been lacking in the literature. This led us to create the Radif Corpus, which includes all nonmetric pieces from M¯ırz¯a ’Abdoll¯ah’s _radif_ . Out of the several transcriptions of M¯ırz¯a ’Abdoll¯ah’s _radif_ , we have selected the edition titled “Radif Analysis - based on the notation of M¯ırz¯a ’Abdoll¯ah’s _radif_ with annotated visual description” by Dariush Talai [26]. This edition consists of a recorded performance, together with a score derived from the performance, notated with hierarchical structure. Although _radif_ also includes some metric pieces, which are usually performed at the end of each _dastg¯ah_ / _¯av¯az_ , our corpus excludes them as we are focusing on non-metric music. Figure 1 presents an example of a transcription from the book. 

In [19], Serra identified five critical criteria for corpora in the CompMusic project: Purpose, Coverage, Completeness, Quality, and Reusability. These are criteria that we also considered in our work. Our purpose has already been stated; Coverage and Completeness are achieved by including an entire _radif_ collection. Regarding Quality, we believe the transcription is accurate, as it has been double-checked by one of the authors who is an expert in this musical style. Reusability is addressed by providing open data in a documented format. 

This corpus is a resource for MIR, computational musicology, and ethnomusicology, enabling applications such as melodic pattern recognition, automatic transcription, and mode classification. It enables symbolic music generation and AI-assisted improvisation. The dataset also facilitates cross-cultural music studies, allowing for comparative analysis with Turkish Makams and Arabic Maqams, as well as phrase-level examinations of melodic progression. Additionally, its structured format aids computational analysis of non-metric rhythm and hierarchical structure understanding, making it a foundational dataset for exploring Iranian classical music in both traditional and computational domains. 



**Figure 1:** Transcription sample from Dariush Talai’s “Radif Analysis," illustrating the second _g¯usheh_ structure in the _shur dastg¯ah_ . The three white boxes indicate the main structural divisions, while the last white box contains a further sub-division marked in gray. 

## **2 Radif Corpus Description** 

Our corpus includes all these _dastg¯ahs_ / _¯av¯azes_ , featuring 228 non-metric _g¯ushehs_ . The MIDI files contain a total of 43,441 notes, with a total playback duration of approximately 16,825 seconds (about 281 minutes). 

The dataset represents each musical piece as a sequence of notes, where for each note we store microtonal pitch, duration, pitch (quarter tones), interval, MIDI pitch number and MIDI bend. Data formats are csv files and MIDI files, which have been manually transcribed from the book. 

Additionally, we provide MusicXML files converted from the CSV data. These XML files preserve the microtonal pitch information using fractional <alter> values following MusicXML 4.0 standards. For non-metric rhythm representation, we use flexible time signatures that accommodate the total duration of each piece. However, we note that some current music notation software implementations show limitations in both microtonal playback and non-metric representation. We observed that quarter-tones are not played back correctly, and the software tends to generate complex time signatures (e.g., 342/8) as a workaround for representing non-metric music, which, while functional, 

3 

may not provide an aesthetically ideal notation display. The MusicXML conversion script is included in the repository for researchers who wish to experiment with different notation software or contribute to improving microtonal MusicXML rendering capabilities. These files don’t represent hierarchical structures. 

The dataset includes several figures that are explored further in the continuation of this paper. Our digital version exactly mimics the paper source, while to simplify the dataset and avoid additional complexity, grace notes or ornaments are not included in the dataset. 

The accurate representation of Iranian classical music involves dealing with two main issues: non-metric rhythm and micro-tonal pitch. In the following subsections, we describe our methods to address these challenges. 

**Tonality.** Notes are symbolized by _C, D, E, F, G, A, B_ , with accidental signs including flat (<sup>Z</sup> ), _Koron_ ( _k_ ), _Sori_ ( _s_ ), and sharp (<sup>\</sup> ). Here, “Koron” and “Sori” indicate microtonal adjustments specific to Iranian music - quarter tones lower and higher, respectively. 

**Chromatic Scale.** Although these intervals suggest a 24-quarter-tone chromatic scale per octave, which can be seen in some contemporary compositions, Iranian instruments traditionally employ only 18 specific notes: C, D<sup>Z</sup> , D _k_ , D, E<sup>Z</sup> , E _k_ , E, F, Fs, F<sup>\</sup> , G _k_ , G, A<sup>Z</sup> , A _k_ , A, B<sup>Z</sup> , B _k_ , B, with corresponding quarter-tone intervals: 2, 1, 1, 2, 1, 1, 2, 1, 1, 1, 2, 1, 1, 2, 1, 1. 

**MIDI.** Pitch bend is a commonly used method for representing microtones in MIDI files in microtonal music styles. To encode Koron, we assign it a MIDI note number one semitone lower than the natural note and a pitch bend, i.e. increase of 2048 (a quarter tone); for Sori, the MIDI note number is the same as the natural, with a pitch bend increase of 2048. 

**Octaves.** We consider the lowest note in the first _g¯usheh_ of each _dastg¯ah_ / _¯av¯az_ as the start note of the main octave. For example in the first _g¯usheh_ of our corpus the lowest note is F3 so the main octave is from F3 to F4. The music in the main octave is represented only by its symbols and accidental signs (if any are present). For notes in octaves other than the main one, we use ‘+’ or ‘-’ followed by a number to indicate the number of octaves above or below the main octave. For example, an A _k_ from one octave higher than the main octave would be written as A _k_ +1. 

**Intervals.** The Intervals column represents the pitch difference between consecutive notes, with "1" indicating a quarter-tone step. 

**Durations.** The term non-metric does not mean the same as free rhythm. In this musical style, notes are related to each other through proportional duration differences, with some being longer or shorter than others. These relationships create the rhythmic structure, which is mostly fixed and not altered by the performer. While the exact durations 



<!-- Start of picture text -->
07 - Gabri<br>50<br>40<br>30<br>20<br>10<br>0<br>Interval<br>Frequency<br>4 3 2 1 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14<br><!-- End of picture text -->

**Figure 2:** Interval histogram of _Gabri_ , a _g¯usheh_ in _ab¯u’at¯a_ 

are not strictly defined, they can be categorized into four main types: very short, short, long, and very long. These can be said to correspond to sixteenth, eighth, quarter, and half notes [26] and are numerically represented as 1, 2, 4, and 8 in the corpus, where 1 rhythmic unit is equivalent to 1 sixteenth note. 

**Greater Hierarchical Structures.** We also documented the hierarchical structure of each piece, as provided in the original printed source (see Figure 1). In our notation, brackets represent hierarchical relationships, forming a tree structure. An open-bracket “[” in the datasheet marks the beginning of a tree node, with following notes representing the contents of a section or subsection until the matching close-bracket “]”. Each tune is enclosed within brackets, representing the root node. Additional pairs of brackets define child nodes, which can themselves contain further subsections, forming a nested hierarchy. 

For example, in Figure 1, the abstract hierarchical structure can be represented as [ [ ] [ ] [ [ ] ] ]. The outer brackets enclose the entire tune. The second pair of brackets defines the first section, covering the first three lines in Figure 1. The third pair corresponds to the section spanning lines three to six. The next open bracket is followed by another open bracket, indicating the presence of a subsection, which corresponds to lines eight and nine. The subsection is highlighted in the last line. 

## **3 Statistical and Visual Overview** 

In the dataset, for each _g¯usheh_ , we provide both a pitch histogram and an interval histogram. Figure 2 provides an example of the interval histogram for a _g¯usheh_ . 

Each _dastg¯ah_ or _¯av¯az_ comes with a spreadsheet giving information about its _g¯ushehs_ , like the number of notes and total duration. Table 1 presents the number of _g¯ushehs_ in each _dastg¯ah_ or _¯av¯az_ , along with the number of notes, duration in both units and seconds, and pitch range. 

_M¯ah¯ur_ has the highest number of _g¯ushehs_ with 34, followed by _chah¯arg¯ah_ with 31 and _shur_ with 29. It also con- 

4 

tains the largest number of notes, with 6104 in _m¯ah¯ur_ , 5788 in _chah¯arg¯ah_ , and 4830 in _shur_ . These three also have the longest durations, with values of 12480, 11606, and 9839 rhythmic units, respectively. 

_Afsh¯ar¯ı_ has the fewest _g¯ushehs_ with 4, followed by _bay¯at-e-esfah¯an_ with 5, and _dasht¯ı_ and _bay¯at-e-kord_ with 6 each. The shortest _dastg¯ah_ / _¯av¯az_ in terms of duration is _dasht¯ı_ , with 1308 notes and a duration of 2685 units, followed by _bay¯at-e-kord_ with 1360 notes and a duration of 2432 units. _afsh¯ar¯ı_ is the third shortest, with 1520 notes and a duration of 2681 units. 

Regarding individual _g¯ushehs_ , _kereshmeh_ in _seg¯ah_ is the shortest _g¯usheh_ in the corpus, while _bay¯at-e r¯aje’ va for¯ud_ in _bay¯at-e-esfah¯an_ is the longest. 

|_dastg¯ah_/_¯av¯az_|_g¯usheh_<br>Count|Number<br>of<br>Notes|Total<br>Duration<br>(unit)|MIDI Perfor-<br>mance Dura-<br>tion(second)|Pitch Range|
|---|---|---|---|---|---|
|_Shur_|29|4830|9839|1966|[F,A<sup>Z</sup>+2]|
|_Bay¯at-e-kord_|6|1360|2432|486|[G-1,A<sup>Z</sup>+1]|
|_Dasht¯ı_|6|1308|2685|536|[F-2,G+1]|
|_Bay¯at-e-tork_|16|2544|4986|996|[F-1,G+1]|
|Abuata|7|2194|3959|791|[F,A<sup>Z</sup>+1]|
|_Afsh¯ar¯ı_|4|1520|2681|536|[F-1,A<sup>Z</sup>+1]|
|_Seg¯ah_|20|3283|6559|1310|[F,F+2]|
|_Nav¯a_|19|3252|5975|1194|[D-1,C+1]|
|_Hom¯ay¯un_|27|5323|9780|1954|[D,F+2]|
|_Bay¯at-e-esfah¯an_|5|1669|3264|652|[D-1,F<sup>\</sup>+1]|
|_Chah¯arg¯ah_|31|5788|11606|2319|[C-1,G+2]|
|_M¯ah¯ur_|34|6104|12480|2493|[C-1,G+2]|
|_R¯astpanjg¯ah_|24|4266|7958|1590|[D-1,C+2]|



**Table 1:** Summary of _g¯usheh_ information for each _dastg¯ah_ and _¯av¯az_ , including the number of _g¯ushehs_ , total notes, duration in units and seconds and pitch range. 

### **3.1 Melodic Progression** 

One of the main objectives when a musician performs a complete concatenated _dastg¯ah_ is to follow _seyr_ , or melodic movement [27]. In traditional Iranian music, _seyr_ refers to the progression of melodies within a piece, shaping the overall pitch direction of the music through its introduction, development, climax, and resolution. 

_Seyr_ underlines the importance of transitional notes and melodic phrases in establishing the identity and modal character of the piece. These elements play a crucial role in guiding the melodic flow from one section to another, ensuring a coherent and expressive musical journey. 

Each _dastg¯ah_ / _¯av¯az_ folder includes a pitch contour plot to show its _seyr_ . The pitch contour plot illustrates how the melody and pitch evolve across different _g¯ushehs_ . 

is treated. In Western music, the tonic (or root note) is the main pitch around which a key is built, providing a sense of stability and resolution. In contrast, Iranian music uses the concept of _sh¯ahed_ , a pitch that is emphasized or serves as a focal point within an _¯av¯az_ or _dastg¯ah_ , but does not necessarily act as the final resting note. The _sh¯ahed_ can shift or be re-emphasized within a _dastg¯ah_ / _¯av¯az_ performance. Additionally, Persian music distinguishes between the _sh¯ahed_ (point of focus), _Ist_ (stops or longer rests through phrases of melody) and _Khatemeh_ (cadential notes), while in Western theory, the tonic usually plays all three roles. Due to these differences, the _sh¯ahed_ and tonic may occasionally coincide, but they represent distinct concepts. Understanding this distinction is essential for analyzing the structure and phrasing of Iranian classical music. We don’t annotate any of these concepts in the dataset as there is some ambiguity in them and they are not provided in the source. 

Fig. 3 shows the frequency of occurrence of each pitch in each tune. This plot can be adapted for studying pitch functionality in each _g¯usheh_ . It also shows how the most repeated pitch has shifted. This heat map can be found in the dataset for each _dastg¯ah_ / _¯av¯az_ . 

### **3.3 Complexity Analysis** 

McCormack et al. [28] argue that complexity is fundamental to human creativity and observe that most art occupies a middle ground—neither too simple nor too complex. Our previous works [21, 29, 30] and ongoing research attempt to compare musical complexity across different pieces. We calculated the normalized Pathway Assembly Index (PAI) [31] to assess the complexity of each _g¯usheh_ . The PAI represents the number of steps needed to reconstruct a melody through the binary concatenation of pitches and previous concatenations (e.g., {a, b, c, d, r} -> ca -> ab -> ra -> cad -> abra -> cadabra -> abracadabra [31] gives PAI=7). The normalized PAI is the PAI divided by the tune length. Figure 4 displays the normalized PAI for _¯av¯az bay¯at-eesfah¯an_ , where we calculate PAI over the tune represented as pitches, and then separately over the tune represented as intervals. Across the dataset, the average PAI is 0.47. Specifically, _shur_ (pitch) shows the highest complexity at 0.51, while _afsh¯ar¯ı_ (pitch) records the lowest at 0.36. Higher complexity means less repetitive patterns. We didn’t observe any consistent trend in complexity within _dastg¯ah_ / _¯av¯az_ . 

### **3.4 Similarity Analysis** 

### **3.2 Analyzing the Functionality of Pitches** 

One of the other key differences between Iranian classical music and Western music lies in how the central pitch 

An interesting aspect is the comparison of similarities within each _dastg¯ah_ / _¯av¯az_ and across the entire dataset. We analyzed similarity using normalized Damerau-Levenshtein 

5 



<!-- Start of picture text -->
1.0<br>0 0 0 0 0.028 0 0 0.045 0 0.022 0 0.008 0.007 0 0 0<br>0 0 0 0.006 0.073 0 0 0.269 0 0.174 0.299 0.041 0.034 0 0 0<br>0 0 0.020 0.045 0.123 0.071 0.096 0.179 0 0.239 0.325 0.187 0.123 0 0 0 0.8<br>0.009 0.028 0.088 0.158 0.162 0.205 0.231 0.194 0.223 0.261 0.156 0.220 0.199 0.056 0.014 0.038<br>0.255 0.280 0.291 0.313 0.263 0.429 0.365 0.119 0.436 0.152 0.091 0.195 0.260 0.249 0.078 0.101 0.6<br>0.340 0.449 0.355 0.310 0.251 0.232 0.250 0.149 0.277 0.130 0.065 0.220 0.267 0.365 0.310 0.275<br>0.264 0.187 0.207 0.110 0.078 0.054 0.058 0.045 0.064 0.022 0.039 0.106 0.103 0.203 0.381 0.283<br>0.075 0.028 0.032 0.003 0.011 0 0 0 0 0 0.026 0.024 0.007 0.081 0.181 0.199 0.4<br>0.057 0.028 0.008 0.003 0.011 0.009 0 0 0 0 0 0 0 0.030 0 0.104<br>0 0 0 0 0 0 0 0 0 0 0 0 0 0.010 0 0 0.2<br>0 0 0 0 0 0 0 0 0 0 0 0 0 0.005 0 0<br>0 0 0 0.052 0 0 0 0 0 0 0 0 0 0 0.036 0<br>0.0<br>Gusheh<br>G+1<br>F+1<br>Eb<br>D<br>C<br>Bb<br>Ak<br>G<br>Microtonal Pitch F<br>Ek-1 Normalized Frequency<br>D-1<br>F-1<br>01 - Daramad-e Avval 02 - Dogah 03 - Daramad-e Dovvom 04 - Daramad-e Sevvom 05 - Haji Hasani 06 - Basteh-Negar 07 - Zanguleh 08 - Khosravani 09 - Naghmeh 10 - Feyli 11 - Shekasteh 12 - Mehrabani 13 - Jameh-daran 14 - Mehdi Zarabi 15 - Ruh ol- arvah 16 - Qatar<br><!-- End of picture text -->

**Figure 3:** Heat map of pitch occurrences across 16 _g¯ushehs_ in _bay¯at-e-tork ¯av¯az_ , shown along the time axis, illustrating tonal functionality in each _g¯usheh_ and shifts in the most repeated tone throughout the melodic progression. 



<!-- Start of picture text -->
0.50<br>0.48<br>0.45<br>0.43<br>0.40<br>0.38 Normalized PAI (Interval)<br>0.35 Normalized PAI (Pitch)<br>0.33<br>Normalized PAI<br>Daramad Jameh-daran Bayat-e Raje va Forud Naghmeh Suz-o godaz<br><!-- End of picture text -->

_dastg¯ah_ / _¯av¯az_ . All except _hom¯ay¯un_ form distinct blocks along the diagonal line that represent these internal similarities. The block in the bottom-right confirms the similarity between _m¯ah¯ur_ and _r¯astpanjg¯ah_ . 

A prominent point along this diagonal corresponds to several _g¯ushehs_ with strong mutual resemblance. In _hom¯ay¯un_ , several _g¯ushehs_ are named after _nor¯uz_ ( _nor¯uz ‘arab’_ , _nor¯uz sab¯a_ , and _nor¯uz kh¯ar¯a_ ), and parts of these are highly similar. These findings could pave the way for further studies based on these musical similarities matrices in future research. 

**Figure 4:** Normalised complexity across _bay¯at-e-esfah¯an_ 

## **4 Availability and Access** 

distance, a method commonly used for melody similarity comparison [32, 33]. Specifically, pitch sequences were compared within each _dastg¯ah_ / _¯av¯az_ , and interval sequences were used for comparisons across the entire dataset. This approach helps to limit the effects of musical transposition and identifies similar motifs’ movements that appear in different sections of the _radif_ . 

Figure 5 presents a similarity matrix for the 228 _g¯ushehs_ in the dataset, with corresponding matrices for each individual _dastg¯ah_ / _¯av¯az_ available in the corpus.<sup>1</sup> 

We added horizontal and vertical lines to visually separate each _dastg¯ah_ / _¯av¯az_ . This figure highlights notable musical resemblances: the short diagonal lines e.g. near bottomcentre indicate strong similarities among some _g¯ushehs_ in _chah¯arg¯ah_ and _seg¯ah_ , as well as among some in _hom¯ay¯un_ and _r¯astpanjg¯ah_ . 

The large square block in the top-left corner suggests that all _dastg¯ahs_ / _¯av¯azes_ within that region (from _sh¯ur_ to _nav¯a_ ) share significant similarities. Furthermore, the figure effectively illustrates the self-similarity within most 

> 1High-resolution version of the similarity matrix: https:// limewire.com/d/IXH5G#ZUZyGVbiqi 

The Radif Corpus is openly available on Zenodo under the DOI: 10.5281/zenodo.15742125. It includes the musical data in CSV MIDI, and MusicXML formats. In addition, it contains supporting figures, pitch and interval histograms, pitch contour plots, and similarity matrices for each _dastg¯ah_ and _¯av¯az_ . 

All materials are released under a CC-BY 4.0 license, allowing for reuse and adaptation with proper credit. Researchers are encouraged to cite this paper when using the dataset in academic or creative work. 

## **5 Conclusion** 

In this paper, we have introduced the Radif Corpus, a comprehensive symbolic dataset for Iranian classical music that covers all 13 _dastg¯ah_ / _¯av¯az_ of this tradition, specifically the non-metric pieces from M¯ırz¯a ’Abdoll¯ah’s _radif_ . This dataset addresses the non-metric core of Iranian art music by documenting microtonal pitch, melodic progressions, and hierarchical structures across 228 pieces. By offering detailed annotations in both MIDI and CSV formats, 

6 



<!-- Start of picture text -->
Shour<br>Bayat-e-kord<br>Dashti<br>Bayat-e-Tork<br>Abuata<br>Afshari<br>Segah<br>Nava<br>Homayoun<br>Bayat-e Esfahan<br>Chahargah<br>Mahour<br>Rast Panjgah<br>Shour Bayat-e-kord Dashti Bayat-e-Tork Abuata AfshariSegah Nava Homayoun Bayat-e EsfahanChahargah Mahour Rast Panjgah<br><!-- End of picture text -->

**Figure 5:** Similarity matrix across the corpus. Light colours indicate high similarity. 

the Radif Corpus provides a valuable platform for research in music information retrieval, music theory, and computational (ethno)musicology. We hope it will inspire future explorations of Iranian classical music and serve as a foundational resource for advancing analytical and creative studies in this domain. 

the author. 

This musical tradition is culturally important, and we have tried to be respectful and careful in how we talk about it and use it. 

The authors declare no conflicts of interest. 

## **References** 

## **6 Acknowledgments** 

This work was conducted with the financial support of the Research Ireland Centre for Research Training in Digitally-Enhanced Reality (d-real) under Grant No. 18/CRT/6224. For the purpose of Open Access, the author has applied a CC-BY public copyright license to any Author Accepted Manuscript version arising from this submission. 

## **7 Ethics Statement** 

Our work uses publicly available music corpora and does not involve human participants directly. The music collection is part of the Iranian classical music tradition, which is not itself owned or copyrighted by any individual composer. The edition we have used is used by permission of 

- [1] F. Lerdahl and R. Jackendoff, _A Generative Theory of Tonal Music_ . Cambridge, Mass.: MIT Press, 1983. 

- [2] M. R. L. Clayton, “Free rhythm: Ethnomusicology and the study of music without metre,” _British Journal of Ethnomusicology_ , vol. 5, no. 1, pp. 323–334, 1996. [Online]. Available: https://oro.open.ac.uk/17650/1/ FreeRhythm.pdf 

- [3] G. Tsuge, “Rhythmic aspects of the âvâz in Persian music,” _Ethnomusicology_ , pp. 205–227, 1970. 

- [4] M. Kanani and M. R. Azadehfar, “Study of tahrir patterns in Iranian classical Radif music based on Mohammadreza Shajarian’s performance,” 2020. 

- [5] B. Nettl, “Music of the Middle East,” _Excursions in world music_ , pp. 54–87, 2012. 

7 

- [6] L. Miller, “The Radif of Persian music, studies of structure and cultural context in the classical music of Iran,” 1993. 

- [7] D. Talaei, _A New Approach to the Theory of Persian Music_ . Tehran, Iran: Mahoor, 1993. 

- [8] H. Farhat, _The Dastg¯ah Concept in Persian Music_ . Cambridge University Press, 2004. 

- [9] C. Papaioannou, I. Valiantzas, T. Giannakopoulos, M. Kaliakatsos-Papakostas, and A. Potamianos, “A dataset for Greek traditional and folk music: Lyra,” _arXiv preprint arXiv:2211.11479_ , 2022. 

- [10] R. De Valk, R. Ahmed, and T. Crawford, “JosquIntab: A dataset for content-based computational analysis of music in lute tablature.” in _ISMIR_ , 2019, pp. 431–438. 

- [11] D. Foster, S. Dixon _et al._ , “Filosax: A dataset of annotated jazz saxophone recordings,” 2021. 

- [12] P. Beauguitte, B. Duggan, and J. D. Kelleher, “A corpus of annotated Irish traditional dance music recordings: Design and benchmark evaluations,” 2016. 

- [13] P. Polykarpidis, D. Kalofonos, D. Balageorgos, and C. Anagnostopoulou, “Three related corpora in middle Byzantine music notation and a preliminary comparative analysis.” in _ISMIR_ , 2022, pp. 306–313. 

- [14] M. K. Karaosmano˘glu, “A Turkish makam music symbolic database for music information retrieval: SymbTr,” in _Proceedings of 13th International Society for Music Information Retrieval Conference; 2012 October 8-12; Porto, Portugal. Porto: ISMIR, 2012. p. 223–228._ International Society for Music Information Retrieval (ISMIR), 2012. 

- [15] B. Uyar, H. S. Atli, S. ¸Sentürk, B. Bozkurt, and X. Serra, “A corpus for computational research of Turkish Makam music,” in _Proceedings of the 1st International Workshop on Digital Libraries for Musicology_ , 2014, pp. 1–7. 

- [16] A. Srinivasamurthy, G. K. Koduri, S. Gulati, V. Ishwar, and X. Serra, “Corpora for music information research in Indian art music,” _Proceedings of the ICMC/SMC Conference_ , pp. 1029–1036, 2014. 

- [17] R. C. Repetto and X. Serra, “Creating a corpus of Jingju (Beijing opera) music and possibilities for melodic analysis.” in _ISMIR_ , 2014, pp. 313–318. 

- [18] M. Sordo, A. Chaachoo, and X. Serra, “Creating corpora for computational research in Arab-Andalusian music,” in _Proceedings of the 1st International Workshop on Digital Libraries for Musicology_ , 2014, pp. 1–3. 

- [19] X. Serra, “Creating research corpora for the computational ctudy of cusic: The case of the CompMusic croject,” in _Audio engineering society conference: 53rd international conference: Semantic audio_ . Audio Engineering Society, 2014. 

- [20] S. Shafiei, “Extracting theory from practice: A computational analysis of the persian radif,” Ph.D. dissertation, City University of New York, 2021. 

- [21] M. Kanani, “Grammatical structure and grammatical variations in non-metric Iranian classical music,” _AIMC 2024 (09/09-11/09)_ , 2024. 

- [22] B. Nikzat and R. Caro Repetto, “Kdc: An open corpus for computational research of Dastg¯ahi music,” in _Proceedings of the 23rd International Society for Music Information Retrieval Conference_ , 2022. 

- [23] P. Heydarian and J. D. Reiss, “A database for Persian music,” in _Proc. of the Digital Music Research Network Summer Conference (DMRN 2005)_ , 2005. 

- [24] B. Baba Ali, A. Gorgan Mohammadi, and A. Faraji Dizaji, “Nava: A Persian traditional music database for the dastg¯ah and instrument recognition tasks,” _Advanced Signal Processing_ , vol. 3, no. 2, pp. 125–134, 2019. 

- [25] L. Almazaydeh, S. Atiewi, A. Al Tawil, and K. Elleithy, “Arabic music genre classification using deep convolutional neural networks (cnns).” _Computers, Materials & Continua_ , vol. 72, no. 3, 2022. 

- [26] D. Talai, _Radif Analysis Based on the Notation of Mirza Abdollah’s Radif With Annotated Visual Description_ . Tehran, Iran: Ney, 2015. 

- [27] M. Chalesh and H. Asa’di, ““seyir” in Persian classical music (case study: Darâmad-e avâz-e bayâteesfahân),” _Journal of Fine Arts: Performing Arts & Music_ , vol. 22, no. 2, pp. 81–91, 2017. 

- [28] J. McCormack, C. Cruz Gambardella, and A. Lomas, “The enigma of complexity,” in _Artificial Intelligence in Music, Sound, Art and Design: 10th International Conference, EvoMUSART 2021, Held as Part of EvoStar 2021, Virtual Event, April 7–9, 2021, Proceedings 10_ . Springer, 2021, pp. 203–217. 

- [29] M. Kanani, S. O’Leary, and J. McDermott, “Graphbased mutations for music generation,” in _Proceedings of the Companion Conference on Genetic and Evolutionary Computation_ , 2023, pp. 1916–1919. 

8 

- [30] M. Kanani, S. O’Leary, and J. McDermott, “Parsing musical structure to enable meaningful variations,” in _AIMC 2023 (forthcoming): The International Conference on AI and Musical Creativity, Sussex, UK, 30th August–1st September_ , 2023. 

- [31] S. M. Marshall, D. Moore, A. R. Murray, S. I. Walker, and L. Cronin, “Quantifying the pathways to life using assembly spaces,” _arXiv preprint arXiv:1907.04649_ , 2019. 

- [32] G. Gillen and J. McDermott, “FONN: Folk N- 

gram aNalysis,” 2021. [Online]. Available: https: //doi.org/10.5281/zenodo.5768216 

- [33] J. M. (NUIG), D. D. (NUIG), A. S. K. (NUIG), P. van Krannenburg (KNAW), J. de Berardinis (KCL), A. P. (UNIBO), A. M. P. (KCL), R. F.-S. (CNAM), and T. Z. (CNAM), “D3.2 analysis of music repositories to identify musical patterns (v1.0),” Polifonia Project, Tech. Rep., 2022. [Online]. Available: https://polifonia-project.eu/wp-content/uploads/ 2022/07/Polifonia_D3.2_V1.0.pdf 

9
