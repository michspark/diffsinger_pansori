---
title: "Creating DALI, a Large Dataset of Synchronized Audio, Lyrics, and Notes"
authors: "Gabriel Meseguer-Brocal, Alice Cohen-Hadria, Geoffroy Peeters"
year: 2020
venue: "Transactions of the International Society for Music Information Retrieval"
source_url: "https://hal.science/hal-02019115/"
pdf_url: "https://arxiv.org/pdf/1906.10606.pdf"
code_url: "https://github.com/gabolsgabs/DALI"
relevance_note: >
  DALI is a large synchronized audio, lyrics, and note dataset built with a teacher-student alignment pipeline. Its multiple lyric granularities and vocal-note alignments are directly relevant to training lyrics-to-MIDI models. A Pansori analogue would need expert correction for mode, non-metric timing, melisma, and ornamentation.
---

# **DALI: A LARGE DATASET OF SYNCHRONIZED AUDIO, LYRICS AND NOTES, AUTOMATICALLY CREATED USING TEACHER-STUDENT MACHINE LEARNING PARADIGM** 

**Gabriel Meseguer-Brocal** 

**Alice Cohen-Hadria** 

## **Geoffroy Peeters** 

Ircam Lab, CNRS, Sorbonne Universit´e, Minist`ere de la Culture, F-75004 Paris, France 

gabriel.meseguerbrocal@ircam.fr, alice.cohenhadria@ircam.fr, geoffroy.peeters@ircam.fr 

### **ABSTRACT** 

The goal of this paper is twofold. First, we introduce DALI, a large and rich multimodal dataset containing 5358 audio tracks with their time-aligned vocal melody notes and lyrics at four levels of granularity. 

The second goal is to explain our methodology where dataset creation and learning models interact using a teacher-student machine learning paradigm that benefits each other. We start with a set of manual annotations of draft time-aligned lyrics and notes made by non-expert users of Karaoke games. This set comes without audio. Therefore, we need to find the corresponding audio and adapt the annotations to it. To that end, we retrieve audio candidates from the Web. Each candidate is then turned into a singing-voice probability over time using a teacher, a deep convolutional neural network singing-voice detection system (SVD), trained on cleaned data. Comparing the time-aligned lyrics and the singing-voice probability, we detect matches and update the time-alignment lyrics accordingly. From this, we obtain new audio sets. They are then used to train new SVD students used to perform again the above comparison. The process could be repeated iteratively. We show that this allows to progressively improve the performances of our SVD and get better audiomatching and alignment. 

### **1. INTRODUCTION** 

Singing voice is one of the most important elements in popular music. It combines its two main dimensions: melody and lyrics. Together, they tell stories and convey emotions improving our listening experience. Singing voice is usually the central element around which songs are composed. It adds a linguistic dimension that complements the abstraction of the musical instruments. The relationship between lyrics and music is both _global_ (lyrics topics are usually highly related to music genre) and _local_ (it con- 

> © Gabriel Meseguer-Brocal, Alice Cohen-Hadria, Geoffroy Peeters. Licensed under a Creative Commons Attribution 4.0 International License (CC BY 4.0). **Attribution:** Gabriel Meseguer-Brocal, Alice Cohen-Hadria, Geoffroy Peeters. “DALI: a large Dataset of synchronized Audio, LyrIcs and notes, automatically created using teacherstudent machine learning paradigm”, 19th International Society for Music Information Retrieval Conference, Paris, France, 2018. 

nects specific musical parts with a concrete lexical meaning, and also defines the structure of a song). 

Despite its importance, singing voice has not received much attention from the MIR community. It has only been introduced a few years ago as a standalone topic [12, 17]. One of the most important factors that prevents its development is the absence of large and good quality reference datasets. This problem also exists in other MIR fields, nevertheless several solutions have been proposed [3, 9]. Currently, researchers working in singing voice use small designed dataset following different methodology [10]. Large datasets as the one used in [13] are private and not accessible to the community. 

The goal of this paper is to propose such a dataset and to describe the methodology followed to construct it. 

### **1.1 Proposal** 

We present the **DALI** dataset: a large **D** ataset of synchronised **A** udio, **L** yr **I** cs and notes that aims to stand as a reference for the singing voice community. It contains 5358 songs (real music) each with – its audio in full-duration, – its time-aligned lyrics and – its time-aligned notes (of the vocal melody). Lyrics are described according to four levels of granularity: notes (and textual information underlying a given note), words, lines and paragraphs. For each song, we also provide additional multimodal information such as genre, language, musician, album covers or links to video clips. The rest of this paper focuses on our methodology for creating DALI. In Figure 1, we illustrate the input and output of our dataset creation system. See Section 4 for more details about the dataset itself. 

The DALI dataset has been created automatically. Our approach consists in a constant interaction between dataset creation and learning models where they benefit from each other. We developed a system that acquires lyrics and notes aligned in time and finds the corresponding audio tracks. The time-aligned lyrics and notes come from Karaoke resources (see Section 3.1 for more deatils). Here, nonexpert users manually describe the lyrics of a song as a sequence of annotations: time aligned notes with their associated textual information. While this information is powerful it has two major problems: **1)** there is no information about the exact audio used for the annotation process (only the song title and artist name which may lead to many different audio versions), **2)** even if the right audio is found, 



**Figure 1** : [Left part] The inputs of our dataset creation system are karaoke-user annotations presented as a triple of _{_ time (start + duration), musical-notes, text _}_ . [Right part] Our dataset creation system automatically finds the corresponding full-audio track and aligned the vocal melody and the lyrics to it. In this example, we illustrate the alignment for a small excerpts. We only represent two levels of lyrics granularity: notes and lines. 

annotations may need to be adjusted to fit the audio perfectly. In Section 3.2, we define how we retrieve from the Web the possible audio candidates for each song. In Section 3.3, we describe how we select the right audio among all the possible candidates and how we automatically adapt the annotated time-alignment lyrics to this audio. In order to do this, we propose a distance that measures the correspondence between an audio track and a sequence of manual annotations. This distance is also used to perform the necessary adaptations on the annotations to be perfectly aligned with the audio. Our distance requires the audio to be described as a singing voice probability sequence. This is computed using a singing voice detection (SVD) system based on deep convolutional neural network (ConvNet). The performance of our system highly depends on the precision of the SVD. Our first version is trained on few but accurately-labeled ground truths. While this system is sufficient to select the right audio it is not to get the best alignment. To improve the SVD, in Section 3.4 we propose to use a teacher-student paradigm. Thanks to the first SVD system (the teacher) we selected a first set of audio tracks and their corresponding annotations. Using them, we train new SVD systems (the students). We show in Section 3.4.1 that new SVD systems (the students) are better than the initial one (the teacher). With this new version, we increase the quality and size of the DALI dataset. Finally, we discuss our research in Section 5. 

### **2. RELATED WORKS** 

We review previous works related to our work: singing voice detection methods and the teacher-student paradigm. 

**Singing Voice detection.** Most approaches share a common architecture. Short-time observations are used to train a classifier that discriminates observations (per frame) in vocal or non-vocal classes. The final stream of predictions is then post-processed to reduce artifacts. 

Early works explore classification techniques such as Support Vector Machines (SVMs) [16,20], Gaussian mixture model (GMM) [11] or multi-layer perceptron (MLP) [4]. Other approaches also tried to use specific vocal traits such as vibrato and tremolo [21] or to adapt speech recognition systems for the particularities of singing voice [5]. 

Over the past few years, most works focus on the use of deep learning techniques. For example, [23, 24] propose the use of ConvNet combined with data augmentation techniques (to increase the size of the training set) or trained on weakly labeled data (the data are only labeled at the file level, not at the segment level). [13] also proposes the use of CNN but with a Constant-Q input and a training on a very large private datasets mined from Spotify resources. Some researchers suggest the use of Recurrent Neural Networks (RNN) [15] or Long Short-Term Memory (LSTM) [14]. One advantage of these models is that they directly model the decisions sequence over time and no post-processing is needed. Other singing voice detection systems are developed to be used as a pre-processingstep: for lyrics transcription [17] or for source separation [25] trained then to obtain ideal binary masks. 

**Teacher-student paradigm.** Teacher-student learning paradigm [2,28] has appeared as a solution to overcome the problem of insufficient labeled training data in MIR. Since manual labeling is a time-consuming tasks, the teacherstudent paradigm explores the use of unlabeled data for supervised problems. The two main agents of this paradigm are: the teacher and the student. The _teacher_ is trained with labels of well known ground truths datasets (often manually annotated). It is then used to automatically label unlabeled data on a (usually) larger dataset. These new labels (the one given by the teacher) are the ones used for training the _student(s)_ . Student(s) indirectly acquire(s) the desired knowledge by mimicking the “teacher behaviour”. This model has achived great results for tasks in speech recognition [27] and multilingual models [8]. It has also been proved that student(s) can achieve superior performances than the teacher [8,28]. 

### **3. SINGING VOICE DATASET: CREATION** 

### **3.1 Karaoke resources** 

Outside the MIR community there are rich sources of information that can be explored. One of these sources is Karaoke video games that fit exactly our requirements. In these games, users have to sing along with the music to win points according to their singing accuracy. To measure their accuracy, the user melody is compared with a 

**Table 1** : Terms overview: definition of each term used in this paper. 

|Term|Definition|
|---|---|
|Annotation<br>A file with annotations<br>Offset<br>~~t~~imeas_O_<br>Frame rateas_F r_<br>Annotation voice sequenceas_avs_(_t_) _∈{_0_,_1_}_<br>Predictionsas ˆ_p_(_t_) _∈_[0_,_1]<br>Labels<br>Teacher<br>Student|basic alignment unit as a triple of time (start + duration wrt_Fr_), musical-notes (with 0 = C3) and text.<br>group of annotations that define the alignment of a particular song.<br>it indicates the start of the annotations, its modifications moves all bock to the right or left.<br>it controls the annotation grid size stretching or compressing its basic unit.<br>singing voice (SV) sequence extracted from karaoke-users annotations.<br>SV probability sequence provided by our singing voice detection.<br>labels sequence of well known ground truths datasets checked by the MIR community.<br>first SV detection (SVD) system trained onLabels.<br>new SVD system trained on the_avs_(_t_)for the subset of track for which_NCC_(ˆ_o,_ <sup>ˆ</sup><br>_fr_)_≥Tcorr_.|



reference timing note (that has fine time and frequency). Hence, large datasets of time-aligned note and lyrics exist. 

Such datasets can be found as open-source. Nowadays, there are several active and big karaoke open-source communities. In those, non-expert users exchange text files containing lyrics and melody annotations. However there is no further professional revision. Each file contains all the necessary information to describe a song: 

- the sequence of triplets _{_ time, musical-notes, text _}_ , 

- the offset ~~t~~ ime (start of the sequence) and frame rate (annotation time-grid), 

- the song ~~t~~ itle and the artist ~~n~~ ame. 

We refer to Table 1 for the definition of all the terms we use. These annotations can be transformed to get the time and note frequencies as seen Figure 1. 

We were able to retrieve 13339 karaoke annotation files. Although this information is outstanding for our community, it presents several problems that have to be solved: 

- **Global.** When performing the annotation, users can choose the _audio file_ they want. The problem is that only the song ~~t~~ itle and artist ~~n~~ ame are provided. This combination might refer to different audio versions (studio, radio edit, live, remix, etc.). Consequently, we do not know which audio version has been used. Annotations made for a version do not work for another. Besides, even if the correct audio is known, annotations may not perfectly fit it. As a result annotations must be adapted. This is done by modifying the provided offset ~~t~~ ime and frame rate. These issues are not problematic for karaoke-users but critical To the automatic creation of a large dataset for MIR research. 

- **Local.** It refers to errors due to fact the that users are nonprofessionals. It covers local alignment problems of particular lyric blocks, text misspellings or note mistakes. 

In this paper we only focus on global problems leaving the local ones for future works. 

**WASABI** is a semantic database of song knowledge gathering metadata collected from various music databases on the Web [18]. In order to benefit from the richness of this database, we first linked each annotation file to Wasabi. To that end, we connected a specific song title and artist ~~n~~ ame with all possible corresponding audio versions (studio, radio, edit, live, remix, etc.). The 

WASABI also provides lyrics in a text only annotations (grouped by lines and paragraphs). Using the two lyrics representations (note-based annotations and text only annotations), we created four levels of granularity: notes, words, lines and paragraphs. Finally, WASABI also provides extra multimodal information such as cover images, links to video clips, metadata, biography, expert notes, etc. 

### **3.2 Retrieving audio candidates** 

Our input is an annotation file connected to the WASABI database. This database provides us with the different existing versions (studio, radio, edit, live, remix, etc.) for a song ~~t~~ itle and artist ~~n~~ ame combination. Knowing the possible versions, we then automatically query YouTube<sup>1</sup> to get a set of audio candidates. We now need to select among the set of audio candidates the one corresponding to the annotation file. 

### **3.3 Selecting the right audio from the candidate and adapting annotation to it** 

Each audio candidate is compared to the reference annotation file. We do this by measuring a distance between both and keeping the one with the largest value. 

Audio and annotations live in two different representation spaces that cannot be directly compared. In order to find a proper distance, we need to transform them to a common representation space. Two directions were studied: 

- **Annotations as audio.** We have explored lyrics synchronization techniques [10] but their complexity and phonetic model limitations prevent us to use them. As annotations can be transformed into musical notes, score alignment approaches [7,26] seem a natural choice. However, due to missing information in the corresponding score (we only have the score of the vocal melody) these systems failed. We then tried to reduce the audio to the vocal melody (using Melodia [22]) and then align it to the vocal melody score but this also failed. Consequently, we did not persist in this direction. 

- **Audio as annotations.** The idea we develop in the remainder is the following. We convert the audio track to a singing-voice probability _p_ ˆ( _t_ ) over time _t_ . This sequence has value _p_ ˆ( _t_ ) _→_ 1 when voice is present at time _t_ and _p_ ˆ( _t_ ) _→_ 0 otherwise. This probability is computed from the audio signal using a **Singing Voice Detection** (SVD) 

1 We use https://github.com/rg3/youtube-dl 



**Figure 2** : Architecture of our Singing Voice Detection system using a ConvNet. 

system described below. We name this function **predictions** . Similarly, the sequence of annotated triplets _{_ time, musical-notes, text _}_ can be mapped to the same space: _avs_ ( _t_ ) = 1 when a vocal note exists at _t_ and _avs_ ( _t_ ) = 0 otherwise. We name this function **annotation voice sequence** . 

**Singing Voice Detection system.** Our system is based on the deep Convolutionnal Neural Network proposed by [24]. The audio signal is first converted to a sequence of patches of 80 Log-Mel bands over 115 time frames. Figure 2 shows the architecture of the network. The output of the system represents the singing voice probability for the center time-frame of the patch. The network is trained on binary target using cross-entropy loss-function, ADAMAX optimizer, mini-batch of 128, and 10 epochs. 

**Cross-correlation.** To compare audio and annotation, we simply compare the functions _p_ ˆ( _t_ ) and _avs_ ( _t_ ). As explained before, the annotation files also come with a proposed offset ~~t~~ ime and frame rate. We denote them by _O_ and _Fr_ in the following. The alignment between _p_ ˆ( _t_ ) and _avs_ ( _t_ ) depends on the correctness of _O_ and _Fr_ values. We will search around _O_ and _Fr_ to find the best possible alignment. We denote by _o_ the correction to be applied to _O_ and by _fr_ the best _Fr_ . Our goals are to: 

1. find the value of _o_ and _fr_ that provides the best alignment between _p_ ˆ( _t_ ) and _avs_ ( _t_ ), 

2. based on this best alignment, deciding if _p_ ˆ( _t_ ) and _avs_ ( _t_ ) actually match each other and establishing if the match is good enough to be kept. 

Since we are interested in a global matching between _p_ ˆ( _t_ ) _∈_ [0 _,_ 1] and _avs_ ( _t_ ) _∈{_ 0 _,_ 1 _}_ we use the normalized cross-correlation (NCC) as distance<sup>2</sup> : 



The NCC provides us directly with the best _o_ ˆ value. This value directly provides the necessary correction to be applied to _O_ to best align both sequences. 

To find the best value of _fr_ we compress or stretch annotation by changing the grid size. This warp is constant and respect the annotation structure. We denote it as _avsfr_ ( _t_ ). The optimal _fr_ value is computed using a brute 

> 2 Matches between _p_ ˆ( _t_ ) and _avs_ ( _t_ ) can also be found using Dynamic Time Warping (DTW). However, we found its application not successfull for our purpose. Indeed, DTW computes local warps that does not respect the global structure of the user annotations. In addition, its score is not normalized preventing its use for matches selection. 

force approach, testing the values of _fr_ around the original _Fr_ in an interval controlled by _α_ (we use _α_ = _Fr ∗_ 0 _._ 05): 



Our final score is given by _NCC_ (ˆ _o, fr_<sup>ˆ</sup> ). 

The audio is considered as good match the annotation if _NCC_ (ˆ _o, fr_<sup>ˆ</sup> ) _≥ Tcorr_ . The value of _Tcorr_ has been found empirically to be _Tcorr_ = 0 _._ 8. For a specific annotation, if several audio candidate tracks have a value _NCC ≥ Tcorr_ , we only keep the one with the largest value. _Tcorr_ = 0 _._ 8 is quite restrictive but even if we may loose good pairs we ensure that those we keep are well aligned. When an audio match is found, the annotations are adapted to it using _fr_<sup>ˆ</sup> and ˆ _o_ . 

**Necessity to improve the Singing Voice Detection system.** The score _NCC_ proposed above strongly depends on the quality of _p_ ˆ( _t_ ) (the prediction provided by the **Singing Voice Detection (SVD)** system). Small differences in predictions lead to similar _NCC_ (ˆ _o, fr_<sup>ˆ</sup> ) values but very different alignments. While the predictions of the baseline SVD system are good enough to select the correct audio candidates (although there are still quite a few false negatives), it is not good enough to correctly estimate _fr_ ˆ and _o_ ˆ. As improving the SVD system the number of false negatives will be reduced and we will also find better alignments. We hence need to improve our SVD system. 

The idea we propose below is to re-train the SVD system using the set of candidates audio that match the annotations. This is a much larger training set (around 2000) than the one used to train the baseline system (around 100). We do this using a teacher-student paradigm. 

### **3.4 Teacher-Student** 

Our goal is to improve our Singing Voice Detection (SVD) system. If it becomes better, it will find better matches and align more precisely audio and annotations. Consequently, we will obtain a better DALI dataset. This larger dataset can then be used to train a new SVD system which again, can be used to find more and better matches improving and increasing the DALI dataset. This can be repeated iteratively. After our first iteration and using our best SVD system, we reach 5358 songs in the DALI dataset. 

We formulate this procedure as a Teacher-Student paradigm. The processing steps of the whole Singing Voice Dataset creation is summarized in Figure 3. 

- **Upper left box.** We start from Karaoke resources that provide our set of annotation files. Each annotation file defines a sequence of triplets _{_ time, note, next _}_ that we con- 



**Figure 3** : Singing Voice Dataset creation using a teacher-student paradigm. 

vert to an annotation voice sequence _avs_ ( _t_ ). For each annotation file, we retrieve a set of audio candidates. 

- **Upper right box.** We independently trained a first version of the SVD system (based on ConvNet) using the training set of a ground truth labeled dataset as provided by the Jamendo [20] or MedleyDB [6] datasets. We call this first version the **teacher** . 

- **Upper middle part.** This teacher is then applied on each audio candidate to predict _p_ ˆ( _t_ ). 

- **Lower left box.** We measure the distance between _avs_ ( _t_ ) and _p_ ˆ( _t_ ) using our cross-correlation method. It allows us to find the best audio candidate for an annotation file and the best alignment parameters _fr,_<sup>ˆ</sup> ˆ _o_ . 

- **Lower middle box.** We select the audio annotation pairs for which _NCC_ (ˆ _o, fr_<sup>ˆ</sup> ) _≥ Tcorr_ = 0 _._ 8. The set of selected audio tracks forms a new training set. 

- **Lower right box.** This new set is then used to train a new SVD systems based on the same CNN architecture. This new version is called the **student** . To this end, we need to define the target _p_ to be minimized in the loss _L_ ( _p,_ ˆ _p_ ). 

There are three choices: 

- a) we use as target _p_ the predicted value _p_ ˆ given right by the **teacher** (usual teacher-student paradigm). 

- b) we use as target _p_ the value _avs_ corresponding to the annotations after aligning them using _fr_<sup>ˆ</sup> and ˆ _o_ . 

- c) a combination of both, keeping only these frames for which _p_ ˆ( _t_ ) = _avs_ ( _t_ ). 

Up to now and since the _avs_ have been found more precise than the _p_ ˆ we only investigated option **b)** . 

We compare in the following part the results obtained using different teachers and students. 

### _3.4.1 Validating the teacher-student pardigm_ 

In this part, we demonstrate that the students trained on the new training-set actually perform better than the teacher trained on the ground-truth label dataset. 

- **Ground-truth datasets:** We use two ground-truth labels datasets: _Jamendo_ [20] and _MedleyDB_ [6]. We created a third dataset by merging _Jamendo_ and _MedleyDB_ named as _J+M_ . Each dataset is split into a train and a test part using an artist filter (the same artist cannot appear in both). 

- **Teachers:** With each ground-truth datasets we trained a teacher using only the training part. Once trained, each teacher is used to select the audio matches as described in Section 3.3. As a result, we produce three new training sets. They contains 2440, 2673 and 1596 items for the teacher _J+M_ , _Jamendo_ and _MedleyDB_ respectively. The intersection of the three sets (not presented here) indicates that 89.8 % of the tracks selected using the _MedleyDB_ teacher are also present within the tracks selected using the _J+M_ teacher or the _Jamendo_ teacher. Also, 91.4 % of the tracks selected using the _Jamendo_ teacher are within the tracks selected using the _J+M_ teacher. It means that the three teachers agree most of the time on selecting the audio candidates. 

- **Students:** We train three students using the audio and the _avs_ value of the new training sets. Even if there is a large audio files overlap within the training sets, their alignment (and therefore the _avs_ value) is different. The reason to this is that each teacher gets a different _p_ ˆ which results in different _fr,_<sup>ˆ</sup> ˆ _o_ values. 

### _3.4.2 Results_ 

We evaluate the performances of the various teachers and students SVD systems using the test parts of _Jamendo_ (J ~~t~~ est) and _MedleyDB_ (M ~~t~~ est). We measure the quality of each SVD system using the frame accuracy i.e. average value over all the tracks of the test set. 

Results are indicated in Table 2. In this table, e.g. “Student (Teacher ~~J t~~ rain) (2673)” refers to the student trained 

on the 2673 audio candidates and the _avs_ values computed with the Teacher trained on _Jamendo_ train set. 

**Table 2** : Performances of the teachers and students using the various datasets. Number of tracks in brackets. 

|SVD system<br>Test<br>~~s~~et|J<br>~~t~~est (16)|M<br>~~t~~est (36)|
|---|---|---|
|Teacher<br>~~J~~<br>~~t~~rain (61)<br>Student(Teacher<br>~~J~~<br>~~t~~rain) (2673)|87%<br>82%|82%<br>82%|
|Teacher<br>~~M~~<br>~~t~~rain (98)|76%|85%|
|Student(Teacher<br>~~M~~<br>~~t~~rain) (1596)|80%|84%|
|Teacher<br>~~J~~+M<br>~~t~~rain (159)|82%|82%|
|Student(teacher<br>~~J~~+M<br>~~t~~rain) (2440)|86%|87%|



- **Performance of the teachers.** We first test the teachers. _Teacher J_ _~~t~~ rain_ obtains the best results on J ~~t~~ est (87%). _Teacher M_ _~~t~~ rain_ obtains the best results on M ~~t~~ est (85%). In both cases, since training and testing are performed on two parts of the same dataset, they share similar audio characteristics. These results are artificially high. To best demonstrate the generalization of the trained SVD systems, we need to test them in a cross-dataset scenario, namely train and test in different datasets. 

Indeed, in this scenario the results are quite different. Applying _Teacher_ _~~J t~~ rain_ on M ~~t~~ est the results decreases down to 82% (a 5% drop). Similarly when applying _Teacher_ _~~M t~~ rain_ on J test the results decreases down to 76% (a 9% drop). Consequently, we can say that the teachers do not generalize very well. 

Lastly, the _Teacher_ _~~J~~ +M_ _~~t~~ rain_ trained on J+M ~~t~~ rain actually performs worse on both J ~~t~~ est (82%) and M ~~t~~ est (82%) than their non-joined teacher (87% and 85%). These results are surprising and remain unexplained. 

**Performance of the students.** We now test the students. It is important to note that students are always evaluated in a cross-dataset scenario since the DALI dataset (on which they have been trained) does not contain any track from _Jamendo_ or _MedleyDB_ . Hence, there is no possible overfitting for those. Our hypothesis is that students achieve better the results than the teachers because they have seen more data. Especially, we assume that their generalization to unseen data will be better. 

This is true for the performances obtained with the student based on _Teacher M_ _~~t~~ rain_ . When applied to J ~~t~~ est, it reaches 80% which is higher than the performances of the _Teacher M_ _~~t~~ rain_ directly (76%). 

This is also true for the performances computed with the student based on _Teacher_ _~~J~~ +M_ _~~t~~ rain_ . When applied either to J ~~t~~ est or M ~~t~~ est, it reaches 86.5% (86% on _Jamendo_ and 86% on _MedleyDB_ ) which is above the _Teacher J+M_ _~~t~~ rain_ (82%). Also, 86.5% is similar or above the results obtained with _Teacher_ _~~J t~~ rain_ on J ~~t~~ est (87%) and _Teacher_ _~~M t~~ rain_ on M ~~t~~ est (85%). This is a very interesting result that demonstrates the generalization of the student system whichever data-set it is applied to. The **student** based on **_Teacher_** **_~~J~~ +M_** **_~~t~~ rain_** is the one used for defining the final 5358 songs of the DALI dataset. 

However, the performances obtained with the student 

based on _Teacher_ _~~J t~~ rain_ applied to M ~~t~~ est (82%) do not improve over the direct use of the _Teacher_ _~~J t~~ rain_ (82%). 

- **On alignment.** Not explained in this paper is the fact that the _fr_<sup>ˆ</sup> and ˆ _o_ values computed with the students are much better (almost perfect) than the ones obtained with the teacher. However, we cannot measure it precisely since DALI dataset does not have ground-truth label annotations to that end. Indeed, the goal of this paper is exactly to obtain such annotations automatically. 

### **4. SINGING VOICE DATASET: ACCESS** 

The DALI dataset can be downloaded at https://github. com/gabolsgabs/DALI. There, we provide the detailed desciption of the dataset as well as all the necessary information for using it. DALI is presented under the recommendation made by [19] for the description of MIR corpora. The current version of DALI is 1.0. Future updates will be detailed in the website. 

### **5. CONCLUSION AND FUTURE WORKS** 

In this paper we introduced DALI, a large and rich multimodal dataset containing 5358 audio tracks with their time-aligned vocal melody notes and lyrics at four levels of granularity. 

We explained our methodology where dataset creation and learning models interact using a teacher-student paradigm benefiting one-another. From manual karaoke user annotations of time-aligned lyrics and notes, we found a set of matching audio candidates from the Web. To select and align the best candidate, we compare the annotated vocal sequence (corresponding to the lyrics) to the singing voice probability (obtained with a ConvNet). To improve the latter (and therefore obtain a better selection and alignment) we applied a teacher-student paradigm. 

Through an experiment, we proved that the students outperform the teachers notably in a cross-dataset scenario, when train-set and test-set are from different datasets. 

It is important to note that the results of the students are higher than the teacher ones, even if they have been training on imperfect data. In our case, we showed that, in the context of deep learning, it is better to have imperfect but large dataset rather than small and perfect ones. However, other works went in the opposite direction [1]. 

**Future work.** We have only performed the teacherstudent iteration once. In next works will use the results of the first student generations to train a second student generations. This will define a new DALI dataset. We plan to quantitative measure the quality of ˆ _o, fr_<sup>ˆ</sup> and to continue exploring the alignments between note annotations and the audio. Currently, we trained our student using as target _p_ = _avs_ , which do not transfer directly the knowledge of the teacher. We will explore other possibilities of knowledge transfer using other targets (points a) and c) in Section 3.4) as well as the local problems describe at Section 3.1. 

**Acknowledgement.** This research has received funding from the French National Research Agency under the contract ANR-16-CE23-0017-01 (WASABI project). 

### **6. REFERENCES** 

- [1] Xavier Amatriain. ”in machine learning, is more data always better than better algorithms?”. https:// bit.ly/2seQzj9. 

- [2] A. Ashok, N. Rhinehart, F. Beainy, and K. M. Kitani. N2N learning: Network to network compression via policy gradient reinforcement learning. _CoRR_ , 2017. 

- [3] K. Benzi, M. Defferrard, P. Vandergheynst, and X. Bresson. FMA: A dataset for music analysis. _CoRR_ , abs/1612.01840, 2016. 

- [4] A. Berenzweig, D. P. W. Ellis, and S. Lawrence. Using voice segments to improve artist classification of music. In _AES 22_ , 2002. 

- [5] A. L. Berenzweig and D. P. W. Ellis. Locating singing voice segments within music signals. In _WASPAA_ , pages 119–122, 2001. 

- [6] R. Bittner, J. Salamon, M. Tierney, M. Mauch, C. Cannam, and J. Bello. Medleydb: A multitrack dataset for annotation-intensive mir research. In _ISMIR_ , 2014. 

- [7] A. Cont, D. Schwarz, N. Schnell, and C. Raphael. Evaluation of Real-Time Audio-to-Score Alignment. In _ISMIR_ , Vienna, Austria, 2007. 

- [8] J. Cui, B. Kingsbury, B. Ramabhadran, G. Saon, T. Sercu, K. Audhkhasi, A. Sethy, M. NussbaumThom, and A. Rosenberg. Knowledge distillation across ensembles of multilingual models for lowresource languages. In _ICASSP_ , 2017. 

- [9] E. Fonseca, J. Pons, X. Favory, F. Font, D. Bogdanov, A. Ferraro, S. Oramas, A. Porter, and X. Serra. Freesound datasets: A platform for the creation of open audio datasets. In _ISMIR_ , Suzhou, China, 2017. 

- [10] H. Fujihara and M. Goto. Lyrics-to-Audio Alignment and its Application. In _Multimodal Music Processing_ , volume 3 of _Dagstuhl Follow-Ups_ , pages 23–36. Dagstuhl, Germany, 2012. 

- [11] H. Fujihara, M. Goto, J. Ogata, and H. G. Okuno. Lyricsynchronizer: Automatic synchronization system between musical audio signals and lyrics. 5(6):1252– 1261, 2011. 

- [12] M. Goto. Singing information processing. In _ICSP_ , pages 2431–2438, 2014. 

- [13] E. J. Humphrey, N. Montecchio, R. Bittner, A. Jansson, and T. Jehan. Mining labeled data from web-scale collections for vocal activity detection in music. In _ISMIR_ , 2017. 

- [14] S. Leglaive, R. Hennequin, and R. Badeau. Singing voice detection with deep recurrent neural networks. In IEEE, editor, _ICASSP_ , pages 121–125, Brisbane, Australia, 2015. 

- [15] B. Lehner, G. Widmer, and S. Bock. A low-latency, real-time-capable singing voice detection method with lstm recurrent neural networks. In _2015 23rd European Signal Processing Conference (EUSIPCO)_ , 2015. 

- [16] M. Mauch, H. Fujihara, K. Yoshii, and M. Goto. Timbre and melody features for the recognition of vocal activity and instrumental solos in polyphonic music. In _ISMIR 2011_ , pages 233–238, 2011. 

- [17] A. Mesaros. Singing voice identification and lyrics transcription for music information retrieval invited paper. In _7th Conference on Speech Technology and Human - Computer Dialogue (SpeD)_ , pages 1–10, 2013. 

- [18] G. Meseguer-Brocal, G. Peeters, G. Pellerin, M. Buffa, E. Cabrio, C. Faron Zucker, A. Giboin, I. Mirbel, R. Hennequin, M. Moussallam, F. Piccoli, and T. Fillon. WASABI: a Two Million Song Database Project with Audio and Cultural Metadata plus WebAudio enhanced Client Applications. In _Web Audio Conf._ , London, U.K., 2017. Queen Mary University of London. 

- [19] G. Peeters and K. Fort. Towards a (better) Definition of Annotated MIR Corpora. In _ISMIR_ , Porto, Portugal, 2012. 

- [20] M. Ramona, G. Richard, and B. David. Vocal detection in music with support vector machines. In _Proc. ICASSP ’08_ , 2008. 

- [21] L. Regnier and G. Peeters. Singing Voice Detection in Music Tracks using Direct Voice Vibrato Detection. In _ICASSP_ , page 1, taipei, Taiwan, 2009. 

- [22] J. Salamon and E. G´omez. Melody extraction from polyphonic music signals using pitch contour characteristics. _IEEE Transactions on Audio, Speech and Language Processing_ , 20:1759–1770, 2012. 

- [23] J. Schl¨uter. Learning to pinpoint singing voice from weakly labeled examples. In _ISMIR_ , New York City, USA, 2016. ISMIR. 

- [24] J. Schl¨uter and T. Grill. Exploring Data Augmentation for Improved Singing Voice Detection with Neural Networks. In _ISMIR 2015_ , Malaga, Spain, 2015. 

- [25] A. J. R. Simpson, G. Roma, and M. D. Plumbley. Deep karaoke: Extracting vocals from musical mixtures using a convolutional deep neural network. abs/1504.04658, 2015. 

- [26] F. Soulez, X. Rodet, and D. Schwarz. Improving polyphonic and poly-instrumental music to score alignment. In _ISMIR_ , page 6, Baltimore, United States, 2003. 

- [27] S. Watanabe, T. Hori, J. Le Roux, and J. Hershey. Student-teacher network learning with enhanced features. In _ICASSP_ , pages 5275–5279, 2017. 

- [28] C. Wu and A. Lerch. Automatic drum transcription using the student-teacher learning paradigm with unlabeled music data. In _ISMIR_ , 2017.
