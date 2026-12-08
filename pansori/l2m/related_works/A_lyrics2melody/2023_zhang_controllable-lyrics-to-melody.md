---
title: "Controllable lyrics-to-melody generation"
authors: "Zhe Zhang, Yi Yu, Atsuhiro Takasu"
year: 2023
venue: "Neural Computing and Applications 35"
source_url: "https://arxiv.org/abs/2306.02613"
pdf_url: "https://arxiv.org/pdf/2306.02613.pdf"
code_url: null
relevance_note: >
  ConL2M adds reference-style embeddings, inter-branch memory fusion, and sequence-level statistical control. Its controllability mechanisms can be repurposed for Pansori mode, batang, singer, or ornament-style attributes. The paper demonstrates why global controls should be combined with local syllable alignment rather than relying on text alone.
---

C ONTROLLABLE LYRICS - TO -M ELODY G ENERATION


                                                                                       Zhe Zhang, Yi Yu∗, Atsuhiro Takasu
                                                                              Digital Content and Media Sciences Research Division
                                                                                         National Institute of Informatics
                                                                                                   SOKENDAI
                                                                                                  Tokyo, Japan
arXiv:2306.02613v1 [cs.SD] 5 Jun 2023


                                                                                       {zhe, yiyu, takasu}@nii.ac.jp


                                                                                                  A BSTRACT
                                                     Lyrics-to-melody generation is an interesting and challenging topic in AI music research field. Due
                                                     to the difficulty of learning the correlations between lyrics and melody, previous methods suffer
                                                     from low generation quality and lack of controllability. Controllability of generative models enables
                                                     human interaction with models to generate desired contents, which is especially important in music
                                                     generation tasks towards human-centered AI that can facilitate musicians in creative activities. To
                                                     address these issues, we propose a controllable lyrics-to-melody generation network, ConL2M, which
                                                     is able to generate realistic melodies from lyrics in user-desired musical style. Our work contains
                                                     three main novelties: 1) To model the dependencies of music attributes cross multiple sequences,
                                                     inter-branch memory fusion (Memofu) is proposed to enable information flow between multi-branch
                                                     stacked LSTM architecture; 2) Reference style embedding (RSE) is proposed to improve the quality
                                                     of generation as well as control the musical style of generated melodies; 3) Sequence-level statistical
                                                     loss (SeqLoss) is proposed to help the model learn sequence-level features of melodies given lyrics.
                                                     Verified by evaluation metrics for music quality and controllability, initial study of controllable
                                                     lyrics-to-melody generation shows better generation quality and the feasibility of interacting with
                                                     users to generate the melodies in desired musical styles when given lyrics.

                                        Keywords melody generation from lyrics, controllable music generation, LSTM, GAN

                                        1       Introduction

                                        Lyrics-to-melody generation aims to predict realistic melodies that match the meaning and rhythm of the given lyrics,
                                        similar to a human songwriter composing a song based on lyrics. Songwriting, as one of the creative human endeavors
                                        Wiggins [2006], is a challenging task for AI to mimic.
                                        Researchers have proposed various methods for lyrics-to-melody generation. A large paired lyrics and melody dataset
                                        was built in Yu et al. [2021]. A conditional LSTM-GAN architecture and several objective metrics are also proposed
                                        to evaluate the quality of generated melodies. In Srivastava et al. [2022], three-branch conditional LSTM-GAN are
                                        proposed to further improve generation quality. In addition to supervised learning studies, Sheng et al. [2020] performed
                                        masked sequence-to-sequence (MASS) pre-training on unpaired lyrics and melody data. Nevertheless, previous methods
                                        are uncontrollable when predicting melody and do not support user interactions, which restricts the users’ creative
                                        ability and makes it hard to achieve a better melody matching the lyrics.
                                        Controllability is an important issue in lyrics-to-melody generation tasks. Controllability of generative models enables
                                        human control of the generation process. With the steering information from human interactions, controllable models
                                        are able to generate user-desired content. In particular, controllable lyric-to-melody generation aims to generate
                                        melodies that are not only realistic and matched with the given lyrics, but also in the human-desired musical style. In
                                        music generation tasks, it is hard to generate a melody that is satisfied by all users because music generation itself is
                                        a subjective task and different users have different biases on music styles. For example, the song Yesterday by The
                                            ∗
                                                Yi Yu is the corresponding author of this work.
                                      Controllable Lyrics-to-Melody Generation


Beatles has more than 1,600 recorded cover versions, which share the same lyrics but vary a lot in melody contours and
rhythm patterns. Such nature of music makes it necessary for music generation models to be controllable when being
utilized in real scenarios as creative tools of humans. Besides, such correlations between lyrics and melody data also
make it significantly different from other sequence-to-sequence generation tasks like machine translation, in which the
source and target sequence have a stronger correspondence with each other. Therefore, controllable lyric-to-melody
generation is not only a challenging task in machine learning research but also meaningful in real-world applications.
To provide a flexible computer-based environment for facilitating the users to create high-quality and meaningful
music, we propose a controllable lyrics-to-melody generation network in this paper with inter-branch memory fusion
(Memofu) to enable information flow in multiple LSTM branches, reference style embedding (RSE) to control the style
of generated melodies, and sequence-level statistical loss (SeqLoss) to better model the musical features. In the training
stage, the style features are extracted from ground-truth melodies and fed into the model as reference signals along
with input lyrics embedding. In the inference stage, human users can designate music style information to generate
realistic while diverse melodies by modifying the input RSEs. The proposed model has three main contributions: 1)
Our lyrics-to-melody generation model realizes controllability by adding the RSE module. In this way, the style of
generated melodies can be easily controlled by a human user even with little music background; 2) Memofu mechanism
is incorporated with multiple LSTM networks to help the model jointly learn to predict multiple related sequences; 3)
SeqLoss is proposed to optimize our model by learning the sequence-level relationship between lyrics and melody. In
addition, the proposed RSE and SeqLoss play a plug-in role in the architecture, which can be extended to other suitable
tasks and provide controllability to the generation process.


2     Related Work

Music generation is a very popular topic in AI research. Various deep learning techniques and approaches for music
generation are reviewed in Briot et al. [2019], Ji et al. [2020], Carnovalini and Rodà [2020]. In this work, we focus
on tackling the difficulties of learning the correlations between lyrics-melody data pairs and enabling human control
and interaction in the generation process. Thus, here we mainly discuss conditional melody generation tasks and
controllable music generation.

2.1   Lyrics-conditioned melody generation

In recent years, we have witnessed rapid development in lyrics-to-melody generation. In Choi et al. [2016], the authors
demonstrated that text-based LSTM networks can generate chord progressions and drum tracks. Random forests are
utilized in Ackerman and Loker [2016] to model the pitch and rhythm of notes given lyrics. A lyrics-conditioned melody
composition model with attention mechanism was proposed in Bao et al. [2018]. Furthermore, a large paired lyrics
and melody dataset was proposed in Yu et al. [2021]. Conditioned LSTM-GAN network and several objective metrics
for evaluating the quality of generated melodies are also proposed in this work. To further improve generation quality,
a three-branch conditional LSTM-GAN network is used in Srivastava et al. [2022]. Masked sequence-to-sequence
(MASS) pre-training is performed on unpaired lyrics data and melody data in Sheng et al. [2020] to construct a shared
latent place of lyrics and melody. A conditional hybrid GAN model with relational memory core (RMC) technique was
proposed for melody generation from lyrics in Yu et al. [2022].

2.2   Controllable music generation

One challenging task in music generation is to capture and control the musical style and genre of generated content.
Although deep networks act as powerful tools in generation tasks, black-box methods often lack controllability for
generated music. To enable a degree of controllability, intermediate representations of music were manipulated to
generate different content. In Generative Adversarial Networks (GANs) Goodfellow et al. [2014], different instances
can be generated by sampling from a prior distribution [Dong et al., 2017]. By manipulating the embedding of Auto-
Encoders (VAEs) [Kingma and Welling, 2014], the models can be controlled to some extent Roberts et al. [2019], Chen
et al. [2020], Wang et al. [2020]. However, high-level latent representation is hard for explicit and continuous control.
Explicit music structure is introduced Wu et al. [2020], Dai et al. [2021] as hierarchical embedding to model long-term
musical dependency, but such methods often require professional music knowledge of users. The aforementioned
works explore controllability in music generation without lyrics. TeleMelody Ju et al. [2021] leveraged template-based
methods to improve controllability in lyrics-to-melody generation, which constructs lyrics-to-melody generation as a
two-stage task. An interpretable lyrics-to-melody generation system was proposed in Duan et al. [2022], which enables
users to interact with the generation process and recreate music by selecting from recommended music attributes by the
model.


                                                            2
                                      Controllable Lyrics-to-Melody Generation


2.3   Novelty of this work

Lyrics-to-melody generation is a discrete-valued multi-attribute sequence-to-sequence task in nature. Besides, human
recognition of music is very subjective. Instead of pursuing the “correct answer” for generated results, we argue that the
key point in lyrics-to-melody generation is to generate desired musical style fitting the input lyrics. Thus, we propose
our ConL2M model to learn the correlations in the lyrics-melody data, improve generation quality, and enable human
control of the generated melodies:

      1. Generating melodies from lyrics is a process to predict multiple sequences of music attributes from the same
         source input. Inspired by the coupled-layer architecture for LSTM proposed in Liu et al. [2016] for multi-task
         learning (MTL), we proposed an inter-branch memory fusion (Memofu) technique to help multiple stacked
         LSTM Graves et al. [2013] networks to learn the dependencies across the sequences. The proposed Memofu
         architecture not only realizes memory fusion between LSTMs like previous work but also keeps independent
         output layers to better predict different music attributes.

      2. Inspired by global style token (GST) [Wang et al., 2018] in text-to-speech (TTS) task, we propose Reference
         Style Embedding (RSE) technique as an effective technique to generate realistic melodies from lyrics while
         allowing control on the style of generated melodies. Different from the aforementioned methods, we use
         explicit statistical features of melodies as RSE features to realize controllability, which requires no music
         background knowledge, yet is intuitively consistent with human perception of music.

      3. To help the model learn meaningful style features of music sequences, a sequence-level statistical loss (SeqLoss)
         is proposed in this work to optimize the generative model. Different from the widely-used cross-entropy (CE)
         loss, which forces the model to learn a token-to-token correspondence, our proposed SeqLoss relaxes the
         token-level constraints and optimizes the model by sequence-level features instead, which improves the quality
         of generated music while preserving generation diversity. Prior knowledge from the dataset is also introduced
         to the model by SeqLoss to better update the parameters, taking the advantage of the Gumbel-softmax Jang
         et al. [2017] technique.


3     Approach

In sequence-to-sequence generation tasks, deep learning models are trained to predict the alignment and correlation
between source and target. However, in lyrics-to-melody generation task, the same lyrics sequence can match various
melody sequences in different styles and genres. To overcome the difficulties of training a lyrics-to-melody generation
model and enable control of the generated musical style, we propose a controllable lyrics-to-melody generation model
called ConL2M, which is introduced in this section.


3.1   Overview of ConL2M

The ConL2M architecture is shown in Fig. 1, which is based on integrating Generative Adversarial Networks (GANs)
[Goodfellow et al., 2014] with LSTM [Hochreiter and Schmidhuber, 1997], similar to our previous work [Srivastava
et al., 2022] but with significant differences: i) In the generator’s LSTM networks, inter-branch information fusion
between different sub-networks is enabled by the proposed Memofu mechanism; ii) The proposed RSE layer adds
controllability and improves the generation quality of the model; iii) The proposed SeqLoss is exploited to jointly
optimize the generator with Relativistic Standard GAN (RSGAN) loss [Jolicoeur-Martineau, 2018].
An example of paired melody and lyrics sequence in our dataset is shown in Fig. 2. Tokens of lyrics are embedded by
pre-trained Skip-gram [Mikolov et al., 2013] model in both word-level and syllable-level. The embedding vectors are
then concatenated together to form the representation of lyrics token xt . A note in melody is represented as a triplet of
music attributes [ytpitch , ytduration , ytrest ], including the note pitch in form of the corresponding MIDI number, note
duration, and rest duration after the current note. The unit of note duration and rest duration is a quarter note.
                                                          attr
In one training time step, the generated music attribute yt−1  is concatenated with the RSE vector, which is discussed
in Sec. 3.3, and then fed into the corresponding LSTM branch together with the current lyrics embedding xt as the
condition. By exploiting the Gumbel-softmax technique, discrete-valued sequences of music attributes are predicted by
the generator. Then, model parameters are updated by optimizing both SeqLoss (discussed in Sec. 3.4) and RSGAN
loss through the discriminator.


                                                            3
    Controllable Lyrics-to-Melody Generation


    Figure 1: Overall architecture of ConL2M.


Figure 2: An example of paired lyrics-melody data.


                        4
                                             Controllable Lyrics-to-Melody Generation


3.2   Inter-branch memory fusion (Memofu)

LSTM [Hochreiter and Schmidhuber, 1997] is a kind of recurrent neural network (RNN) with the ability to model
long dependencies in the sequences, which has been widely exploited in sequence generation tasks. At time step t, the
transition equations for a single-layer LSTM network can be defined as follows:

                                               it = σ (Wi [ht−1 , xt ] + bi ) ,                                        (1)
                                              ft = σ (Wf [ht−1 , xt ] + bf ) ,                                         (2)
                                              ot = σ (Wo [ht−1 , xt ] + bo ) ,                                         (3)
                                               c̃t = tanh (Wc [ht−1 , xt ] + bc ) ,                                    (4)
                                               ct = ft ◦ ct−1 + it ◦ c̃t ,                                             (5)
                                              ht = ot ◦ tanh (ct ) ,                                                   (6)
where it , ft , and ot denote the input gate, the forget gate, and the output gate in an LSTM unit, respectively, while ct
and ht denote the memory cell and the hidden state. xt is the input of the LSTM network. W s and bs are weights and
bias terms. σ(·) is the sigmoid function and ◦ denotes the element-wise multiplication.
Based on single-layer LSTM, deep LSTM networks are proposed which can yield significant improvement over
single-layer LSTM Graves et al. [2013]. Deep LSTMs are created by stacking multiple LSTM layers on top of each
other, with the output sequence of one layer forming the input sequence for the next. Specifically, the hidden states
output by the nth layer can be defined as
                                     hnt = H Whn−1→n hn−1   + Whn hnt−1 + bnh ,
                                                                             
                                                        t                                                         (7)
where H denotes the activation function between layers and h0t is defined as the input of LSTM xt . Whn−1→n denotes
the weights of the cells from the (n − 1)th layer to the nth layer and Whn denotes the weights of the cells from the
previous time step to the current time step in the nth layer.
In addition to the development of LSTMs in the depth direction, researchers also exploit multi-task learning (MTL)
frameworks to jointly learn across multiple related tasks. In Liu et al. [2016], the authors proposed three different
information sharing mechanisms to help LSTM networks learn from multiple tasks. Unlike the previous methods such
as uniform-layer architecture, coupled-layer architecture, and shared-layer architecture, we proposed a memory fusion
mechanism between stacked LSTM networks to model the dependencies from different sequences of musical attributes.
The architecture of the proposed LSTM architecture with inter-branch memory fusion is shown in Fig. 3. Each branch
is a two-layer stacked LSTM network, consisting of a fusion layer that connects with other branches and an independent
layer that predict the output for the current attribute.
Fig. 3 is an example of the proposed Memofu architecture of a two-branch (m and n) setting. In our ConL2M
architecture, three branches of music attribute generators fuse with each other to learn inter-branch information while
the input of the three branches are the same lyrics embedding xt . Specifically, the memory cells for the branch j in the
proposed Memofu architecture can be defined as follows:

                                                                                                    
                                 (j),in                                                (i),in
                                                                       X
                            c̃t           = tanh Wc(j),in xt +               Uc(i→j) ht−1 + bc(j),in  ,                (8)
                                                                  i∈{p,d,r}
                                                                                              
                            (j),out                         (j),in              (j),out
                           c̃t            = tanh Wc(j),out ht      + Uc(j),out ht−1 + b(j),out
                                                                                        c        ,                       (9)
where j ∈ {p, d, r}, and p, d, and r represent the three branches in our network, corresponding to the three musical
attributes, pitch, duration, and rest, respectively. The notation out represents the input layer as well as the fusion layer
in our LSTM network (marked in blue in Fig. 3) and out represents the independent output layer (marked in green in
Fig. 3). W s and U s are the weights and bs are bias terms.
Compared with the computation of c̃t in vanilla LSTM as shown in (4), the memory cells in our fusion layer not only
consider the previous hidden state of the current LSTM P branch, but also learn the dependencies from the previous
hidden states of other LSTM branches, as shown in the     term in (8). Meanwhile, the output layer remains independent
across LSTM branches like standard stacked LSTM networks as shown in (9). Intuitively, the in LSTM layer helps the
model learn the inter-dependency of the different attribute sequences in the generation process while the out LSTM
layer focuses on predicting the distribution of the current attribute. After computing c̃t s through the above memory
fusion mechanism, the memory cells ct s and hidden states ht s are derived by (5) and (6). Specifically, the output of
each branch is given by mapping the hidden states of the output LSTM layer yt = Wy hout  t    + by .


                                                                   5
                                      Controllable Lyrics-to-Melody Generation


                      Figure 3: Illustration of two-branch stacked LSTM with memory fusion.


3.3   Reference style embedding (RSE)

The proposed RSE aims to help the model learn better style information of a melody sequence and make possible
the controllable generation process in the inference stage with human interaction. In our lyrics-to-melody generation
task, we use statistical features of target sequences of each music attribute as style features, namely range, average,
and variance of the music attributes. These style features are not only straightforward to compute, but also reliable in
interpreting the musical style. For example, given the same lyrics, a melody in Rock genre may have a lower duration
range (stable rhythm), while a Jazz melody usually gets higher duration variance (swingy rhythm).
Detailed explanations of the meaning of the features and their relations to human perception of music are listed as
follows:

       • Pitch Range (PR): the vocal range of the melody. Higher the PR, the melody will cover a larger vocal range.
         Lower the PR, the melody will fall in a narrower pitch band.
       • Pitch Average (PA): the average absolute pitch level. Higher the PA, the melody may be sung by a singer with
         a higher vocal range and vise versa.
       • Pitch Variance (PV): the tendency of the pitch contour. Higher the PV, the melody will tend to have a more
         “jumping” feeling in its development. Lower the PV, the melody will tend to have a more stable feeling.
       • Duration Range (DR): the degree of rhythm changes in melody. Higher the DR, the melody will have more
         tendency to include both long notes and short notes. Lower the DR, the melody will tend to have more similar
         note duration.
       • Duration Average (DA): the average note duration level of the melody. Higher the DA, the melody will have
         more long notes and feel slower vise versa.


                                                           6
                                       Controllable Lyrics-to-Melody Generation


       • Duration Variance (DV): the complexity of the rhythm of the melody. Higher the DV, the melody tends to
         have more complex rhythm patterns like Hip-hop music. Lower the DV, the melody tends to have more fixed
         rhythm patterns like Dance music.
       • Rest Range (RR): The longest rest note in the melody. Higher the RR, the melody will have longer rest notes
         within vise versa.
       • Rest Average (RA): The average rest note duration in the melody. Higher the RA, the melody will have more
         rest time vise versa.
       • Rest Variance (RV): The pattern of the rest notes of the melody. Higher the RV, the melody will tend to have
         more different rest notes vise versa.

In practice, the above style features are calculated for each melody sequence in the data pre-processing stage. Because
these statistics are taken from all the time steps of the target music attribute sequences, they contain sequence-level
style information of melodies for our model to refer to. The extracted style features are continuous values (except for
pitch range because pitch values are discrete), which are discretized and encoded as one-hot vectors reffattr
                                                                                                            t ,

                                               reffattr
                                                    t = OneHot(f t
                                                                  attr
                                                                       ),                                             (10)

where attr denotes pitch, duration, and rest, while f t denotes three features, namely range, average, and variance. Then,
for each branch, the feature vectors are concatenated to form the RSE of the corresponding branch as

                                          ref attr = [refrng
                                                         attr      attr
                                                              , refavg       attr
                                                                        , refvar  ].                                  (11)

                                                          attr
Then, in one time step of LSTM, RSE is concatenated with yt−1  to form the input for each branch,

                                          inputattr
                                               t
                                                              attr
                                                    = Concat(yt−1  , ref attr ).                                      (12)

In the recurrent training procedure, RSE acts as a sequence-level condition, being fed into LSTM in every time step of
the generation process to steer the generative model. RSE is also fed into the discriminator to affect the adversarial
training.
As a brief discussion, the three extracted RSE features, namely pitch, duration, and rest, are not independent of each
other, i.e., the variance of a sequence can be positively correlated with the range of a sequence. Nevertheless, they still
capture the different properties of data distribution in one sequence. For instance, a sequence with a large range value
may only contain one data point distributed far from the mean, while a sequence with a large variance value indicates a
large dispersion degree of all data points in the sequence. Our experimental results in 5.5 and 5.6 verified that our RES
technique is capable to control the musical style of the generated sequences in different aspects although there remain
some correlations between the RSE inputs.

3.4   Sequence-level statistical loss (SeqLoss)

In discrete-valued sequence generation tasks like machine translation, CE loss often acts as a default choice for loss
function. However, in lyrics-melody data, the correlation between lyrics and melody is relatively weaker and melodies
in different musical styles can correspond to the same lyrics. Thus, CE loss will limit the generation diversity and
generalization ability of the model, considering the fact that the existing paired lyrics-melody datasets are far from
covering all the relationships and alignment between lyrics and melody in the real world. To overcome this difficulty,
we propose SeqLoss to guide the model to focus on learning the sequence-level musical features.
The Gumbel-softmax relaxation technique is originally proposed to solve the non-differentiable problem of discrete-
valued GAN training, which is also exploited in melody generation tasks because music attributes are discrete values
in nature. Taking the advantages of Gumbel-softmax, we can derive a differentiable approximation of the label as a
one-hot vector from the output logits o:

                                           p̂attr
                                             t    = GumbelSoftmax(oattr
                                                                   t−1 )
                                                                                                                      (13)
                                                 ≈ OneHot(arg max(oattr
                                                                   t−1 )),

where p̂attr
        t    ∈ RK denotes the predicted probabilities of the generated music attributes, and K denotes the dimension
of the embedded music attributes.


                                                              7
                                         Controllable Lyrics-to-Melody Generation


Then, we can compute the mean and variance of the sequence of generated music attributes as
                                                     T     K
                                                                            !
                                           attr   1X X               attr,t
                                         m̂     =              k · p̂k        ,                                             (14)
                                                  T t=1
                                                          k=1
                                                  T     K
                                                                                   !2
                                   attr      1 X X               attr,t       attr
                                v̂      =                  k · p̂k      − m̂          ,                                     (15)
                                           T − 1 t=1
                                                             k=1
where k ∈ {1, 2, ..., K} denotes the class labels of the attribute and p̂attr,t
                                                                          k     denotes the predicted probability of the
kth class of the attribute in time step t. T is the length of the sequence. Here, prior music knowledge is involved in
the optimizing process to guide the model instead of only considering the difference between the probability token
distributions of predictions and ground-truth.
Then, our proposed SeqLoss can be defined as
                                        Lattr
                                          seq = α1 · MSE(m̂
                                                            attr
                                                                 , mattr )
                                                                                                                  (16)
                                                 + α2 · MSE(v̂ attr , v attr ),
where α1 and α2 are hyperparameters to weight the loss terms. MSE(·, ·) denotes the computation mean square error
                                                     PL
(MSE) of two vectors of length L by MSE(x, y) = i=1 (xi − yi )2 . In our implementation, MSEs of the mean and
variance of the sequence of generated music attributes are computed on every batch. Compared with traditional CE loss,
SeqLoss not only improves the diverse generation ability of the model, but also introduces prior knowledge of labels to
measure the distance between different label classes to optimize the model better on the specific task.

4   Dataset
In our experiment, a large paired lyrics-melody dataset proposed in [Yu et al., 2021] is used to train and evaluate the
models, which contains 13,251 paired lyrics-melody sequences. Each sequence pair consists of 20 syllables of lyrics
and corresponding 20 notes of melodies in form of triplets of music attributes [ytpitch , ytduration , ytrest ], as shown in Fig.
2. Because some melodies in the original dataset contain unreal pitch and note duration for human singing, we filtered
the dataset to keep the meaningful lyrics-melody data pairs. The details of filtering rules are shown in Table 1, which is
decided according to the common singing ability of human. The distribution of the music attributes after the filtering
pipeline is shown in Fig. 4.

                                      Features              Range      Musical Meaning
                                      Pitch Range          0-48           4 octaves
                                      Pitch Average       36-84           C2 to C6
                                      Duration Range        0-8             2 bars
                                      Duration Average      0-4             1 bar
                                      Rest Range            0-8             2 bars
                                           Table 1: Conditions for filtering data.


                                 Figure 4: Distribution of music attributes in the dataset.

After data filtering, 10,768 pairs of lyrics-melody sequences are kept to split the train, validation, and test dataset in an
8:1:1 ratio. The same train/validation/test dataset is used for training and evaluating all models.


                                                               8
                                       Controllable Lyrics-to-Melody Generation


5     Experiment
In this section, we discuss the experiments and evaluation results to demonstrate the generation ability and controllability
of the proposed ConL2M. Objective evaluation metrics and music features are used to evaluate generation quality.
Self-BLEU scores Zhu et al. [2018] are used to analyze generation diversity. Experiments to demonstrate controllability
are designed and conducted. Moreover, subjective evaluation metrics for controllability are proposed in this section.
In addition, some strongest existing works of melody generation from lyrics such as TBC-LSTM-GAN Srivastava et al.
[2022] and C-Hybrid-GAN Yu et al. [2022] are selected as the baselines in objective evaluation and subjective evaluation,
which outperform the earliest methods such as conditional LSTM-GAN and MLE Yu et al. [2021]. TBC-LSTM-GAN
consists of three independent LSTM networks as melody the generator and one LSTM network as the discriminator.
C-Hybrid-GAN exploits RMC technique to model the dependency inside each sequence of attributes during the training
of the generator and discriminator. In addition, three competitive ablation models are implemented to compare with the
proposed ConL2M:

      1. Memofu: multi-branch LSTM generator with the Memofu mechanism, LSTM discriminator, and RSGAN loss
         with Gumbel-softmax technique.
      2. SeqMemofu: multi-branch LSTM generator with Memofu mechanism, LSTM discriminator, and RSGAN loss
         with Gumbel-softmax technique, and jointly using the Seqloss.
      3. ConMemofu: multi-branch LSTM generator with Memofu mechanism, LSTM discriminator, and RSGAN
         loss with Gumbel-softmax technique, adding the RSE module.

5.1   Experiment setup

To verify the effects of the proposed techniques, we trained the proposed model, ablation models, and the baseline
models with the shared configurations in Table 2. The generator is pre-trained for 40 epochs with CE loss. Then the
generator and the discriminator are together trained with RSGAN loss for 120 epochs. Adam optimizers Kingma and
Ba [2017] are used with β1 = 0.9 and β2 = 0.99. Gradient clipping of 5 is applied. The maximum temperature of
Gumbel-softmax is 1,000 and the batch size is 512.

                               Table 2: Configuration of the generator and discriminator
                                               Embedding        Hidden      LSTM       Output
                              Module
                                               Dimension Dimension Units Dimension
                                    Pitch            128            32           64          70
                      Generator     Duration         64             16           32          10
                                    Rest             32              8           16          5
                          Discriminator          128+64+32          32           64         logits

In ConMemofu and ConL2M models which exploit the RSE technique, the RSE vectors of music attributes are encoded
                                                                               attr
by k-bin discritizers. The dimension of RSE for range feature is computed by krng   = max(rng attr ) − min(rng attr ).
The dimension of pitch RSE for the average feature is computed by kavg = round(max(avg attr ) − min(avg attr )).
                                                                       p

The dimension of duration and rest RSE for the average feature is designated to 10 because the class numbers of these
two attributes are much fewer. The dimension of pitch, duration, and rest RSE for variance feature is designated to 30,
20, and 20, respectively.
In the adversarial steps of SeqMemofu and ConL2M, SeqLoss of each music attribute is exploited to update the
parameters of the corresponding generator branch in a multi-task learning manner.

5.2   Objective evaluation

To evaluate the proposed model, we generate melodies from the 805 sequences of lyrics in the test set and extract the
music properties following [Yu et al., 2021]. The detailed explanations of the measurements can be found in [Yu et al.,
2021]. The evaluation results of our proposed model against state-of-the-art models as baselines and other ablation
models are shown in Table 3.
Our proposed model outperforms other methods in most metrics. C-Hybrid-GAN better learns the repetitions in the
pitch sequences thanks to the self-attention in the RMC. Overall, the proposed ConL2M achieves the best performance
in objective evaluation.


                                                             9
                                      Controllable Lyrics-to-Melody Generation


                                                MIDI     2-MIDI     3-MIDI     Unique     Restless   Avg      Song
      Models
                                                Span      Reps       Reps      MIDI        Notes     Rest    Length
      Ground-Truth                             10.38    7.33      3.72      5.91    15.82            0.54    37.39
      TBC-LSTM-GANSrivastava et al. [2022] 12.05        5.45      2.03      6.97    15.91            0.58    38.07
      C-Hybrid-GANYu et al. [2022]             10.77    6.36      2.62      6.25    16.45            0.46    35.20
      Memofu                                   11.72    5.84      2.27      6.71    16.19            0.52    37.02
      SeqMemofu                                11.98    5.22      1.87      7.06    16.62            0.45    34.49
      ConMemofu                                11.76    5.64      2.15      6.84    15.95            0.47    35.86
      ConL2M (Proposed)                        10.75    5.86      2.23      6.61    15.61            0.52    37.32
                      Table 3: Evaluation of the proposed model against comparing models.


5.3     Style feature analysis

In order to evaluate the melody sequences generated by comparing models, we analyze the selected features of the
music attributes of the generated melodies. For each pair of generated melody and ground-truth sequences, range,
average, and variance of three attributes (pitch, duration, and rest) are calculated. Then, the MSEs on the test set are
calculated. The evaluation results of different models are visualized by Fig. 5.


                                  Figure 5: Radar plot of MSEs of attribute features.


                                                          10
                                       Controllable Lyrics-to-Melody Generation


Because the points on the axes represent the MSE of the corresponding feature, the generated quality is better when
the occupied area is smaller on the radar chart. We can observe that the model with the proposed Memofu slightly
outperformed the TBC-LSTM-GAN and C-Hybrid-GAN baselines. Moreover, adding the proposed SeqLoss further
improves the performance. When the proposed RSE layer is introduced to the model, the generation accuracy has a
significant improvement. This is also in accordance with our expectations because RSE offers the model more musical
information for reference. Finally, our proposed ConL2M model achieves the best performance in the feature analysis
experiment.

5.4   Generation diversity analysis

Generation diversity is a very important metric in music generation tasks. A well-trained generative model should
be able to generate diverse while high-quality content, which is much affected by the loss functions in the training
procedure. In our work, the SeqLoss is proposed to improve the quality of generated melodies while preserving the
generation diversity of GAN. To study the effects of different loss functions, we conduct an ablation study by training
our model with i) RSGAN loss only, ii) RSGAN together with CE loss, and iii) RSGAN together with the proposed
SeqLoss. During the training process, we record the Self-BLEU scores of the generated melodies in the validation
dataset. The results are shown in Fig. 6.


                          Figure 6: Generation diversity analysis of different loss functions.

Self-BLEU score is used as a metric to measure the diversity of melodies generated by our proposed model. The value
of the Self-BLEU score ranges between 0 and 1 with a smaller value of Self-BLEU implying a higher sample diversity
and hence less chance of mode collapse in the GAN model. Intuitively, the Self-BLEU score measures how a generated
melody sample is similar to the rest of the generated melody samples.

5.5   Controllability evaluation

In the training stage of ConL2M, RSEs from ground-truth data are fed into the model to offer style information of
melodies. In the inference stage, thus, we can offer the RSEs of the desired musical style with input lyrics to control the
generation process. The input RSE in the controllable generation process can be defined as follows:


                                                            11
                                           Controllable Lyrics-to-Melody Generation


                                    RSEattr          attr            attr            attr
                                       in = [fp (rng norm ), fd (avg norm ), fr (var norm )],                          (17)
where rngnorm , avgnorm , and varnorm are normalized values in [0, 1] of the desired range, average, and variance,
respectively. f (·) denotes an embedding function that converts the normalized feature values to the RSE vectors. First,
a linear mapping function reverts the normalized values to the real values in the dataset. Then, the feature values are
embedded as one-hot vectors using the same k-bin discretizers of the training stage.
In order to quantitatively evaluate the controllability introduced by the proposed RSE technique, we choose a set of
values as the candidates, [0.2, 0.4, 0.6, 0.8], as the normalized value features. For all the melody features, namely
range, average, and variance of pitch, duration, and rest, we repeat the control variable experiment of lyrics-to-melody
generation. In each experiment, the controlled RSE input iterates in the candidate set while other RSE inputs remain
the same constants. Then, every RSE input is used to offer control signals for all the melodies in the test dataset. The
distribution of the corresponding music attributes in all generated melody sequences is visualized by the boxplots, as
shown in Fig. 7.
From the music attribute distribution given different RSE inputs, we can see that the generated melodies are effectively
controlled by the RSE inputs. When increasing the RSEs of range of the music attributes, the generated sequences
obviously have a larger range of distribution. When increasing the RSEs of average of the music attributes, the generated
sequences tend to distribute in higher value range. For the RSEs of variance, it is not easy to observe the patterns
in the boxplots due to the nature of boxplot visualization, but the controllability of variance can be verified by other
evaluation methods in this section. Overall, the proposed RSE technique demonstrates significant controllability of the
lyric-to-melody generation process in the experiment.

5.6        Sheet music case study

To study the controllability provided by RSE, we generate sheet music with different models and input RSE from the
same lyrics. In the inference, we represent input RSE by triplets of features as RSE attr
                                                                                     in = [rng
                                                                                                attr
                                                                                                     , avg attr , varattr ],
where rng, avg, and var are normalized values in [0, 1] of the desired range, average, and variance, respectively.
Fig. 8 shows an example of generated sheet music given lyrics. Comparing (a), (b), and (c), we can see SeqMemofu
generates more smooth melody contour than TBC-LSTM-GAN and C-Hybrid-GAN and manages to avoid unreal rest
notes. In (d), by randomly sampling a set of RSE inputs, Memofu shows the ability of capturing the rhythm of lyrics.
Then, we modify the RSE with higher pitch average in (e), and ConL2M generates notes with higher pitch. Moreover,
by modifying RSE of duration and rest with higher range and variance in (f), ConL2M generates complex rhythm of
melody with the same pitch contour and lyrics. Through analysis and comparison of the generated sheet music, our
proposed ConL2M not only generates better melodies, but also demonstrates significant controllability consistent with
human perception of music.

6         Subjective Evaluation
It is known that music evaluation is a very subjective recognition process related to personality, background, and taste.
Therefore, on top of objective evaluation, we also conduct subjective evaluations to study the generation quality and
controllability of the proposed models. In our subjective evaluation section, seven volunteers with music knowledge at
different levels are involved as subjects. All the results are submitted anonymously without personal information in the
following evaluation experiments.

6.1        Generation quality evaluation

In the subjective evaluation for generation quality, we generate melodies using the above five competing models given
three different pieces of input lyrics. Then singing voice audio is synthesized by Synthesizer V2 , a singing voice
synthesizing software, from generated melodies in MIDI format and the corresponding lyrics. Thus, 18 singing voice
audio of generated melodies are prepared to be rated by the subjects. We release and distribute the audio files for the
subjects and the subjects can locally play and listen to the audio. The sheet music of the melodies is also provided
with the audio files as a supplementary for those subjects who hope to read. In particular, each melody is played three
times in random order. After listening to each melody three times, we asked the subjects three questions as subjective
evaluation metrics for melody quality:

            • How good do you feel about the melody?
      2
          https://dreamtonics.com/synthesizerv/


                                                               12
                                   Controllable Lyrics-to-Melody Generation


   (a) Distributions of pitch values in the generated sequences given different input values of pitch control RSEs.


(b) Distributions of duration values in the generated sequences given different input values of duration control RSEs.


    (c) Distributions of rest values in the generated sequences given different input values of rest control RSEs.
                               Figure 7: Controllability evaluation experiments.


                                                         13
              Controllable Lyrics-to-Melody Generation


                    (a) Generated by TBC-LSTM-GAN.


                     (b) Generated by C-Hybrid-GAN.


                       (c) Generated by SeqMemofu.


(d) RSE pin =[0.7,0.7,0.8], RSE din =[0.1,0.1,0.1], and RSE rin =[0.1,0.1,0.1].


(e) RSE pin =[0.3,0.9,0.1], RSE din =[0.1,0.1,0.1], and RSE rin =[0.1,0.1,0.1].


(f) RSE pin =[0.3,0.9,0.1], RSE din =[0.2,0.1,0.3], and RSE rin =[0.3,0.1,0.2].
                    Figure 8: Generated sheet music.


                                     14
                                      Controllable Lyrics-to-Melody Generation


       • How good do you feel about the rhythm?
       • How fitting do you feel about the melody and the lyrics?

Then, the subjects give a score from 1 to 5 (very bad, bad, okay, good, very good) to rate the generated melody for each
question. The averaged evaluation results are shown in Fig. 9.


                            Figure 9: Results of subjective evaluation of generation quality.

Evaluation results show that our proposed ConL2M performs best through all the comparing models, approaching the
ground-truth. Meanwhile, there is still a gap between generated melodies and ground-truth ones, indicating the potential
of further improving the generation quality.

6.2   Controllability evaluation

Controllability of the melody generation process is an important aspect of our work. Therefore, we propose a subjective
evaluation method and design experiment to demonstrate the controllability of the proposed ConL2M model. Firstly, we
choose four aspects of musical style as the feature that we desire to control, which are i) pitch distribution, ii) melody
contour, iii) tempo speed, and iv) rhythm pattern. For each style feature to be studied, we generate melodies from lyrics
with three different sets of RSE inputs. The values of the RSE inputs are designated to generate three different melodies
and corresponding audio in the desired musical style. Then, for each feature group of generated melodies, we ask the
subjects to rank the melodies according to the specific feature after listening in random order. Specifically, the ranking
questions for each style feature are listed below:

       • Pitch distribution: please rank the pitch of the melody from low to high.
       • Melody contour: please rank the melody contour from flat to fluctuate.
       • Tempo speed: please rank the tempo speed from slow to fast.
       • Rhythm pattern: please rank the rhythm pattern from steady to complex.

If the answer of the subject is the same order as the input RSE intends to generate, we get 1 score. Or else, we get 0.
In such way, we use 5 pieces of different lyrics to generate melodies to be evaluated and accumulate the scores for
the controlling style features. Finally, we get a 5-scale score for each style feature after averaging the subjects. The
evaluation results are shown in Table 4.

                                Control       Pitch        Melody     Tempo      Rhythm
                                Feature    Distribution    Contour    Speed      Pattern
                                Score        4.92          3.63       4.76       3.52
                                Table 4: Subjective evaluation of style controllability.


Among the tests, the subjects get a high score in ranking pitch distribution and tempo speed, proving significant
controllability of the proposed ConL2M. Relative lower scores for recognizing melody contour and rhythm pattern may


                                                           15
                                      Controllable Lyrics-to-Melody Generation


partly owe to the indirectness of such musical features. The results of controllability experiments also inspire us to
design higher-level and more explicit human interaction for controllable music generation in future work.

7   Conclusion
To address the generation quality and controllability issues in the lyrics-to-melody generation task, we proposed
ConL2M in this paper towards controllable lyrics-to-melody generation. SeqLoss is exploited to help the model better
learn the correlation between lyrics and melody data and meaningful information at the sequence level. RSE technique
realizes significant controllability of the generation process as well as improves generation quality. Experiment results
and evaluation metrics confirm that ConL2M has great power of composing melody given lyrics as an AI songwriter.
Moreover, our proposed techniques can be conveniently extended to some suitable tasks, such as symbolic music
generation conditioning on input sequences or labels. Future work will focus on data augmentation methods for the
lyrics-melody dataset, advanced generation architecture, and better human interaction pipelines for controlling the
generation process.

References
Geraint A. Wiggins. A preliminary framework for description, analysis and comparison of creative systems. Knowledge-
  Based Systems, 19(7):449–458, November 2006. doi: 10.1016/j.knosys.2006.04.009.
Yi Yu, Abhishek Srivastava, and Simon Canales. Conditional LSTM-GAN for Melody Generation from Lyrics. ACM
  Transactions on Multimedia Computing, Communications, and Applications, 17(1):35:1–35:20, April 2021. doi:
  10.1145/3424116.
Abhishek Srivastava, Wei Duan, Rajiv Ratn Shah, Jianming Wu, Suhua Tang, Wei Li, and Yi Yu. Melody Generation
  from Lyrics Using Three Branch Conditional LSTM-GAN. In MultiMedia Modeling, pages 569–581, 2022. doi:
 10.1007/978-3-030-98358-1_45.
Zhonghao Sheng, Kaitao Song, Xu Tan, Yi Ren, Wei Ye, Shikun Zhang, and Tao Qin. SongMASS: Automatic Song
  Writing with Pre-training and Alignment Constraint, December 2020.
Jean-Pierre Briot, Gaëtan Hadjeres, and François-David Pachet. Deep Learning Techniques for Music Generation – A
  Survey, August 2019.
Shulei Ji, Jing Luo, and Xinyu Yang. A Comprehensive Survey on Deep Music Generation: Multi-level Representations,
  Algorithms, Evaluations, and Future Directions, November 2020.
Filippo Carnovalini and Antonio Rodà. Computational Creativity and Music Generation Systems: An Introduction to
   the State of the Art. Frontiers in Artificial Intelligence, 3, 2020.
Keunwoo Choi, George Fazekas, and Mark Sandler. Text-based LSTM networks for Automatic Music Composition,
  April 2016.
Margareta Ackerman and David Loker. Algorithmic Songwriting with ALYSIA, December 2016.
Hangbo Bao, Shaohan Huang, Furu Wei, Lei Cui, Yu Wu, Chuanqi Tan, Songhao Piao, and Ming Zhou. Neural Melody
  Composition from Lyrics, September 2018.
Yi Yu, Zhe Zhang, Wei Duan, Abhishek Srivastava, Rajiv Shah, and Yi Ren. Conditional hybrid GAN for melody
  generation from lyrics. Neural Computing and Applications, October 2022. doi: 10.1007/s00521-022-07863-5.
Ian Goodfellow, Jean Pouget-Abadie, Mehdi Mirza, Bing Xu, David Warde-Farley, Sherjil Ozair, Aaron Courville, and
  Yoshua Bengio. Generative Adversarial Nets. In Advances in Neural Information Processing Systems, volume 27,
  2014.
Hao-Wen Dong, Wen-Yi Hsiao, Li-Chia Yang, and Yi-Hsuan Yang. MuseGAN: Multi-track Sequential Generative
  Adversarial Networks for Symbolic Music Generation and Accompaniment, November 2017.
Diederik P. Kingma and Max Welling. Auto-Encoding Variational Bayes, May 2014.
Adam Roberts, Jesse Engel, Colin Raffel, Curtis Hawthorne, and Douglas Eck. A Hierarchical Latent Vector Model for
  Learning Long-Term Structure in Music, November 2019.
Ke Chen, Cheng-i Wang, Taylor Berg-Kirkpatrick, and Shlomo Dubnov. Music SketchNet: Controllable Music
  Generation via Factorized Representations of Pitch and Rhythm, August 2020.
Ziyu Wang, Dingsu Wang, Yixiao Zhang, and Gus Xia. Learning Interpretable Representation for Controllable
  Polyphonic Music Generation, August 2020.


                                                          16
                                     Controllable Lyrics-to-Melody Generation


Jian Wu, Xiaoguang Liu, Xiaolin Hu, and Jun Zhu. PopMNet: Generating structured pop music melodies using neural
   networks. Artificial Intelligence, 286:103303, September 2020. doi: 10.1016/j.artint.2020.103303.
Shuqi Dai, Zeyu Jin, Celso Gomes, and Roger B. Dannenberg. Controllable deep melody generation via hierarchical
   music structure representation, September 2021.
Zeqian Ju, Peiling Lu, Xu Tan, Rui Wang, Chen Zhang, Songruoyao Wu, Kejun Zhang, Xiangyang Li, Tao Qin, and
   Tie-Yan Liu. TeleMelody: Lyric-to-Melody Generation with a Template-Based Two-Stage Method, September 2021.
Wei Duan, Zhe Zhang, Yi Yu, and Keizo Oyama. Interpretable Melody Generation from Lyrics with Discrete-Valued
   Adversarial Training. In Proceedings of the 30th ACM International Conference on Multimedia, pages 6973–6975,
   October 2022. doi: 10.1145/3503161.3547742.
Pengfei Liu, Xipeng Qiu, and Xuanjing Huang. Recurrent neural network for text classification with multi-task learning.
   In Proceedings of the Twenty-Fifth International Joint Conference on Artificial Intelligence, pages 2873–2879, July
   2016.
Alex Graves, Abdel-rahman Mohamed, and Geoffrey Hinton. Speech Recognition with Deep Recurrent Neural
   Networks, March 2013.
Yuxuan Wang, Daisy Stanton, Yu Zhang, R. J. Skerry-Ryan, Eric Battenberg, Joel Shor, Ying Xiao, Fei Ren, Ye Jia, and
   Rif A. Saurous. Style Tokens: Unsupervised Style Modeling, Control and Transfer in End-to-End Speech Synthesis,
   March 2018.
Eric Jang, Shixiang Gu, and Ben Poole. Categorical Reparameterization with Gumbel-Softmax, August 2017.
Sepp Hochreiter and Jürgen Schmidhuber. Long Short-Term Memory. Neural Computation, 9(8):1735–1780, November
   1997. doi: 10.1162/neco.1997.9.8.1735.
Alexia Jolicoeur-Martineau. The relativistic discriminator: A key element missing from standard GAN, September
   2018.
Tomas Mikolov, Ilya Sutskever, Kai Chen, Greg Corrado, and Jeffrey Dean. Distributed Representations of Words and
   Phrases and their Compositionality, October 2013.
Yaoming Zhu, Sidi Lu, Lei Zheng, Jiaxian Guo, Weinan Zhang, Jun Wang, and Yong Yu. Texygen: A Benchmarking
   Platform for Text Generation Models. In The 41st International ACM SIGIR Conference on Research & Development
   in Information Retrieval, pages 1097–1100, June 2018. doi: 10.1145/3209978.3210080.
Diederik P. Kingma and Jimmy Ba. Adam: A Method for Stochastic Optimization, January 2017.


                                                         17
