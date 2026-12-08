---
title: "VISinger: Variational Inference with Adversarial Learning for End-to-End Singing Voice Synthesis"
authors: "Yongmao Zhang, Jian Cong, Heyang Xue, Lei Xie, Pengcheng Zhu, Mengxiao Bi"
year: 2022
venue: "ICASSP 2022"
source_url: "https://arxiv.org/abs/2110.08813"
pdf_url: "https://arxiv.org/pdf/2110.08813.pdf"
code_url: null
relevance_note: >
  VISinger generates singing audio end to end from lyrics and score-related inputs using variational inference and adversarial learning. It clarifies how note durations, F0, and acoustic details interact in a differentiable singing pipeline. Pansori research can use its input assumptions to decide which mode and ornament information must be explicit in the MIDI-like score.
---

# **VISINGER: VARIATIONAL INFERENCE WITH ADVERSARIAL LEARNING FOR END-TO-END SINGING VOICE SYNTHESIS** 

_Yongmao Zhang_<sup>1</sup> _, Jian Cong_<sup>1</sup> _, Heyang Xue_<sup>1</sup> _, Lei Xie_<sup>1</sup><sup>_∗_</sup> _, Pengcheng Zhu_<sup>2</sup> _, Mengxiao Bi_<sup>2</sup> 

1Audio, Speech and Language Processing Group (ASLP@NPU) School of Computer Science, Northwestern Polytechnical University, Xi’an, China 2Fuxi AI Lab, NetEase Inc., Hangzhou, China 

## **ABSTRACT** 

In this paper, we propose _VISinger_ , a complete end-to-end highquality singing voice synthesis (SVS) system that directly generates singing audio from lyrics and musical score. Our approach is inspired by VITS [1], an end-to-end speech generation model which adopts VAE-based posterior encoder augmented with normalizing flow based prior encoder and adversarial decoder. VISinger follows the main architecture of VITS, but makes substantial improvements to the prior encoder according to the characteristics of singing. First, instead of using phoneme-level mean and variance of acoustic features, we introduce a length regulator and a frame prior network to get the frame-level mean and variance on acoustic features, modeling the rich acoustic variation in singing. Second, we further introduce an F0 predictor to guide the frame prior network, leading to stabler singing performance. Finally, to improve the singing rhythm, we modify the duration predictor to specifically predict the phoneme to note duration ratio, helped with singing note normalization. Experiments on a professional Mandarin singing corpus show that VISinger significantly outperforms FastSpeech+NeuralVocoder two-stage approach and the oracle VITS; ablation study demonstrates the effectiveness of different contributions. 

**_Index Terms_ —** Singing voice synthesis, variational autoencoder, adversarial learning, normalizing flows 

## **1. INTRODUCTION** 

Automatic human voice generation has been significantly advanced by deep learning. Aiming to mimic human speaking, text to speech (TTS) has witnessed tremendous progress with near human-parity performance. On the other hand, singing voice synthesis (SVS), which aims to generate singing voice from lyrics and music scores, has also been advanced with similar neural modeling framework in speech generation. Compared with speech synthesis, synthetic singing should not only be pronounced correctly according to the lyrics, but also conform to the labels of the music score. As the variation of acoustic features including fundamental frequency in singing is more abundant, and there are subtle pronunciation skills such as vibrato, modeling of singing voice is more challenging. 

A typical deep learning based two-stage singing synthesis system generally consists of an acoustic model and a vocoder [2, 3, 4, 5]. The acoustic model generates intermediate acoustic features from lyrics and music scores while the vocoder converts these acoustic features into waveform. For example, in [6, 7], the neural acoustic model generates spectrum, excitation and aperiodicity parameters and then singing voice is synthesized using the World [8] vocoder. FastSpeech [9], as a non-AR (auto-aggressive) model, was first used 

* Corresponding author. 

for speech generation and recently adopted in singing synthesis [6] with state-of-the-art performance. As neural vocoders, e.g., WaveRNN [10] and HiFiGAN [11] have achieved high-fidelity speech generation, they have become the mainstream in current singing voice synthesis systems to reconstruct singing waveform from intermediate acoustic representation like mel-spectrum [12, 13, 14]. 

Although these two-stage human voice generation systems made huge progress, the independent training of the two stages, i.e., the neural acoustic model and the neural vocoder, also leads to a _mismatch_ between the training and inference stages, resulting in degraded performance. Specifically, the neural vocoder is trained using the ground truth intermediate acoustic representation, e.g., melspectrum, but the predicted representation from the acoustic model is adopted during inference, resulting in distributional difference between the real and predicted intermediate representations. There are some tricks to alleviate this mismatch problem, including adopting the predicted acoustic features in neural vocoder fine-tuning and adversarial training [15]. 

A straightforward solution is to plug the two stages to become a unified model trained in an end-to-end manner. In text-to-speech synthesis, this kind of solutions have been recently explored, including FastSpeech2s [16], EATS [17], Glow-WaveGAN [18] and VITS [1]. In general, these works merge acoustic model and neural vocoder into one model enabling end-to-end learning or adopt a new latent representation instead of mel-spectrum to more easily confine the two parts work on the same distribution. Theoretically, end-toend training can achieve better sound quality and simpler training and inference process. Among the end-to-end models, VITS uses a variational autoencoder (VAE) [19] to connect the acoustic model and the vocoder, which adopts variational inference augmented with normalizing flows and an adversarial training process, generating more natural-sounding than current two-stage models. 

In this paper, we build upon VITS and propose _VISinger_ , an endto-end singing voice synthesis system based on variational inference (VI). To the best of our knowledge, VISinger is the first end-to-end solution in solving the two-stage mismatch problem in singing generation. It is non-trivial to adopt VITS in singing voice synthesis, because singing has substantial difference with speaking, although they both evolve from the same human vocal system. First, phonemelevel mean and variance of acoustic features are adopted in the flowbased prior encoder of VITS. In the singing task, we introduce a length regulator and a frame prior network to obtain the frame-level mean and variance instead, modeling the rich acoustic variation in singing and leading to more natural singing performance. As an ablation study, we find that simply increasing the number of layers of flow without adding the frame prior network can not achieve the same performance gain. Second, as intonational rendering is vital in 

singing, we particularly model the intonational aspects by introducing an F0 predictor to further guide the frame prior network, leading to more stable singing with natural intonation. Finally, to improve the rhythm delivery in singing, we modify the duration predictor to specifically predict the phoneme to note duration ratio, helped with singing note normalization. Experiments on a professional Mandarin singing corpus show that the proposed VISinger significantly outperforms the FastSpeech+Neural-Vocoder two-stage approach and the oracle VITS. 

the Liner Spectrum extractor as a fixed signal processing layer in the encoder. The encoder firstly transforms raw waveform to linerspectrum with the signal processing layer. Similar with VITS, taking the linear spectrum as input, we use several WaveNet [21] residual blocks to extract a sequence of hidden vector and then produces the mean and variance of the posterior distribution _p_ ( _z|y_ ) by a linear projection. Then we can get the latent _z_ sampled from _p_ ( _z|y_ ) using the reparametrization trick. 

## **2.2. Decoder** 

## **2. METHOD** 

As illustrated in Figure 1, inspired by VITS [1], we formulate the proposed model as a conditional variational autoencoder (CVAE), which mainly includes three parts: a posterior encoder, a prior encoder and a decoder. The posterior encoder extracts the latent representation _z_ from the waveform _y_ , and the decoder reconstructs the waveform _y_ ˆ according to _z_ : 





In addition, we use a prior encoder to get a prior distribution _p_ ( _z|c_ ) of the latent variables _z_ given music score condition _c_ . CVAE adopts a reconstruction objective _Lrecon_ and a prior regularization term as: 

_Lcvae_ = _Lrecon_ + _DKL_ ( _q_ ( _z|y_ ) _||p_ ( _z|c_ )) + _Lctc,_ (3) 

where _DKL_ is the Kullback-Leibler divergence and _Lctc_ is the connectionist temporal classification (CTC) loss [20]. For the reconstruction loss, we use L1 distance of mel-spectrum between the ground truth and the generated waveform. In the following, we will introduce the details of the three modules. 



<!-- Start of picture text -->
 DiscriminatorDecoder &  Prior Encoder<br>Real/Fake Real/Fake Flow training<br>inference<br>MSD MPD<br>Raw<br>Wavefrom<br>Projection<br>Decoder<br>Frame Prior Network logF0<br>Posterior<br>Encoder F0<br>Predictor<br>Slice<br>Position<br>Encoding<br>Posterior<br>Encoder Phoneme Predictor Length Regulator duration<br>Linear<br>Spectrogram Duration<br>Predictor<br>Liner Spectrum Text Encoder<br>extractor<br>Raw  Phoneme Note PitchID Note Duration<br>Wavefrom<br><!-- End of picture text -->

**Fig. 1** . Architecture of VISinger 

## **2.1. Posterior Encoder** 

The posterior encoder encodes the waveform _y_ into a latent representation _z_ . To keep the original viewpoint in autoencoder, we treat 

The decoder generates audio waveform according to the extracted intermediate representation _z_ . For more efficient training, we only feed the sliced _z_ into the decoder rather than the entire length to produce the corresponding audio segment. Following VITS, we also use GAN-based training to improve the quality of the reconstructed speech. The discriminator D follows HiFiGAN’s Multi-Period Discriminator (MPD) and Multi-Scale Discriminator (MSD). Specifically, the GAN losses for the generator G and the discriminator D are defined as: 





Furthermore, we use the feature matching loss _Lfm_ as an additional loss to learn the generator for more stable training. The feature matching loss minimizes the L1 distance between the feature map extracted from intermediate layers in each discriminator. 

## **2.3. Prior Encoder** 

Given music score condition _c_ , the prior encoder provides the prior distribution _p_ ( _z|c_ ) used for the prior regularization term of CVAE. The text encoder takes music score as input and produces a phoneme-level representation. To match the frequency of _z_ , we use Length Regulator in FS2 [16] to expand the phoneme-level representation to frame-level representation _htext_ . As acoustic variation is more salient in singing and different frames in a phoneme may obey different distributions, we add a frame prior network to generate fine-grained prior normal distribution with mean _µθ_ and variance _σθ_ . In order to improve the expressiveness of prior distribution and provide more supervisory information for the potential variable _z_ , a normalizing flow _fθ_ and a phoneme predictor are added to the prior encoder. The phoneme predictor consists of two layers of FFT, and the output of the module will calculate the CTC loss [20] with phoneme. 



## _2.3.1. Text Encoder_ 

The music score of a song mainly includes lyrics, note duration and note pitch. We first convert the lyrics to a phoneme sequence. Note duration is the number of frames corresponding to each note, and note pitch is converted to Pitch ID following the MIDI standard [22]. The note duration sequence and note pitch sequence are extended to the length of the phoneme sequence. The text encoder which consists of multiple FFT blocks takes the above three sequences in phonemelevel as input and generates a phoneme-level representation of music score. 

## _2.3.2. Length Regulator_ 

Since the pronunciation of each phoneme in singing is rather complicated than speaking, we specifically add a Length Regulator (LR) module to expand phoneme-level representation to frame-level representation _htext_ . In the training process, the ground truth duration 

_d_ corresponding to each phoneme is used for expansion, and the predicted duration _d_<sup>ˆ</sup> is used in the synthesis process. The duration predictor is composed of multiple one-dimensional convolution layers. Because the duration information in the score defines the overall rhythm and speed of singing, here we do not use the stochastic duration predictor as in VITS. Since the note duration _dN_ in the music score provides a prior information for the duration prediction, we make the duration prediction based on the note duration. The duration predictor predicts the ratio of the phoneme duration to the corresponding note duration, denoted by _r_ . We call this as note normalization (Note Norm). Finally, the duration loss can be expressed as below: 





The product of _r_ and _dN_ is the predicted number of frames _d_<sup>ˆ</sup> , which guides LR in the synthesis process. The predicted phoneme duration _d_ ˆ will match the label in the score. 

where _Ladv_ ( _G_ ) and _Ladv_ ( _D_ ) are the GAN loss of G and D respectively, and feature matching loss _Lfm_ is added to improve the stability of the training. The loss of CVAE _Lcvae_ consists of the reconstruction loss, the KL loss and the CTC loss. 

## **3. EXPERIMENTS** 

## **3.1. Datasets** 

Singing from a female singer is recorded in a professional studio, resulting in a 4.7 hours singing dataset with 100 songs. All the audios are recorded at 48kHz with 16-bit quantization, and we downsampled them to 24k in our experiments. The phoneme duration is manually labeled by professional annotators. To facilitate model training, audio is split into segments of about 5 seconds, resulting in a total of 2616 segments. Among them, 2496 segments are randomly selected for training, while 16 and 104 segments are for validation and test. 

## **3.2. Model Configuration** 

We train the following models for comparison. 

## _2.3.3. Frame Prior Network with F0 Predictor_ 

In the training process of the VITS model [1], the text encoder extracts phoneme-level text information, serving as the prior knowledge for the extraction of the latent variable _z_ . However, in the singing task, the variation of acoustic sequence in each phoneme is very rich, so it is not enough to represent the corresponding frame sequence only by using the mean and variance of phonemes. As a result, we find that there are many words with incorrect pronunciation in the audio synthesized by VITS. Therefore, one of the key improvements we propose is to add a frame prior network to the model. The frame prior network is composed of multiple layers of one-dimensional convolution. We found that simply increasing the number of layers of the flow model cannot have the same effect as adding this frame prior network module. Frame prior network performs post-processing on the frame-level sequence to obtain framelevel mean _µθ_ and variance _σθ_ . 

Since intonational rendering is vital in the naturalness of singing, we particularly introduce the F0 information to further guide the frame prior network, where F0 is obtained by an F0 predictor which consists of multiple FFT blocks during inference, and the LF0 loss is expressed as 





## _2.3.4. Flow_ 

VISinger follows the flow decoder in VITS [1]. Flow is composed of multiple affine coupling layers [23] to improve the flexibility of prior distribution. Flow can reversibly transform a normal distribution into a more general distribution, and the trained flow can realize the inverse transformation. During the training process, the latent variable _z_ is transformed to _f_ ( _z_ ) through flow. In the inference process, we reverse the direction of flow and convert the output of the frame prior network into the latent variable _z_ ˆ. 

## **2.4. Final Loss** 

With the above CVAE and adversarial training, we optimize our proposed model with the full objective: 





- **FastSpeech+Neural vocoder** : a typical two-stage singing synthesis system constructed by FastSpeech and neural vocoder where HiFiGAN and WaveRNN are compared. 

- **VITS** : the singing synthesis model constructed by the original VITS. 

- **VISinger** : the proposed system based on the VITS model, adopting all the contributions introduced in the paper. 

Because of the complicated F0 contour in the singing task, in [6], the residual link of F0 is added to make the decoder only need to predict the deviation on the note pitch. We refer to this idea to build the FastSpeech model and add the residual link from the note pitch embedding to the input of the decoder to adapt to the singing synthesis task. The dimensions of phoneme embedding, pitch embedding, and duration embedding are 256, 128, and 128, respectively. The rest of the hyperparameter settings are consistent with those in [9]. The generator version of the HiFiGAN vocoder we use is V1. The dimension of the GRU of WaveRNN is 512. 

In the proposed model, the embedding dimension of the input features is consistent with the baseline. The text encoder contains 6 FFT blocks, and the duration predictor consists of 3 one-dimensional convolutional networks. And note normalization is adopted in the duration predictor. The F0 predictor consists of 6 FFT blocks. The frame prior network is composed of 4 FFT blocks. The rest of the hyperparameter settings are consistent with those in VITS. 

FastSpeech is trained up to 400k steps on a 2080Ti GPU with batch size of 32. HiFiGAN and WaveRNN are trained up to 800k steps with batch size of 32 as well. We train VITS and VISinger on 4 2080Ti GPUs. The batch size of each GPU is 8, and the two models are trained up to 600k steps. We also fine-tune the neuralvocoders to 100k steps with the predicted outputs from the first stage model. 

## **3.3. Experimental Results** 

We performed a MOS test to evaluate the four systems. Specifically, we randomly selected 30 from 104 test segments for subjective listening and asked 10 listeners to assess the quality and naturalness. Objective metrics, including F0 mean absolute error (F0 MAE) and duration mean absolute error (Dur MAE), are also calculated. The F0 is extracted from the generated audio. The results are summarized in Table 1. 

Results in Table 1 show that VISinger has the best sound quality, F0 MAE and Dur MAE and its naturalness is comparative with 

**Table 1** . Experimental results in terms of subjective mean opinion score (MOS) and two objective metrics. 

|Model|Model Size (M)|Sound quality|Naturalness|F0 MAE|Dur MAE|
|---|---|---|---|---|---|
|FastSpeech+HiFiGAN|52.47|3.80 (_±_0.10)|3.73 (_±_0.12)|13.90|9.94|
|FastSpeech+HiFiGAN (Fine-tuned)|52.47|3.85 (_±_0.11)|3.75 (_±_0.13)|13.74|9.94|
|FastSpeech+WaveRNN|41.58|3.78 (_±_0.13)|3.74 (_±_0.12)|13.96|9.94|
|FastSpeech+WaveRNN (Fine-tuned)|41.58|3.82 (_±_0.16)|**3.79 (**_±_**0.13)**|13.89|9.94|
|VITS|27.41|3.41 (_±_0.15)|3.10 (_±_0.17)|15.34|6.55|
|VISinger (Proposed)|36.50|**3.93 (**_±_**0.12)**|3.76 (_±_0.10)|**13.69**|**4.73**|
|Recording|-|4.38 (_±_0.10)|4.32 (_±_0.12)|-|-|





**Fig. 2** . Spectrogram of a testing clip, generated by the ground truth, FastSpeech+WaveRNN, and VISinger. 

that of FastSpeech+WaveRNN. Another advantage of an end-to-end model is model size: VISinger is smaller than the two-stage FastSpeech+WaveRNN model. The oracle VITS does not perform well and our substantial improvements on it lead such an end-to-end approach to the top in singing performance. We further visualize the spectrum of testing clips and Figure 2 shows an example, where we can clearly see that the harmonic components in high frequency on the spectrum generated by VISinger is much clearer, which is close to the ground truth spectrum. By contrast, the harmonic components are not clear and more blurred in the high frequency area of the spectrum generated by FastSpeech+WaveRNN. According to the listeners, the singing generated by VISinger is more stable in intonation, without obvious pronunciation problems. However, the singing generated by VITS may have some intelligibility problems. 

## **3.4. Ablation study** 

We further conduct an ablation study to validate different contributions. We remove phoneme predictor, F0 predictor and frame prior network in turn and let the listeners assess the quality and naturalness. From Table 2, we can see that the MOS scores in quality and naturalness are both degraded with the removal of different components. To further show the contribution from the frame prior network, we simply double the layers of the flow model (from 4 to 8) in VITS. We find that this cannot lead to performance gain. Or we can conclude that the use of frame prior network is necessary. Note that the performance of VISinger is worse than VITS after deleting the F0 predictor and frame prior network. Because the ground truth duration used by LR may be biased during training, VISinger is less effective than VITS with Monotonic Alignment Search (MAS) [24] after deleting the frame prior network and F0 predictor. 

To study the role of the note normalization strategy, we count the phoneme-level duration difference between the predicted and the ground truth in the test set, and the duration deviation is shown in 

**Table 2** . Ablation study with MOS test. 

|Model|Sound quality|Naturalness|
|---|---|---|
|VITS (flow 4_→_8)|3.52 (_±_0.13)|3.19 (_±_0.14)|
|VISinger (Proposed)|**3.93 (**_±_**0.12)**|**3.76 (**_±_**0.10)**|
|- Phoneme Predictor|3.92 (_±_0.11)|3.69 (_±_0.12)|
|- F0 predictor|3.80 (_±_0.10)|3.58 (_±_0.13)|
|- Frame Prior Network|3.30 (_±_0.14)|2.78 (_±_0.12)|





**Fig. 3** . Duration deviation comparison for ablation study. 

Figure 3. In the figure, the horizontal axis represents the duration difference between the predicted and the ground truth, and the vertical axis indicates the frequency of the occurrence (density). Zero on the horizontal axis indicates that the prediction is absolutely accurate and smaller is better. We can see that, with the note normalization strategy, we have more correctly predicted duration values and the variance is not big. But without the note normalization strategy, we see more deviation in duration. Hence we can conclude that the note norm trick is quite effective. 

## **4. CONCLUSIONS** 

In this paper, we proposed VISinger, a complete end-to-end singing synthesis system, to migrate the mismatch problem in conventional two-stage systems. The proposed system is built upon VITS – the recently proposed end-to-end framework for speech generation. To let the framework work in singing voice generation, we proposed several contributions, including length regulator, frame prior network and modified duration predictor with note normalization. Experiments on a professional Mandarin singing corpus show that VISinger significantly outperforms the FastSpeech+Neural-Vocoder two-stage approach and the oracle VITS. In the future, we will continue to improve the end-to-end framework with the aim to close the performance gap between human singing and synthetic singing. We suggest the readers visit our demo page<sup>1</sup> . 

> 1 https://zhangyongmao.github.io/VISinger/ 

## **5. REFERENCES** 

- [1] Jaehyeon Kim, Jungil Kong, and Juhee Son, “Conditional variational autoencoder with adversarial learning for end-to-end text-to-speech,” in _Proceedings of the 38th International Conference on Machine Learning_ , 2021. 

- [2] Yi Ren, Xu Tan, Tao Qin, Jian Luan, Zhou Zhao, and Tie-Yan Liu, “Deepsinger: Singing voice synthesis with data mined from the web,” in _Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining_ , 2020. 

- [3] Liqiang Zhang, Chengzhu Yu, Heng Lu, Chao Weng, Chunlei Zhang, Yusong Wu, Xiang Xie, Zijin Li, and Dong Yu, “DurIAN-SC: Duration Informed Attention Network Based Singing Voice Conversion System,” in _Proc. Interspeech_ , 2020. 

- [4] Merlijn Blaauw and Jordi Bonada, “Sequence-to-sequence singing synthesis using the feed-forward transformer,” in _2020 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)_ , 2020. 

- [5] Yukiya Hono, Shumma Murata, Kazuhiro Nakamura, Kei Hashimoto, Keiichiro Oura, Yoshihiko Nankaku, and Keiichi Tokuda, “Recent development of the dnn-based singing voice synthesis system—sinsy,” in _Proceedings, APSIPA Annual Summit and Conference_ , 2018. 

- [6] Peiling Lu, Jie Wu, Jian Luan, Xu Tan, and Li Zhou, “XiaoiceSing: A High-Quality and Integrated Singing Voice Synthesis System,” in _Proc. Interspeech_ , 2020. 

- [7] Juntae Kim, Heejin Choi, Jinuk Park, Minsoo Hahn, Sangjin Kim, and Jong-Jin Kim, “Korean singing voice synthesis system based on an lstm recurrent neural network,” in _Proc. Interspeech_ , 2018. 

- [8] Masanori Morise, Fumiya Yokomori, and Kenji Ozawa, “World: a vocoder-based high-quality speech synthesis system for real-time applications,” _IEICE TRANSACTIONS on Information and Systems_ , vol. 99, no. 7, 2016. 

- [9] Yi Ren, Yangjun Ruan, Xu Tan, Tao Qin, Sheng Zhao, Zhou Zhao, and Tie-Yan Liu, “Fastspeech: Fast, robust and controllable text to speech,” in _Advances in Neural Information Processing Systems_ , 2019. 

- [10] Nal Kalchbrenner, Erich Elsen, Karen Simonyan, Seb Noury, Norman Casagrande, Edward Lockhart, Florian Stimberg, Aaron Oord, Sander Dieleman, and Koray Kavukcuoglu, “Efficient neural audio synthesis,” in _International Conference on Machine Learning_ , 2018. 

      - “Bytesing: A chinese singing voice synthesis system using duration allocated encoder-decoder acoustic models and wavernn vocoders,” in _2021 12th International Symposium on Chinese Spoken Language Processing (ISCSLP)_ , 2021. 

   - [15] Yukiya Hono, Kei Hashimoto, Keiichiro Oura, Yoshihiko Nankaku, and Keiichi Tokuda, “Singing voice synthesis based on generative adversarial networks,” in _2019 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)_ , 2019. 

   - [16] Yi Ren, Chenxu Hu, Xu Tan, Tao Qin, Sheng Zhao, Zhou Zhao, and Tie-Yan Liu, “Fastspeech 2: Fast and high-quality end-toend text to speech,” in _International Conference on Learning Representations_ , 2020. 

   - [17] Jeff Donahue, Sander Dieleman, Mikołaj Bi´nkowski, Erich Elsen, and Karen Simonyan, “End-to-end adversarial text-tospeech,” _In International Conference on Learning Representations_ , 2021. 

   - [18] Jian Cong, Shan Yang, Lei Xie, and Dan Su, “Glow-wavegan: Learning speech representations from gan-based variational auto-encoder for high fidelity flow-based speech synthesis,” in _Proc. Interspeech_ , 2021. 

   - [19] Diederik P Kingma and Max Welling, “Auto-encoding variational bayes,” in _International Conference on Learning Representations_ , 2014. 

   - [20] F. Gomez A. Graves, S. Fernandez and J. Schmidhuber, “Connectionist temporal classification: labelling unsegmented sequence data with recurrent neural networks,” in _Proceedings of the 23rd international conference on Machine learning 2006_ . 

   - [21] Aaron van den Oord, Sander Dieleman, Heiga Zen, Karen Simonyan, Oriol Vinyals, Alex Graves, Nal Kalchbrenner, Andrew Senior, and Koray Kavukcuoglu, “Wavenet: A generative model for raw audio,” _SSW, 125_ , 2016. 

   - [22] M. M. Association, “Midi manufacturers association,” _https://www.midi.org._ 

   - [23] Laurent Dinh, Jascha Sohl-Dickstein, and Samy Bengio, “Density estimation using real nvp,” in _International Conference on Learning Representations_ , 2017. 

   - [24] Jaehyeon Kim, Sungwon Kim, Jungil Kong, and Sungroh Yoon, “Glow-tts: A generative flow for text-to-speech via monotonic alignment search,” in _Advances in Neural Information Processing Systems_ , 2020, vol. 33. 

- [11] Jungil Kong, Jaehyeon Kim, and Jaekyoung Bae, “Hifi-gan: Generative adversarial networks for efficient and high fidelity speech synthesis,” in _Advances in Neural Information Processing Systems_ , 2020, vol. 33. 

- [12] Jiawei Chen, Xu Tan, Jian Luan, Tao Qin, and Tie-Yan Liu, “Hifisinger: Towards high-fidelity neural singing voice synthesis,” _arXiv preprint arXiv:2009.01776_ , 2020. 

- [13] Gyeong-Hoon Lee, Tae-Woo Kim, Hanbin Bae, Min-Ji Lee, Young-Ik Kim, and Hoon-Young Cho, “N-singer: A nonautoregressive korean singing voice synthesis system for pronunciation enhancement,” in _Proc. Interspeech_ , 2021. 

- [14] Yu Gu, Xiang Yin, Yonghui Rao, Yuan Wan, Benlai Tang, Yang Zhang, Jitong Chen, Yuxuan Wang, and Zejun Ma,
