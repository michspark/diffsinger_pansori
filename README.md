# DiffSinger Pansori — singing-voice synthesis for Korean 판소리

A singing-voice synthesis system for **pansori (판소리)**, the Korean traditional narrative
song. It turns Hangul lyrics and a melody into a pansori voice: rough, strained timbre, long
sustained tones, and *sigimsae* (시김새) ornamentation.

**▶ Online demo: [pansori-demo.tail8e9f42.ts.net](https://pansori-demo.tail8e9f42.ts.net)**.
Type lyrics, pick a mode (계면조 / 우조) and a singer, and hear the phrase. The demo runs on
one lab GPU and may be offline outside the review period.

## What is in this repository

| Part | Path | What it does |
|---|---|---|
| **Pansori voice model** | [`pansori/`](pansori/README.md) | Corpus pipeline (segmentation, Whisper transcription, forced alignment, note slicing), training and inference wrappers, evaluation |
| **L2M: lyrics → melody** | [`pansori/l2m/`](pansori/l2m/README.md) | Mode-aware lyrics-to-MIDI: beat-grid / REMI-style tokens, a lyrics-to-melody transformer, n-gram and LLM baselines, evaluation, DiffSinger synthesis |
| Synthesis engine | `basics/`, `modules/`, `training/`, `inference/`, `scripts/` … | DiffSinger acoustic + variance models (44.1 kHz, reflow sampler) |
| Configs | `configs/pansori/`, `configs/exp/` | Generated base layers + hand-written experiment files |
| Dictionary | `dictionaries/korean-coda.txt` | Korean Coda-34 phoneme dictionary |

```
판소리 사설 (lyrics) ──► L2M ──► score (syllable · pitch · duration)
                                   │
                                   ▼
                     variance model (phoneme durations, f0)
                                   ▼
                     acoustic model (mel) ──► vocoder ──► pansori voice
```

## Corpus

394 pansori recordings → **26,955 utterances / 28.9 h**, 23 singers. The corpus itself is
not in this repository.

## Quick start: lyrics → pansori voice

Generation needs about 1 GB of trained files that are not in git: the DiffSinger checkpoints,
the vocoder and the L2M model. On the machine that trained them, pack them into one tar:

```sh
cd pansori/l2m && python -m tools.l2mtx bundle --out l2m_compose.tar
```

On a new machine:

```sh
git clone https://github.com/michspark/diffsinger_pansori DiffSinger
cd DiffSinger/pansori/l2m
# environment (uv, Python 3.10, CUDA 12.4): see the header of pansori/l2m/requirements.txt
python -m tools.l2mtx unbundle l2m_compose.tar        # checkpoints/ + L2M model in place
python -m tools.l2mtx speakers                        # 22 singers
python -m tools.l2mtx compose --lyrics "춘향이가 그네를 뛰는디" --spk 김소희 --n 2
```

The output goes to `$L2M_DATA/l2mtx_v1/07_compose/<name>/` and holds:
- a score (`.txt`)
- the voice (`.wav`, 44.1 kHz)
- `compose.json`

`L2M_DATA` defaults to `~/Desktop/Pansori_Data/l2m`. All paths are variables; see
[`pansori/l2m/README.md`](pansori/l2m/README.md). A GPU is required. A short phrase takes
about 20 s.

You can also skip the melody model and sing a hand-written score. Write one line per note:
syllable, pitch, seconds. `-` continues the previous syllable and `_` is a rest.

```
_   rest  0.30
춘  A4    0.45
향  G4    0.40
-   F4    0.55
```

```sh
conda activate dsp && export PYTHONPATH=. PYTHONNOUSERSITE=1
bash pansori/examples/run_examples.sh        # synthesise the example scores
```

To retrain or rebuild tokens you also need the raw corpus: `$PANSORI_DATA` and
`pansori/data/full/`.

- Full runbook (preprocessing, training, checkpoint selection, inference, evaluation):
  [`pansori/README.md`](pansori/README.md)
- How L2M generates melodies, its experiments and path variables:
  [`pansori/l2m/README.md`](pansori/l2m/README.md). The snapshot's source commit is in
  [`pansori/l2m/VERSION`](pansori/l2m/VERSION).
- Traps and fixes: [`pansori/docs/GOTCHAS.md`](pansori/docs/GOTCHAS.md)

## License

Apache License 2.0, see [`LICENSE`](LICENSE). The synthesis engine is based on
[openvpi/DiffSinger](https://github.com/openvpi/DiffSinger) (Apache-2.0), which implements
*DiffSinger: Singing Voice Synthesis via Shallow Diffusion Mechanism*
([arXiv:2105.02446](https://arxiv.org/abs/2105.02446)).
