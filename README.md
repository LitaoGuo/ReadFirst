<h1 align="center">Readfirst: Reframing Long-Video Question Answering around Textual Evidence</h1>

<p align="center">
  Litao Guo · Xinli Xu · Jiawei Feng · Jiantao Lin · Harold Haodong Chen · Zixin Zhang · Man Chen · Ying-Cong Chen
</p>

<p align="center">
  <a href="https://arxiv.org/search/?query=Reframing+Long-Video+Question+Answering+around+Textual+Evidence&amp;searchtype=title"><img src="https://img.shields.io/badge/arXiv-Search-B31B1B?logo=arxiv&amp;logoColor=white" alt="Search arXiv by title"></a>
  <a href="https://huggingface.co/papers?q=Reframing+Long-Video+Question+Answering+around+Textual+Evidence"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-Search-FFD21E" alt="Search Hugging Face Papers"></a>
  <a href="https://github.com/LitaoGuo/ReadFirst"><img src="https://img.shields.io/badge/GitHub-Code-181717?logo=github&amp;logoColor=white" alt="GitHub code"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-3DA639" alt="MIT license"></a>
</p>

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a><br>
  <a href="#introduction">Introduction</a> · <a href="#results">Results</a> · <a href="#quick-start">Quick start</a> · <a href="#resources">Resources</a>
</p>

[![ReadFirst](assets/framework.png)](assets/framework.png)

## Introduction

**ReadFirst** organizes long-video question answering around textual evidence.
It turns speech, visual events and on-screen text into a shared record before
any questions arrive. At query time the model connects clues in the transcript
or the retrieved records. If the text leaves the answer unresolved, the model
checks relevant video segments and combines what it sees with what it read.

With GPT-5, ReadFirst achieves **74.1% mean accuracy** across five benchmarks.
On average, **93.7% of questions** are answered from text without inspecting
frames at query time. That text can include descriptions generated from frames
offline.

The reader first checks whether it can answer from the full transcript. If that
track is unavailable, too long or inconclusive, the reader retrieves text across
time scales. Two answers derived from the same records are compared. Disagreement
triggers visual inspection. If uncertainty remains, the model can inspect a new
moment, zoom in or read more surrounding dialogue.

### How much do sampled frames add?

In each duration
group, MiniMax-M3 answers the same questions with the original text, 16
uniformly sampled frames, or both. The change in accuracy from adding frames
to text falls from **+14.6 to −13.7 percentage points** on Video-MME and
from **+6.2 to −5.8** on HippoVlog. The groups contain different videos and
questions.

<p align="center">
  <img src="assets/accuracy_vs_duration.png" width="100%" alt="Figure 1. Accuracy by duration and input modality on Video-MME and HippoVlog">
</p>

**How clues connect across time.** In the first example, an earlier conversation
places the game on the following day. A later report identifies the loss.
In the second, the narration links eight scenarios to the yellow face before
the tutorial moves on to corners. In both cases MiniMax-M3 answers correctly
from the original subtitles and switches to an incorrect option when frames
are added. The right panels show two of the 16 frames in each joint input.

<p align="center">
  <img src="assets/qualitative_examples.png" width="100%" alt="Figure 2. The model changes Day 3 to Day 5 and the yellow face to the corners when given frames alongside subtitles">
</p>

## Results

We compare ReadFirst against fifteen strong published systems spanning direct
frame access, retrieval augmentation and multimodal memory. Average is the mean
over the five benchmarks, and **bold** marks the best per column.

| System | EgoLife | Video-MME (L) | Ego-R1 | HippoVlog | LVBench | Average |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| ***Video LLMs (direct)*** | | | | | | |
| Qwen3-VL-8B | 38.6 | 61.0 | 35.7 | 74.4 | 48.3 | 51.6 |
| Gemini 2.5 Pro | 46.4 | 55.7 | 46.7 | 72.0 | 57.0 | 55.6 |
| GPT-5 | 48.6 | 74.3 | 46.3 | 75.7 | 60.4 | 61.1 |
| VideoChat-Flash | 34.2 | 44.1 | 42.7 | 58.0 | 33.2 | 42.4 |
| Time-R1 | 48.8 | 37.6 | 48.0 | 54.6 | 31.1 | 44.0 |
| Video-RTS | 48.2 | 47.9 | 47.4 | 59.0 | 39.8 | 48.6 |
| ***Retrieval-augmented*** | | | | | | |
| LightRAG | 48.8 | 46.6 | 52.3 | 47.4 | 30.4 | 45.1 |
| HippoRAG | 59.6 | 52.1 | 56.0 | 63.2 | 54.0 | 57.0 |
| Video-RAG | 55.4 | 55.4 | 49.7 | 65.1 | 33.1 | 51.7 |
| EgoRAG | 52.0 | 41.1 | 49.0 | 57.5 | 32.2 | 46.4 |
| ***Memory & agent systems*** | | | | | | |
| Ego-R1 | 53.0 | 42.7 | 52.0 | 58.8 | 34.1 | 48.1 |
| HippoMM | 54.6 | 41.6 | 53.0 | 71.9 | 38.2 | 51.8 |
| M3-Agent | 53.5 | 55.3 | 52.0 | 65.5 | 49.3 | 55.1 |
| WorldMM-8B | 56.4 | 66.0 | 52.0 | 69.7 | 55.4 | 59.9 |
| WorldMM-GPT | 65.6 | 76.6 | 65.3 | 78.3 | 61.9 | 69.5 |
| ***Ours (text-first)*** | | | | | | |
| ReadFirst (MiniMax-M3) | 55.6 | 73.4 | 69.0 | 80.0 | 62.8 | 68.2 |
| **ReadFirst (GPT-5)** | **67.4** | **79.9** | **72.7** | **81.1** | **69.6** | **74.1** |

Baseline numbers are those reported by WorldMM. HippoVlog is evaluated on 960 of
its 1,000 questions, since one of its 25 videos has been withdrawn from its public
source; the other four benchmarks use identical question sets.

<details>
<summary>Reading and full-system accuracy by benchmark</summary>


Read is the reader's answer before any visual stage, Full is the deployed system
with gated escalation, and Resolved is the share of questions answered without
query-time visual inspection. Reading alone already clears the strongest multimodal
baseline with GPT-5, and both models resolve most questions without any visual
stage.

| Dataset | Read | Full | Resolved | Read | Full | Resolved |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| | **GPT-5** | | | **MiniMax-M3** | | |
| EgoLife | 64.40 | 67.40 | 90.0% | 53.20 | 55.60 | 70.2% |
| Video-MME (L) | 79.44 | 79.89 | 96.9% | 72.89 | 73.44 | 93.6% |
| Ego-R1 | 71.67 | 72.67 | 91.7% | 66.67 | 69.00 | 81.3% |
| HippoVlog | 80.31 | 81.15 | 96.5% | 78.44 | 80.00 | 93.2% |
| LVBench | 68.58 | 69.62 | 93.5% | 61.54 | 62.84 | 84.3% |
| **Average** | **72.88** | **74.15** | **93.7%** | **66.55** | **68.18** | **84.5%** |

</details>

### What visual inspection adds

With GPT-5, mean accuracy rises from **72.88%** after reading to **73.86%**
after Stage 2 and **74.15%** after Stage 3. On the 237 questions routed to
visual inspection, accuracy rises from **34.2%** to **51.1%** and then
**53.6%**. These stages add observations and reconsider the answer, so the
gain includes both effects.

<details>
<summary>Component ablations and reading rounds</summary>


Ablations run with GPT-5 on EgoLife's 500 frozen questions.

**Component ablation.** Starting from the raw transcript in a single call, each
component is added in turn; accuracy climbs at every rung.

| Configuration | Accuracy |
|:---|:---:|
| Transcript in context | 52.4 |
| + multi-scale memory | 57.4 (+5.0) |
| + distilled captions | 64.4 (+7.0) |
| + gated escalation | **67.4** (+3.0) |

**Escalation trigger.** A confidence-based gate escalates when the model reports
low certainty; the second-opinion gate escalates when two derivations disagree.
The second opinion answers more accurately while firing less often.

| Trigger | Accuracy | Fire rate |
|:---|:---:|:---:|
| Confidence | 64.6 | 12.8% |
| Second opinion | **67.4** (+2.8) | 10.0% |

<p align="center">
  <img src="assets/rounds_budget.png" width="55%" alt="Reading-loop budget">
</p>

**Reading-loop budget.** Accuracy climbs steeply up to the deployed five rounds,
+8.4 points from one round to five, and barely beyond, +1.2 across seven and ten,
while the retrieval spent per question keeps growing; five rounds balances
accuracy against cost.

</details>

## Quick start

Use Python 3.10 or newer and FFmpeg. The setup script creates a virtual
environment and a local `.env`. The preprocessing script prints the dataset
sources and paths. Download the benchmark files and place them there.

```sh
git clone https://github.com/LitaoGuo/ReadFirst.git
cd ReadFirst
bash scripts/1_setup.sh
source .venv/bin/activate
bash scripts/2_preprocess.sh
```

Set `MINIMAX_API_KEY` for offline caption generation. For GPT-5 inference,
also set `GPT_API_KEY`. Keep `.env` local. The example below builds the
EgoLife memory once, checks the evaluation plan, then answers the questions.
Building memory and running inference use paid model calls. Use
`DRY_RUN=1` with the build script to preview its commands.

```sh
bash scripts/3_build_memory.sh egolife
LLM_BACKEND=gpt bash scripts/4_eval.sh egolife --plan-only
LLM_BACKEND=gpt bash scripts/4_eval.sh egolife
```

The other benchmark names are `videomme_long`, `ego_r1`, `hippovlog` and
`lvbench`. Set `LLM_BACKEND=minimax` for MiniMax-M3. Evaluation accepts
`--qid ID`, `--sample-size N`, `--workers N` and `--resume`. Keep the same
configuration when resuming.

### Video-MME Long with offline captions

The paper used caption-enriched memory. The default Video-MME configuration
builds the text bank from subtitles only. For the captioned setting, supply
one SRT per Long video. The builder processes every SRT in the configured
directory. Check the paths first.

```sh
CONFIG=config/videomme_long_captioned.json DRY_RUN=1 bash scripts/3_build_memory.sh videomme_long
```

Use the same configuration for both steps.

```sh
(
  set -e
  export CONFIG=config/videomme_long_captioned.json
  bash scripts/3_build_memory.sh videomme_long
  LLM_BACKEND=gpt bash scripts/4_eval.sh videomme_long
)
```

## Resources

- [Benchmark configurations](config/) and [4,194 question IDs](config/subsets/)
- [MIT license](LICENSE)

The arXiv and Hugging Face badges search for the paper by title.

## Acknowledgments

The egocentric memories build on captions released with
[EgoLife](https://github.com/EvolvingLMMs-Lab/EgoLife). We evaluate against
[WorldMM](https://github.com/wgcyeo/WorldMM), whose released code and prebuilt
memory made a controlled cost comparison possible. Benchmarks come from EgoLife,
[Video-MME](https://github.com/MME-Benchmarks/Video-MME), Ego-R1, HippoVlog and
[LVBench](https://github.com/THUDM/LVBench). We thank their authors for
open-sourcing their work.
