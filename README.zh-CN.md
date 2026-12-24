<h1 align="center">ReadFirst：以文本证据为中心重新思考长视频问答</h1>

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
  <a href="README.md">English</a> · <b>简体中文</b><br>
  <a href="#简介">简介</a> · <a href="#实验结果">实验结果</a> · <a href="#快速开始">快速开始</a> · <a href="#资源">资源</a>
</p>

[![ReadFirst](assets/framework.png)](assets/framework.png)

## 简介

长视频里，回答一道题所需的线索可能相隔十几分钟。**ReadFirst** 先把语音、画面事件和屏幕文字整理成多尺度文本记忆，让模型在回答问题时串联这些线索。使用 GPT-5 时，五个基准的平均准确率为 **74.1%**，平均 **93.7%** 的问题在查询阶段只读文本即可完成。这里的文本也包括离线生成的画面描述。

如果完整转录能够放入上下文，模型先通读并检查答案。转录缺失、过长或证据不足时，模型跨时间尺度检索文本。基于同一份证据的两次推理若得出不同答案，模型会查看相关片段。若仍有分歧，模型可以改查其他时段、放大画面或补读前后对话。

### 加入采样帧后，答案如何变化？

我们在每个时长组内用 MiniMax-M3 回答相同的问题，分别提供原始语言轨、均匀采样的 16 帧，以及两者的组合。在 Video-MME 上，加入画面带来的准确率变化从最短组的 **+14.6** 个百分点变为最长组的 **−13.7** 个百分点。在 HippoVlog 上，这一变化为 **+6.2** 到 **−5.8** 个百分点。各时长组包含不同的视频和问题。

![不同时长组的模态对照](assets/accuracy_vs_duration.png)

篮球比赛的日期需要结合较早的对话和后来的赛果推断。魔方教程则需要把讲解中的情形数量与步骤切换联系起来。两道题中，模型仅凭原始字幕都答对了，加入帧后均改选了错误选项。图右侧各展示了实际输入的 16 帧中的两帧。

![篮球比赛和魔方教程示例](assets/qualitative_examples.png)

## 实验结果

准确率以百分比计，平均值为五个基准的算术平均。完整对比和消融实验见[英文版](README.md#results)。

| 系统 | EgoLife | Video-MME (L) | Ego-R1 | HippoVlog | LVBench | 平均 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| WorldMM-GPT | 65.6 | 76.6 | 65.3 | 78.3 | 61.9 | 69.5 |
| ReadFirst (MiniMax-M3) | 55.6 | 73.4 | 69.0 | 80.0 | 62.8 | 68.2 |
| **ReadFirst (GPT-5)** | **67.4** | **79.9** | **72.7** | **81.1** | **69.6** | **74.1** |

在 GPT-5 配置下，阅读阶段的平均准确率为 72.88%，加入第二阶段后为 73.86%，加入第三阶段后为 74.15%。在需要查看画面的 237 道题上，三个阶段的准确率依次为 34.2%、51.1% 和 53.6%。这些阶段同时增加了视觉证据和重新推理的机会。

## 快速开始

准备 Python 3.10 或更高版本和 FFmpeg。安装脚本会创建虚拟环境和本地 `.env` 文件。预处理脚本打印数据来源及存放目录，请按提示准备数据。

```sh
git clone https://github.com/LitaoGuo/ReadFirst.git
cd ReadFirst
bash scripts/1_setup.sh
source .venv/bin/activate
bash scripts/2_preprocess.sh
```

在 `.env` 中设置 `MINIMAX_API_KEY` 以生成离线记忆。如使用 GPT-5 推理，还需设置 `GPT_API_KEY`。构建记忆和实际推理会产生模型调用费用。构建时可设 `DRY_RUN=1` 预览命令，评测时可用 `--plan-only` 检查配置。

```sh
bash scripts/3_build_memory.sh egolife
LLM_BACKEND=gpt bash scripts/4_eval.sh egolife --plan-only
LLM_BACKEND=gpt bash scripts/4_eval.sh egolife
```

其他数据集名称为 `videomme_long`、`ego_r1`、`hippovlog` 和 `lvbench`。设置 `LLM_BACKEND=minimax` 可使用 MiniMax-M3 推理。评测支持 `--qid ID`、`--sample-size N`、`--workers N` 和 `--resume`。

### Video-MME Long 的离线画面描述

论文使用包含画面描述的记忆，仓库默认配置仅以字幕构建文本库。使用论文对应的记忆构建方式时，请为每个 Long 视频准备一个 SRT 文件。构建脚本会处理配置目录中的全部 SRT 文件，先核对路径。

```sh
CONFIG=config/videomme_long_captioned.json DRY_RUN=1 bash scripts/3_build_memory.sh videomme_long
```

确认路径后，使用同一份配置构建记忆和评测。

```sh
(
  set -e
  export CONFIG=config/videomme_long_captioned.json
  bash scripts/3_build_memory.sh videomme_long
  LLM_BACKEND=gpt bash scripts/4_eval.sh videomme_long
)
```

## 资源

- [基准配置](config/)和 [4,194 道评测题的编号](config/subsets/)
- [MIT 许可证](LICENSE)

顶部的 arXiv 和 Hugging Face 徽章按论文标题检索。
