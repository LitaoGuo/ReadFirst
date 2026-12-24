#!/usr/bin/env bash
# Report what each benchmark needs and where this clone expects it.
# Each dataset comes from its authors' release, linked below.
set -euo pipefail
cd "$(dirname "$0")/.."

cat <<'NOTE'
Place each benchmark under data/ as follows.

  data/EgoLife/          A1_JAKE ... A6_SHURE videos, EgoLifeCap, EgoLifeQA
                         https://huggingface.co/datasets/lmms-lab/EgoLife
  data/Ego-R1-Bench/     the Ego-R1 questions; the videos are EgoLife's
                         https://github.com/egolife-ai/Ego-R1
  data/Video-MME/        videos_official/data, videomme/*.parquet
                         https://github.com/MME-Benchmarks/Video-MME
  data/HippoVlog/        videos, questions.jsonl
                         https://github.com/lin-yuhan/HippoMM
  data/LVBench/          videos, data/*.parquet
                         https://github.com/THUDM/LVBench

Speech is read from one SRT file per video, named by video id:

  EgoLife, Ego-R1   data/EgoLife/EgoLifeCap/Transcript/, released with EgoLife
  Video-MME         data/Video-MME/subtitle_official_plus_stepfun_sync_chunked/
  HippoVlog         data/HippoVlog/transcripts/moss__mtd-0.9b__diarized/
  LVBench           data/LVBench/transcripts/moss__mtd-0.9b__diarized/

The paper's transcripts are Video-MME's official subtitles, with StepFun
StepAudio 2.5 ASR for the videos released without them, and MOSS Transcribe
Diarize (https://arxiv.org/abs/2601.01554) for HippoVlog and LVBench. Any
diarized ASR that writes these files works; subtitle_dir in
config/benchmarks.json names the folder each benchmark reads.

config/subsets/ carries the frozen question ids for all five suites, 4,194
questions in total.
NOTE
