#!/usr/bin/env bash
# Build the multi-scale textual memory for one benchmark. This is the
# expensive half of the system and runs once per video. Every path is read
# from the benchmark's block in config/benchmarks.json, so the memory lands
# where 4_eval.sh reads it. DRY_RUN=1 prints the builder commands without
# running them.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
CONFIG=${CONFIG:-config/benchmarks.json}
DATASET=${1:-}
if [ -z "$DATASET" ]; then
  echo "usage: $0 <egolife|videomme_long|ego_r1|hippovlog|lvbench> [--workers N]"
  exit 1
fi
shift || true

# setting KEY: this benchmark's memory_builder value for KEY, empty if unset
setting() {
  "$PY" -c 'import json, sys
spec = json.load(open(sys.argv[1]))["datasets"].get(sys.argv[2])
if spec is None:
    sys.exit("unknown dataset: " + sys.argv[2])
print(spec["memory_builder"].get(sys.argv[3]) or "")' "$CONFIG" "$DATASET" "$1"
}

run() {
  echo "+ $*"
  if [ -z "${DRY_RUN:-}" ]; then
    "$@"
  fi
}

# build MANIFEST COMMAND...: run a builder, and since builders resume, run
# it again while its manifest still counts missing items, three passes at most
build() {
  local manifest=$1 missing=0 pass
  shift
  for pass in 1 2 3; do
    run "$@"
    if [ -n "${DRY_RUN:-}" ]; then
      return 0
    fi
    missing=$("$PY" -c 'import json, sys
summary = json.load(open(sys.argv[1])).get("summary") or {}
print(sum(v for k, v in summary.items() if k.startswith("missing") and isinstance(v, int)))' "$manifest")
    if [ "$missing" = 0 ]; then
      return 0
    fi
    echo "$missing items still missing after pass $pass; running again to fill them"
  done
  echo "$missing items still missing after three passes; rerun this script to try again" >&2
  return 1
}

kind=$(setting builder_kind)
case "$kind" in
  ego_srt)
    # One memory per EgoLife wearer, shared by every benchmark posed over
    # the footage. A benchmark fixed to one wearer builds only that one.
    wearers=()
    subject=$(setting subject)
    if [ -n "$subject" ]; then
      wearers=(--subject "$subject")
    fi
    fine=$(setting ego_fine_memory_dir)
    hierarchy=$(setting ego_multiscale_memory_dir)
    semantic=$(setting semantic_memory_dir)
    build "${fine}_manifest.json" "$PY" scripts/build_ego_fine_captions.py \
        --caption-root "$(setting caption_root)" \
        --media-root "$(setting media_root)" \
        --output-dir "$fine" --manifest "${fine}_manifest.json" \
        ${wearers[@]+"${wearers[@]}"} "$@"
    build "${hierarchy}_manifest.json" "$PY" scripts/build_ego_multiscale_summaries.py \
        --input-dir "$fine" \
        --output-dir "$hierarchy" --manifest "${hierarchy}_manifest.json" \
        ${wearers[@]+"${wearers[@]}"} "$@"
    run "$PY" scripts/build_semantic_memory.py \
        --caption-root "$(setting caption_root)" \
        --media-root "$(setting media_root)" \
        --output-dir "$semantic" \
        ${wearers[@]+"${wearers[@]}"} "$@"
    ;;
  hour_video_srt)
    fine=$(setting visual_memory_dir)
    hierarchy=$(setting multiscale_memory_dir)
    if [ -z "$fine" ]; then
      echo "$DATASET compiles its memory from the subtitle track at evaluation."
      exit 0
    fi
    build "${fine}_manifest.json" "$PY" scripts/build_fine_captions.py \
        --video-root "$(setting media_root)" \
        --subtitle-dir "$(setting subtitle_dir)" \
        --output-dir "$fine" --manifest "${fine}_manifest.json" "$@"
    build "${hierarchy}_manifest.json" "$PY" scripts/build_multiscale_summaries.py \
        --input-dir "$fine" \
        --output-dir "$hierarchy" --manifest "${hierarchy}_manifest.json" "$@"
    ;;
  *)
    echo "unsupported builder_kind for $DATASET: $kind" >&2
    exit 1
    ;;
esac
if [ -z "${DRY_RUN:-}" ]; then
  echo "Memory for $DATASET is in place."
fi
