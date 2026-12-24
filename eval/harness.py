#!/usr/bin/env python3
"""Load benchmark questions, schedule evaluation and write resumable results."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import threading
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

from readfirst.data.options import (  # noqa: E402
    egor1_options,
    parse_lvbench_question_options,
)
from readfirst.data.media import MediaResolver, option_map  # noqa: E402
from readfirst.llm import (  # noqa: E402
    chat_text,
    chat_vision,
    has_api_key,
    missing_api_key_message,
    model_name,
    normalize_backend,
)
from readfirst.types import norm_answer  # noqa: E402
from readfirst.reader.opaque_toolkit import CORE_POLICY, CORE_POLICY_HASH, run_opaque_toolkit  # noqa: E402
from readfirst.memory.bank import (  # noqa: E402
    BUILDER_POLICY,
    BUILDER_POLICY_HASH,
    BankMemoryFactory,
)


RUNTIME_METHOD = "ReadFirst reader"
RUNTIME_VERSION = "0.1.0"
RUNTIME_FIELD_PREFIX = "w2"
RUNTIME_RESULT_STATUS = "release"
RUNTIME_TOOLKIT_PROTOCOL = "w2-common-memory-toolkit-v1"
RUNTIME_FACTORY = BankMemoryFactory
RUNTIME_RUN_CORE = run_opaque_toolkit


ROOT = Path(__file__).resolve().parents[1]
if load_dotenv is not None:
    load_dotenv(ROOT / ".env", override=False)
    load_dotenv(ROOT / ".env.example", override=False)


def read_qids(path: str) -> list[str]:
    return [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _egolife_rows(spec: dict[str, Any]) -> list[dict[str, Any]]:
    payload = json.loads(Path(spec["qa_file"]).read_text(encoding="utf-8"))
    rows = payload if isinstance(payload, list) else payload.get("results") or []
    return [
        {
            "qid": str(row.get("ID") or ""),
            "identity": "A1_JAKE",
            "query_time": dict(row.get("query_time") or {}),
            "question": str(row.get("question") or ""),
            "options": option_map(row),
            "answer": norm_answer(row.get("answer")),
        }
        for row in rows
    ]


def _videomme_rows(spec: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for source in pd.read_parquet(spec["qa_file"]).to_dict("records"):
        normalized = dict(source)
        raw_options = normalized.get("options")
        if hasattr(raw_options, "tolist"):
            normalized["options"] = raw_options.tolist()
        rows.append(
            {
                "qid": str(source.get("question_id") or ""),
                "videoID": str(source.get("videoID") or ""),
                "question": str(source.get("question") or ""),
                "options": option_map(normalized),
                "answer": norm_answer(source.get("answer")),
            }
        )
    return rows


def _egor1_rows(spec: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    root = Path(spec["qa_root"])
    for split in ("manual-benchmark", "gemini-benchmark"):
        for path in sorted((root / split).glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            for index, source in enumerate(payload):
                identity = str(source.get("identity") or path.stem)
                rows.append(
                    {
                        "qid": f"ego_r1:{split}:{identity}:{source.get('ID', index)}",
                        "identity": identity,
                        "query_time": dict(source.get("query_time") or {}),
                        "question": str(source.get("question") or ""),
                        "options": egor1_options(source),
                        "answer": norm_answer(source.get("answer")),
                    }
                )
    return rows


def _hippo_rows(spec: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for index, line in enumerate(Path(spec["qa_file"]).read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        source = json.loads(line)
        rows.append(
            {
                "qid": f"hippovlog:{index:04d}",
                "videoID": str(source.get("video_id") or ""),
                "question": str(source.get("question_text") or ""),
                "options": option_map(source),
                "answer": norm_answer(source.get("correct_answer")),
            }
        )
    return rows


def _lvbench_rows(spec: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for source in pd.read_parquet(spec["qa_file"]).to_dict("records"):
        question, options = parse_lvbench_question_options(source.get("question") or "")
        rows.append(
            {
                "qid": f"lvbench:{source.get('uid') or ''}",
                "videoID": str(
                    source.get("key") or Path(str(source.get("video_path") or "")).stem
                ),
                "question": question,
                "options": options,
                "answer": norm_answer(source.get("answer")),
            }
        )
    return rows


def official_rows(dataset: str, spec: dict[str, Any]) -> list[dict[str, Any]]:
    loaders = {
        "egolife": _egolife_rows,
        "videomme_long": _videomme_rows,
        "ego_r1": _egor1_rows,
        "hippovlog": _hippo_rows,
        "lvbench": _lvbench_rows,
    }
    source = loaders[dataset](spec)
    by_qid = {str(row["qid"]): row for row in source if row.get("qid")}
    qids = read_qids(spec["qids"])
    missing = [qid for qid in qids if qid not in by_qid]
    if missing:
        raise ValueError(f"official {dataset} source is missing {len(missing)} qids: {missing[:5]}")
    rows = [by_qid[qid] for qid in qids]
    malformed = [row["qid"] for row in rows if set(option_map(row)) != set("ABCD")]
    if malformed:
        raise ValueError(f"official {dataset} source has malformed choices: {malformed[:5]}")
    return rows


def _builder_row(dataset: str, row: dict[str, Any]) -> dict[str, Any]:
    if dataset in {"egolife", "ego_r1"}:
        return {
            "identity": str(row.get("identity") or ""),
            "query_time": dict(row.get("query_time") or {}),
        }
    return {"videoID": str(row.get("videoID") or "")}


def _sample_rows(
    rows: list[dict[str, Any]], dataset: str, sample_size: int, sample_seed: int
) -> list[dict[str, Any]]:
    if sample_size <= 0 or sample_size >= len(rows):
        return rows
    rng = random.Random(f"worldmm-standard:{sample_seed}:{dataset}")
    selected = {row["qid"] for row in rng.sample(rows, sample_size)}
    return [row for row in rows if row["qid"] in selected]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    valid = [row for row in rows if not row.get("error")]
    correct = sum(bool(row.get("correct")) for row in valid)
    actions: Counter[str] = Counter()
    for row in valid:
        for item in row.get(f"{RUNTIME_FIELD_PREFIX}_trace") or []:
            actions[str(item.get("action") or "unknown")] += 1
    call_names = (
        "controller",
        "episodic",
        "semantic",
        "text",
        "vision",
        "zoom",
        "fusion",
        "repair",
    )
    return {
        "n": total,
        "valid": len(valid),
        "correct": correct,
        "acc": correct / total if total else 0.0,
        "valid_acc": correct / len(valid) if valid else 0.0,
        "errors": total - len(valid),
        "action_counts": dict(actions),
        "average_rounds": sum(
            len(row.get(f"{RUNTIME_FIELD_PREFIX}_trace") or []) for row in valid
        )
        / len(valid)
        if valid
        else 0.0,
        "calls": {
            name: sum(
                int((row.get(f"{RUNTIME_FIELD_PREFIX}_calls") or {}).get(name) or 0)
                for row in valid
            )
            for name in call_names
        },
        "core_policy_hash": CORE_POLICY_HASH,
        "forbidden_core_fields": 0,
    }


def write_payload(path: Path, config: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    payload = {
        "config": config,
        "summary": summarize(rows),
        "results": sorted(rows, key=lambda row: row["qid"]),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--row-attempts", type=int, default=3)
    parser.add_argument("--sample-size", type=int, default=0)
    parser.add_argument("--sample-seed", type=int, default=2601)
    parser.add_argument("--qid", action="append", default=[])
    parser.add_argument("--output", default="")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.qid and args.sample_size > 0:
        parser.error("--qid and --sample-size are mutually exclusive")

    root_config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.dataset not in root_config["datasets"]:
        parser.error(f"unknown dataset: {args.dataset}")
    spec = root_config["datasets"][args.dataset]
    rows = official_rows(args.dataset, spec)
    if args.qid:
        selected = set(args.qid)
        rows = [row for row in rows if row["qid"] in selected]
        missing = selected.difference(row["qid"] for row in rows)
        if missing:
            raise ValueError(f"requested qids are missing: {sorted(missing)[:5]}")
    else:
        rows = _sample_rows(rows, args.dataset, args.sample_size, args.sample_seed)

    resolver = MediaResolver(spec["adapter_kind"], spec["media_root"])
    factory = RUNTIME_FACTORY(spec["memory_builder"], resolver)
    prepared = []
    for row in rows:
        core_input = {"question": row["question"], "options": option_map(row)}
        builder_row = _builder_row(args.dataset, row)
        toolkit = factory.toolkit(builder_row)
        input_hash = hashlib.sha256(
            json.dumps(
                {"core_input": core_input, "toolkit": toolkit.public_signature()},
                ensure_ascii=True,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        prepared.append((row, core_input, toolkit, input_hash, builder_row))

    ordered_qids = [row[0]["qid"] for row in prepared]
    selection_hash = hashlib.sha256("\n".join(ordered_qids).encode("utf-8")).hexdigest()
    coverage = {
        "dataset": args.dataset,
        "n": len(prepared),
        "selection_hash": selection_hash,
        "factory": factory.coverage(),
        "visible_memory_min": {
            key: min((item[2].availability()[key] for item in prepared), default=0)
            for key in ("episodic", "semantic", "visual_memory", "media")
        },
        "visible_memory_max": {
            key: max((item[2].availability()[key] for item in prepared), default=0)
            for key in ("episodic", "semantic", "visual_memory", "media")
        },
        "core_policy_hash": CORE_POLICY_HASH,
    }
    if args.plan_only:
        print(json.dumps(coverage, ensure_ascii=False, indent=2))
        return
    selected_backend = normalize_backend()
    if not has_api_key(selected_backend):
        raise SystemExit(missing_api_key_message(selected_backend))
    core_call_overrides = {}
    if selected_backend != "minimax":
        def runtime_text_call(prompt: str, max_tokens: int) -> str | None:
            return chat_text(
                prompt,
                max_tokens=max_tokens,
                temperature=0.0,
                backend=selected_backend,
            )

        def runtime_vision_call(blocks, prompt: str, max_tokens: int) -> str | None:
            return chat_vision(
                blocks,
                prompt,
                max_tokens=max_tokens,
                temperature=0.0,
                backend=selected_backend,
            )

        core_call_overrides = {
            "text_call": runtime_text_call,
            "vision_call": runtime_vision_call,
        }

    if args.output:
        output = Path(args.output)
    elif args.sample_size > 0:
        base = Path(spec["output"])
        output = base.with_name(
            f"{base.stem}_pilot{args.sample_size}_seed{args.sample_seed}{base.suffix}"
        )
    else:
        output = Path(spec["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output.with_suffix(output.suffix + ".lock")
    output_lock = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(output_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise SystemExit(f"another evaluation process is writing {output}") from exc
    run_config = {
        "method": RUNTIME_METHOD,
        "result_status": (
            RUNTIME_RESULT_STATUS
            if selected_backend == "minimax"
            else "cross_model_diagnostic"
        ),
        "w_method": RUNTIME_VERSION,
        "official_qa_source": str(spec.get("qa_file") or spec.get("qa_root") or ""),
        "qids": spec["qids"],
        "selection_hash": selection_hash,
        "sample_size": args.sample_size,
        "sample_seed": args.sample_seed,
        "model_backend": selected_backend,
        "model": model_name(selected_backend),
        "builder_policy": BUILDER_POLICY,
        "builder_policy_hash": BUILDER_POLICY_HASH,
        "builder_profile": spec["memory_builder"],
        "builder_profile_hash": factory.profile_hash,
        "core_policy": CORE_POLICY,
        "core_policy_hash": CORE_POLICY_HASH,
        "toolkit_protocol": RUNTIME_TOOLKIT_PROTOCOL,
        "row_attempts": max(1, args.row_attempts),
        "fresh_answer_stages": True,
        "historical_prediction_slots_used": [],
        "forbidden_core_inputs": [
            "dataset",
            "gold",
            "qid",
            "target_time",
            "task_type",
            "time_reference",
        ],
    }

    completed: dict[str, dict[str, Any]] = {}
    if args.resume and output.exists():
        previous = json.loads(output.read_text(encoding="utf-8"))
        old_config = previous.get("config") or {}
        for key in (
            "model_backend",
            "model",
            "builder_profile_hash",
            "core_policy_hash",
            "selection_hash",
        ):
            if old_config.get(key) != run_config[key]:
                raise SystemExit(f"cannot resume {output}: {key} changed")
        expected = {row[0]["qid"]: row[3] for row in prepared}
        completed = {
            str(row.get("qid") or ""): row
            for row in previous.get("results") or []
            if row.get("qid")
            and not row.get("error")
            and row.get(f"{RUNTIME_FIELD_PREFIX}_core_input_hash")
            == expected.get(str(row.get("qid") or ""))
        }

    pending = [item for item in prepared if item[0]["qid"] not in completed]
    results = list(completed.values())
    lock = threading.Lock()
    done = 0

    def process(job: tuple[dict[str, Any], dict[str, Any], Any, str, dict[str, Any]]) -> dict[str, Any]:
        row, core_input, toolkit, input_hash, builder_row = job
        failures = []
        result = None
        for attempt in range(max(1, args.row_attempts)):
            if attempt > 0:
                toolkit = factory.toolkit(builder_row)
            try:
                result = RUNTIME_RUN_CORE(
                    core_input,
                    toolkit,
                    **core_call_overrides,
                )
                break
            except Exception as exc:  # API/schema failures are retained in the denominator
                failures.append(f"attempt {attempt + 1}: {type(exc).__name__}: {exc}")
        if result is None:
            return {
                "qid": row["qid"],
                "error": " | ".join(failures),
                f"{RUNTIME_FIELD_PREFIX}_core_input_hash": input_hash,
            }
        pred = norm_answer(result["pred"])
        gold = norm_answer(row["answer"])
        return {
            "qid": row["qid"],
            "question": core_input["question"],
            "options": core_input["options"],
            "answer": gold,
            "pred": pred,
            "correct": bool(gold and pred == gold),
            "method": run_config["method"],
            "w_method": RUNTIME_VERSION,
            f"{RUNTIME_FIELD_PREFIX}_selected_stage": result["selected_stage"],
            f"{RUNTIME_FIELD_PREFIX}_stage_outputs": result["stage_outputs"],
            f"{RUNTIME_FIELD_PREFIX}_trace": result["trace"],
            f"{RUNTIME_FIELD_PREFIX}_calls": result["calls"],
            f"{RUNTIME_FIELD_PREFIX}_tool_stats": result["tool_stats"],
            f"{RUNTIME_FIELD_PREFIX}_memory_availability": result["memory_availability"],
            f"{RUNTIME_FIELD_PREFIX}_core_policy_hash": result["policy_hash"],
            f"{RUNTIME_FIELD_PREFIX}_core_input_hash": input_hash,
            f"{RUNTIME_FIELD_PREFIX}_bank_hash": toolkit.bank_hash,
            "target_time_used": False,
            "lv_use_time_reference": False,
            "failures_before_success": failures,
        }

    print(
        f"{RUNTIME_VERSION} dataset={args.dataset} total={len(prepared)} completed={len(completed)} "
        f"pending={len(pending)} workers={args.workers} output={output}",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = [executor.submit(process, job) for job in pending]
        for future in as_completed(futures):
            item = future.result()
            with lock:
                results.append(item)
                done += 1
                if done % 10 == 0:
                    write_payload(output, run_config, results)
                    current = summarize(results)
                    print(
                        f"completed={done}/{len(pending)} valid={current['valid']} "
                        f"errors={current['errors']} acc={current['acc']:.4f}",
                        flush=True,
                    )
    write_payload(output, run_config, results)
    print(json.dumps(summarize(results), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
