"""Retrieve textual evidence across scales and answer from the reading history."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import re
from typing import Any, Callable

from readfirst.memory.index import question_timestamps
from readfirst.llm import LLMPlanRateLimitError
from readfirst.memory.log import egolife_query_key
from readfirst.types import ANSWERS, TextCall, VisionCall, _choices_text, _first_json, norm_answer
from readfirst.calls import _default_text_call, _default_vision_call
from readfirst.vision.sampling import _sample_segments, _video_info, _zoom_blocks
from readfirst.reader.iterative_base import (
    StageCallError,
    _required,
    _visual_result,
    visual_tool_prompt,
)
from readfirst.reader.evidence_certificates import (
    _available_actions,
    _exact_zoom_blocks,
    _explicit_range,
    _narrow_zoom_segments,
    _semantic_prompt,
    _semantic_result,
    _single_query_semantic_search,
    _strict_input,
)
from readfirst.reader.evidence_history import complete_history_text
from readfirst.reader.anchored_zoom import (
    CONTROLLER_GUIDANCE as W30_CONTROLLER_GUIDANCE,
    evidence_anchored_range,
    parse_evidence_action,
)
from readfirst.reader.relation_preserving import compose_relation_query, split_relation_query
from readfirst.reader.relation_excerpts import (
    RERANK_CAPTION_BUDGET,
    relation_complete_excerpt,
)
from readfirst.reader.temporal_neighbours import (
    CORE_POLICY as W34_CORE_POLICY,
    CORE_POLICY_HASH as W34_CORE_POLICY_HASH,
    RERANK_NEIGHBOR_EXCERPT_BUDGET,
    TemporalNeighbourToolkit,
    TemporalNeighbourMemoryFactory,
)


MAX_EFFECTIVE_ROUNDS = 5
HARD_ROUND_CAP = 7
FINAL_MAX_TOKENS = 900
HISTORY_NEIGHBOR_TEXT_BUDGET = 160
_TOKEN_PATTERN = re.compile(r"[a-z]{4,}")


CONTROLLER_GUIDANCE = (
    W30_CONTROLLER_GUIDANCE
    + "\nMemory text may be written in a different language than the question "
    "(for example Chinese ASR under an English question). When a search returns weak "
    "or empty evidence, rewrite the query and include translated key entities, objects, "
    "and action words in the likely memory language together with the original terms."
)


class ReadingToolkit(TemporalNeighbourToolkit):

    protocol_version = "w35-common-memory-toolkit-reliable-retrieval-v1"


    def _multi_day_topology(self) -> bool:
        cached = getattr(self, "_multi_day_cache", None)
        if cached is None:
            cached = any(
                str(record.get("date") or "")
                for record in self._bank.by_type["episodic"]
            )
            self._multi_day_cache = cached
        return cached

    def _question_targets(self, query: str) -> list[float]:
        if self._multi_day_topology():
            return []
        values = question_timestamps(query)
        if len(values) == 3:
            return [values[0], values[2]]
        return values


    def _tiebreak_key(self, record: dict[str, Any], score: float, index: int) -> tuple:
        if score <= 0.0:
            return (-float(record["start"]), index)
        return (float(record["start"]), index)


    @staticmethod
    def _morph_variants(token: str) -> list[str]:
        variants = {token + "s", token + "es", token + "ed", token + "ing"}
        if token.endswith("s"):
            variants.add(token[:-1])
        if token.endswith("es"):
            variants.add(token[:-2])
        if token.endswith("ed") or token.endswith("er"):
            variants.add(token[:-2])
            variants.add(token[:-1])
        if token.endswith("ing") and len(token) > 5:
            variants.add(token[:-3])
            variants.add(token[:-3] + "e")
        variants.discard(token)
        return sorted(variants)

    def _retrieval_query(self, kind: str, query: str) -> str:
        index = self._bank.indexes.get(kind)
        if index is None:
            return query
        vocabulary = index.postings.keys()
        focus, _ = split_relation_query(query)
        expansions: list[str] = []
        for token in dict.fromkeys(_TOKEN_PATTERN.findall(str(focus or "").lower())):
            expansions.extend(
                variant
                for variant in self._morph_variants(token)
                if variant in vocabulary
            )
        if not expansions:
            return query
        return f"{query} {' '.join(dict.fromkeys(expansions))}"


    def _fine_sequences(self) -> dict[tuple[str, str], list[dict[str, Any]]]:
        cached = getattr(self, "_fine_sequence_cache", None)
        if cached is not None:
            return cached
        finite = [
            self._scale_seconds(item)
            for item in self._bank.by_type["episodic"]
            if self._scale_seconds(item) != float("inf")
        ]
        sequences: dict[tuple[str, str], list[dict[str, Any]]] = {}
        if finite:
            finest = min(finite)
            for item in self._bank.by_type["episodic"]:
                if self._scale_seconds(item) != finest:
                    continue
                key = (str(item.get("stream_id") or ""), str(item.get("source") or ""))
                sequences.setdefault(key, []).append(item)
            for rows in sequences.values():
                rows.sort(key=lambda item: (float(item["start"]), float(item["end"])))
        self._fine_sequence_cache = sequences
        self._finest_scale_cache = min(finite) if finite else float("inf")
        return sequences

    def _temporal_neighbors(
        self, record: dict[str, Any]
    ) -> list[tuple[str, dict[str, Any]]]:
        sequences = self._fine_sequences()
        finest = getattr(self, "_finest_scale_cache", float("inf"))
        if finest == float("inf") or self._scale_seconds(record) != finest:
            return []
        key = (str(record.get("stream_id") or ""), str(record.get("source") or ""))
        rows = [
            item
            for item in sequences.get(key, [])
            if self._visible(item)
            and str(item.get("memory_id") or "") != str(record.get("memory_id") or "")
        ]
        if not rows:
            return []
        center = (float(record["start"]) + float(record["end"])) / 2.0
        previous = [
            item
            for item in rows
            if (float(item["start"]) + float(item["end"])) / 2.0 < center
        ]
        following = [
            item
            for item in rows
            if (float(item["start"]) + float(item["end"])) / 2.0 > center
        ]
        output: list[tuple[str, dict[str, Any]]] = []
        if previous:
            output.append(
                (
                    "previous",
                    max(
                        previous,
                        key=lambda item: (
                            (float(item["start"]) + float(item["end"])) / 2.0,
                            str(item["memory_id"]),
                        ),
                    ),
                )
            )
        if following:
            output.append(
                (
                    "next",
                    min(
                        following,
                        key=lambda item: (
                            (float(item["start"]) + float(item["end"])) / 2.0,
                            str(item["memory_id"]),
                        ),
                    ),
                )
            )
        return output

    @staticmethod
    def _neighbor_gap_seconds(anchor: dict[str, Any], neighbor: dict[str, Any]) -> float:
        if float(neighbor["end"]) <= float(anchor["start"]):
            return float(anchor["start"]) - float(neighbor["end"])
        if float(neighbor["start"]) >= float(anchor["end"]):
            return float(neighbor["start"]) - float(anchor["end"])
        return 0.0

    def _candidate_with_neighborhood(
        self, record: dict[str, Any], focus: str, question: str
    ) -> dict[str, Any]:
        neighbors = self._temporal_neighbors(record)
        if not neighbors:
            return record
        context: dict[str, str] = {}
        for relation, item in neighbors:
            gap = self._neighbor_gap_seconds(record, item)
            gap_note = f" | gap {gap:.0f}s" if gap > 0.0 else " | overlapping"
            excerpt = relation_complete_excerpt(
                str(item.get("text") or ""),
                focus,
                question,
                limit=RERANK_NEIGHBOR_EXCERPT_BUDGET,
            )
            context[relation] = (
                f"[{relation.upper()} EVENT {float(item['start']):.3f}-"
                f"{float(item['end']):.3f}{gap_note}] {excerpt}"
            )
        labels_and_context = sum(len(value) for value in context.values())
        separators = 2 * len(context)
        anchor_prefix = (
            f"[CURRENT EVENT {float(record['start']):.3f}-"
            f"{float(record['end']):.3f}] "
        )
        anchor_budget = max(
            1,
            RERANK_CAPTION_BUDGET - labels_and_context - separators - len(anchor_prefix),
        )
        anchor = anchor_prefix + relation_complete_excerpt(
            str(record.get("text") or ""), focus, question, limit=anchor_budget
        )
        sections = []
        if "previous" in context:
            sections.append(context["previous"])
        sections.append(anchor)
        if "next" in context:
            sections.append(context["next"])
        value = dict(record)
        value["text"] = "\n\n".join(sections)[:RERANK_CAPTION_BUDGET]
        return value

    def search(self, kind: str, query: str, *, limit: int) -> dict[str, Any]:
        result = super().search(kind, query, limit=limit)
        if kind != "episodic" or result.get("status") != "ok":
            return result
        by_id = {
            str(record["memory_id"]): record
            for record in self._bank.by_type["episodic"]
        }
        for evidence in result.get("evidence") or []:
            anchor = by_id.get(str(evidence.get("evidence_id") or ""))
            if anchor is None:
                continue
            for item in evidence.get("temporal_context") or []:
                neighbor = by_id.get(str(item.get("evidence_id") or ""))
                if neighbor is not None:
                    item["gap_seconds"] = round(
                        self._neighbor_gap_seconds(anchor, neighbor), 1
                    )
        return result


class ReadingMemoryFactory(TemporalNeighbourMemoryFactory):
    def toolkit(self, row: dict[str, Any]) -> ReadingToolkit:
        stream_key = self._stream_key(row)
        before_key = None
        if str(self.profile.get("query_time_policy") or "none") == "memory_before_query_time":
            before_key = egolife_query_key(row)
        return ReadingToolkit(self._bank(stream_key), self.resolver, before_key=before_key)


def _trim_temporal_context(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    trimmed = deepcopy(history)
    for record in trimmed:
        for evidence in ((record.get("result") or {}).get("evidence") or []):
            for item in evidence.get("temporal_context") or []:
                text = str(item.get("text") or "")
                if len(text) > HISTORY_NEIGHBOR_TEXT_BUDGET:
                    item["text"] = text[: HISTORY_NEIGHBOR_TEXT_BUDGET - 3] + "..."
    return trimmed


def reading_history_text(history: list[dict[str, Any]]) -> str:
    """Neighbour context is trimmed first so anchors keep compaction priority."""
    return complete_history_text(_trim_temporal_context(history))


def digest_history_text(history: list[dict[str, Any]]) -> str:
    """One compact line per round: action, query, status, evidence spans."""
    if not history:
        return "(no tool has been called yet)"
    lines = []
    for index, item in enumerate(history, 1):
        result = item.get("result") or {}
        status = str(result.get("status") or "ok")
        parts = []
        for evidence in (result.get("evidence") or [])[:6]:
            text = re.sub(r"\s+", " ", str(evidence.get("text") or ""))[:90]
            parts.append(
                f"{evidence.get('evidence_id')} "
                f"{float(evidence.get('start') or 0.0):.0f}-{float(evidence.get('end') or 0.0):.0f}s "
                f"'{text}'"
            )
        observation = re.sub(r"\s+", " ", str(result.get("observation") or ""))[:200]
        if observation:
            parts.append(f"observation='{observation}'")
        for fact in (result.get("facts") or [])[:4]:
            parts.append(f"fact='{str(fact.get('fact') or '')[:90]}'")
        lines.append(
            f"R{index} {item.get('action')} q='{str(item.get('query') or '')[:70]}' "
            f"[{status}] " + "; ".join(parts)
        )
    return "\n".join(lines)


def _collect_evidence_texts(history: list[dict[str, Any]], budget: int = 6000) -> str:
    chunks: list[str] = []
    used = 0
    for item in history:
        result = item.get("result") or {}
        for evidence in result.get("evidence") or []:
            text = str(evidence.get("text") or "").strip()
            if not text:
                continue
            line = (
                f"[{float(evidence.get('start') or 0.0):.0f}-"
                f"{float(evidence.get('end') or 0.0):.0f}s] {text}"
            )[:1200]
            chunks.append(line)
            used += len(line)
            if used >= budget:
                return "\n".join(chunks)
        observation = str(result.get("observation") or "").strip()
        if observation:
            line = f"[visual observation] {observation}"[:1200]
            chunks.append(line)
            used += len(line)
            if used >= budget:
                return "\n".join(chunks)
    return "\n".join(chunks) if chunks else "(no evidence was retrieved)"


def _controller_prompt(
    question: str,
    options: dict[str, str],
    history: list[dict[str, Any]],
    availability: dict[str, int],
    round_index: int,
    max_rounds: int,
    allowed: list[str],
    guidance: str,
    unavailable_note: str,
    history_renderer: Callable[[list[dict[str, Any]]], str],
    action_help: str,
    extra_context: str,
) -> str:
    return (
        "You are the shared controller of an iterative long-video memory Agent. The same policy is "
        "used for every benchmark. Choose exactly one next action. Episodic memory contains "
        "timestamped events at multiple temporal scales. Semantic memory contains evidence-grounded "
        "entities and relations. inspect_visual is a moderate-cost real-frame inspection; zoom is a "
        "higher-cost temporal and spatial inspection. Use tools when evidence is missing, rewrite a "
        "query when a previous search was weak, and use answer only when the accumulated evidence is "
        "adequate or no available tool can resolve the gap. Do not select an A-D answer in this "
        "controller call. Do not repeat an identical action/query without a concrete reason."
        + (f"\n{action_help}" if action_help else "")
        + "\n\n"
        + (f"{extra_context}\n\n" if extra_context else "")
        + f"Round: {round_index}/{max_rounds}\n"
        + f"Available entries: {json.dumps(availability, sort_keys=True)}\n"
        + f"Question: {question}\nChoices:\n{_choices_text(options)}\n\n"
        + f"Tool history:\n{history_renderer(history)}\n\n"
        + (f"Additional shared evidence policy:\n{guidance}\n\n" if guidance else "")
        + "Only these actions are currently available: "
        + json.dumps(sorted(allowed))
        + ". Never call an action that is not in this list."
        + (f"\nPrevious invalid choice: {unavailable_note}" if unavailable_note else "")
        + "\n\nReturn exactly one JSON object: "
        '{"action":"search_episodic","query":"focused retrieval query",'
        '"start":null,"end":null,"region":"center","evidence_id":"",'
        '"reason":"brief evidence gap"}'
    )


def _default_round_action(history: list[dict[str, Any]], question: str) -> dict[str, Any]:
    if not history:
        return {
            "action": "search_episodic",
            "query": question,
            "start": None,
            "end": None,
            "region": "center",
            "evidence_id": "",
            "reason": "deterministic default: controller unavailable in round 1",
            "raw": "",
        }
    return {
        "action": "answer",
        "query": "",
        "start": None,
        "end": None,
        "region": "center",
        "evidence_id": "",
        "reason": "deterministic default: controller unavailable",
        "raw": "",
    }


def _next_action_safe(
    question: str,
    options: dict[str, str],
    history: list[dict[str, Any]],
    availability: dict[str, int],
    round_index: int,
    max_rounds: int,
    call_text: TextCall,
    calls: dict[str, int],
    guidance: str,
    history_renderer: Callable[[list[dict[str, Any]]], str],
    action_parser: Callable[[str], dict[str, Any]],
    available_actions_fn: Callable[[dict[str, int]], set[str]],
    action_help: str,
    extra_context: str,
) -> dict[str, Any]:
    allowed = available_actions_fn(availability)
    unavailable_note = ""
    for attempt in range(3):
        calls["controller"] += 1
        calls["text"] += 1
        raw = call_text(
            _controller_prompt(
                question,
                options,
                history,
                availability,
                round_index,
                max_rounds,
                sorted(allowed),
                guidance,
                unavailable_note,
                history_renderer,
                action_help,
                extra_context,
            ),
            340,
        )
        if not str(raw or "").strip():
            unavailable_note = "previous controller call returned an empty response"
            continue
        try:
            action = action_parser(raw)
        except StageCallError as exc:
            unavailable_note = f"previous controller output was invalid: {exc}"
            continue
        if action["action"] in allowed:
            return action
        unavailable_note = f"{action['action']} has no available memory/media"
    return _default_round_action(history, question)


def _final_prompt_answer_first(
    question: str,
    options: dict[str, str],
    history: list[dict[str, Any]],
    history_renderer: Callable[[list[dict[str, Any]]], str],
) -> str:
    return (
        "You are the single final responder for a shared long-video memory Agent. Build an evidence "
        "certificate before choosing. For every A-D option, assess direct support, contradiction, and "
        "missing specificity using only the tool history. A broader fact does not support a more specific "
        "place, person, number, object, or causal claim. For temporal questions distinguish an event/change "
        "inside the requested interval from a static state visible before or after it. For counting, count "
        "the requested entries/actions rather than all objects visible in a frame. Treat options as hypotheses, "
        "never as evidence. Never use outside world knowledge about what is typical or usual: when no option "
        "has positive evidence, choose the option best supported by the retrieved text evidence alone rather "
        "than by plausibility. Absence of an event from a few retrieved snippets is not proof the event did "
        "not happen.\n\n"
        f"Question: {question}\nChoices:\n{_choices_text(options)}\n\n"
        f"Tool history:\n{history_renderer(history)}\n\n"
        "Return exactly one JSON object with the answer first: "
        '{"answer":"A","evidence":"brief evidence-grounded justification",'
        '"option_assessment":{"A":{"support":"...","contradiction":"...",'
        '"missing_specificity":"..."},"B":{},"C":{},"D":{}}}'
    )


def _parse_final(raw: str) -> tuple[str, dict[str, Any]]:
    value = _first_json(raw)
    return norm_answer(value.get("answer")), value


def _final_with_recovery(
    question: str,
    options: dict[str, str],
    history: list[dict[str, Any]],
    call_text: TextCall,
    calls: dict[str, int],
    history_renderer: Callable[[list[dict[str, Any]]], str],
    prompt_builder: Callable[..., str] = _final_prompt_answer_first,
) -> dict[str, Any]:
    failures: list[str] = []

    def _attempt(prompt: str, budget: int, stage: str) -> dict[str, Any] | None:
        calls["text"] += 1
        try:
            raw = _required(call_text(prompt, budget), stage)
        except LLMPlanRateLimitError:
            raise
        except Exception as exc:
            failures.append(f"{stage}: {type(exc).__name__}: {exc}")
            return None
        pred, value = _parse_final(raw)
        if pred not in ANSWERS:
            calls["repair"] += 1
            calls["text"] += 1
            repair_raw = call_text(
                "Repair the response into exactly one JSON object with one A-D answer.\n"
                f"Question: {question}\nChoices:\n{_choices_text(options)}\n"
                f"Malformed response: {str(raw)[:2400]}\n"
                'Return only {"answer":"A"}.',
                180,
            )
            pred = norm_answer(_first_json(str(repair_raw or "")).get("answer"))
        if pred not in ANSWERS:
            failures.append(f"{stage}: unparseable answer")
            return None
        return {
            "pred": pred,
            "evidence": str(value.get("evidence") or "")[:1600],
            "raw": str(raw)[:3000],
            "repair_raw": "",
            "responder_stage": stage,
            "responder_failures": list(failures),
        }

    calls["fusion"] += 1
    result = _attempt(
        prompt_builder(question, options, history, history_renderer),
        FINAL_MAX_TOKENS,
        "final_responder",
    )
    if result is not None:
        return result
    result = _attempt(
        prompt_builder(question, options, history, digest_history_text),
        700,
        "final_responder_compact",
    )
    if result is not None:
        return result
    evidence_text = _collect_evidence_texts(history)
    result = _attempt(
        (
            "Answer the multiple-choice question using only the evidence excerpts below. "
            "Never use outside world knowledge; choose the option best supported by the "
            "excerpts alone.\n\n"
            f"Question: {question}\nChoices:\n{_choices_text(options)}\n\n"
            f"Evidence excerpts:\n{evidence_text}\n\n"
            'Return exactly one JSON object: {"answer":"A","evidence":"brief justification"}'
        ),
        280,
        "final_responder_text_fallback",
    )
    if result is not None:
        return result
    raise StageCallError(
        "final responder failed at every recovery stage: " + " | ".join(failures[-3:])
    )


def run_iterative_core(
    core_input: dict[str, Any],
    toolkit: ReadingToolkit,
    *,
    policy: dict[str, Any],
    policy_hash: str,
    text_call: TextCall | None = None,
    vision_call: VisionCall | None = None,
    controller_guidance: str = CONTROLLER_GUIDANCE,
    controller_history_renderer: Callable[[list[dict[str, Any]]], str] = reading_history_text,
    final_responder: Callable[..., dict[str, Any]] | None = None,
    available_actions_fn: Callable[[dict[str, int]], set[str]] = _available_actions,
    extra_action_executor: Callable[..., dict[str, Any] | None] | None = None,
    action_parser: Callable[[str], dict[str, Any]] = parse_evidence_action,
    action_help: str = "",
    controller_extra_context: str = "",
    max_effective_rounds: int = MAX_EFFECTIVE_ROUNDS,
    hard_round_cap: int = HARD_ROUND_CAP,
    deterministic_first_action: bool = False,
) -> dict[str, Any]:
    question, options = _strict_input(core_input)
    call_text = text_call or _default_text_call
    call_vision = vision_call or _default_vision_call
    availability = toolkit.availability()
    calls = {
        "controller": 0,
        "episodic": 0,
        "semantic": 0,
        "text": 0,
        "vision": 0,
        "zoom": 0,
        "fusion": 0,
        "repair": 0,
    }
    history: list[dict[str, Any]] = []
    outputs: dict[str, dict[str, Any]] = {}
    last_focus = {"focus_frame": 1, "focus_cell": "center"}
    last_focus_time: dict[str, Any] = {"path": "", "time": None}
    last_locator: dict[str, Any] | None = None
    last_visual_range: tuple[float, float] | None = None

    def _frame_time(
        frames: list[tuple[int, int, Any]],
        segments: list[dict[str, Any]],
        ordinal: int,
    ) -> tuple[str, float | None]:
        if not frames or not segments:
            return "", None
        index = max(0, min(len(frames) - 1, ordinal - 1))
        segment_index, frame_index, _ = frames[index]
        segment = segments[min(segment_index, len(segments) - 1)]
        path = str(segment.get("path") or "")
        _, fps, _ = _video_info(path)
        if fps <= 0.0:
            return path, None
        return path, float(frame_index) / fps

    def _nearest_ordinal(
        frames: list[tuple[int, int, Any]],
        segments: list[dict[str, Any]],
    ) -> int | None:
        if last_focus_time["time"] is None or not frames:
            return None
        target_path = str(last_focus_time["path"])
        target_time = float(last_focus_time["time"])
        best = None
        best_delta = None
        for ordinal, (segment_index, frame_index, _) in enumerate(frames, 1):
            segment = segments[min(segment_index, len(segments) - 1)]
            path = str(segment.get("path") or "")
            if target_path and path != target_path:
                continue
            _, fps, _ = _video_info(path)
            if fps <= 0.0:
                continue
            delta = abs(float(frame_index) / fps - target_time)
            if best_delta is None or delta < best_delta:
                best_delta = delta
                best = ordinal
        return best

    effective = 0
    round_number = 0
    while effective < max_effective_rounds and round_number < hard_round_cap:
        round_number += 1
        if deterministic_first_action and round_number == 1:
            action = _default_round_action([], question)
            action["reason"] = "deterministic first retrieval of the question"
        else:
            action = _next_action_safe(
                question,
                options,
                history,
                availability,
                effective + 1,
                max_effective_rounds,
                call_text,
                calls,
                controller_guidance,
                controller_history_renderer,
                action_parser,
                available_actions_fn,
                action_help,
                controller_extra_context,
            )
        name = action["action"]
        if name == "answer":
            if not history:
                action = _default_round_action([], question)
                action["reason"] = "round-1 answer is forbidden; deterministic first search"
                name = action["action"]
            else:
                outputs[f"round_{round_number}"] = action
                break

        start = action["start"]
        end = action["end"]
        try:
            if extra_action_executor is not None:
                extra_result = extra_action_executor(
                    name,
                    action,
                    toolkit=toolkit,
                    question=question,
                    options=options,
                    history=history,
                    call_text=call_text,
                    calls=calls,
                )
            else:
                extra_result = None
            if extra_result is not None:
                result = extra_result
            elif name == "search_episodic":
                calls["episodic"] += 1
                episodic_query = compose_relation_query(
                    question, action["query"] or question
                )
                result = toolkit.search(
                    "episodic",
                    episodic_query,
                    limit=int(policy["tool_policy"]["episodic_top_k"]),
                )
            elif name == "search_semantic":
                calls["semantic"] += 1
                stored = _single_query_semantic_search(
                    toolkit,
                    action["query"] or question,
                    options,
                    int(policy["tool_policy"]["semantic_top_k"]),
                )
                if stored.get("status") == "ok":
                    result = stored
                else:
                    context = toolkit.semantic_context(
                        action["query"] or question,
                        limit=int(policy["tool_policy"]["semantic_source_top_k"]),
                    )
                    sources = list(context.get("evidence") or [])
                    if not sources:
                        result = {"status": "unavailable", "memory": "semantic", "facts": []}
                    else:
                        calls["text"] += 1
                        semantic_raw = _required(
                            call_text(
                                _semantic_prompt(action["query"] or question, sources), 500
                            ),
                            f"semantic_round_{round_number}",
                        )
                        result = _semantic_result(semantic_raw, sources)
            elif name in {"inspect_visual", "zoom"}:
                anchored_range = evidence_anchored_range(action, history)
                if anchored_range is not None:
                    start, end = anchored_range
                if name == "zoom" and start is None:
                    if last_visual_range is not None:
                        start, end = last_visual_range
                    elif last_locator:
                        start = float(last_locator["start"])
                        end = float(last_locator["end"])
                range_is_explicit = _explicit_range(start, end)
                candidate = toolkit.visual_candidates(
                    action["query"] or question,
                    start=start,
                    end=end,
                    limit=int(
                        policy["tool_policy"][
                            "visual_candidate_segments"
                            if name == "inspect_visual"
                            else "zoom_candidate_segments"
                        ]
                    ),
                    mode=name,
                )
                segments = list(candidate.get("segments") or [])
                locator_evidence = list(candidate.get("evidence") or [])
                if locator_evidence:
                    last_locator = locator_evidence[0]
                if range_is_explicit:
                    last_visual_range = (float(start), float(end))
                sampling = policy["visual_sampling"]
                if name == "inspect_visual":
                    blocks, frames, frame_note, transcript = _sample_segments(
                        segments,
                        nframes=int(sampling["inspection_frames"]),
                        radius=(
                            0.0
                            if range_is_explicit
                            else float(sampling["inspection_radius_seconds"])
                        ),
                        max_segments=int(sampling["inspection_segments"]),
                    )
                else:
                    _, seed_frames, _, _ = _sample_segments(
                        segments,
                        nframes=int(sampling["zoom_seed_frames"]),
                        radius=(
                            0.0
                            if range_is_explicit
                            else float(sampling["zoom_seed_radius_seconds"])
                        ),
                        max_segments=int(sampling["zoom_segments"]),
                    )
                    frames = seed_frames
                    aligned = _nearest_ordinal(seed_frames, segments)
                    focus_frame = (
                        aligned
                        if aligned is not None
                        else min(
                            max(1, int(last_focus["focus_frame"])),
                            max(1, len(seed_frames)),
                        )
                    )
                    focus_cell = action["region"] or str(last_focus["focus_cell"])
                    if range_is_explicit:
                        blocks, frame_note, transcript = _exact_zoom_blocks(
                            segments, seed_frames, focus_frame, focus_cell
                        )
                    else:
                        narrowed = _narrow_zoom_segments(segments, seed_frames, focus_frame)
                        blocks, frame_note, transcript = _zoom_blocks(
                            narrowed, seed_frames, focus_frame, focus_cell
                        )
                if not blocks:
                    result = {
                        "status": "unavailable",
                        "locator_evidence": locator_evidence,
                        "observation": "no resolvable media frames",
                    }
                else:
                    calls["vision" if name == "inspect_visual" else "zoom"] += 1
                    raw_visual = _required(
                        call_vision(
                            blocks,
                            visual_tool_prompt(
                                name, question, options, frame_note, transcript
                            ),
                            360,
                        ),
                        f"{name}_round_{round_number}",
                    )
                    result = _visual_result(raw_visual, frame_note)
                    result["locator_evidence"] = locator_evidence
                    last_focus = {
                        "focus_frame": int(result["focus_frame"]),
                        "focus_cell": str(result["focus_cell"]),
                    }
                    focus_path, focus_time = _frame_time(
                        frames, segments, int(result["focus_frame"])
                    )
                    if focus_time is not None:
                        last_focus_time = {"path": focus_path, "time": focus_time}
                        result["focus_media_time"] = round(focus_time, 2)
            else:
                result = {
                    "status": "tool_error",
                    "error": f"unsupported action: {name}",
                }
        except LLMPlanRateLimitError:
            raise
        except Exception as exc:
            result = {
                "status": "tool_error",
                "error": f"{type(exc).__name__}: {exc}"[:400],
            }

        record = {
            "action": name,
            "query": action["query"],
            "start": start if name in {"inspect_visual", "zoom"} else action["start"],
            "end": end if name in {"inspect_visual", "zoom"} else action["end"],
            "region": action["region"],
            "reason": action["reason"],
            "result": result,
        }
        if action.get("evidence_id"):
            record["evidence_id"] = action["evidence_id"]
        history.append(record)
        outputs[f"round_{round_number}"] = record
        wasted = (
            name == "search_semantic"
            and str((result or {}).get("status") or "") == "unavailable"
        )
        if not wasted:
            effective += 1

    respond = final_responder or _final_with_recovery
    final = respond(
        question,
        options,
        history,
        call_text,
        calls,
        reading_history_text,
    )
    outputs["final"] = final
    return {
        "pred": final["pred"],
        "selected_stage": "final_responder",
        "stage_outputs": outputs,
        "trace": [
            {
                "round": index,
                "action": item["action"],
                "status": str((item.get("result") or {}).get("status") or "ok"),
            }
            for index, item in enumerate(history, 1)
        ],
        "calls": calls,
        "tool_stats": toolkit.stats(),
        "policy": policy,
        "policy_hash": policy_hash,
        "memory_availability": availability,
    }


CORE_POLICY = deepcopy(W34_CORE_POLICY)
CORE_POLICY.update(
    {
        "name": "w35_worldmm_standard_reliable_retrieval_aris_v1",
        "parent_core_policy_hash": W34_CORE_POLICY_HASH,
        "opaque_toolkit_protocol": ReadingToolkit.protocol_version,
        "max_rounds": MAX_EFFECTIVE_ROUNDS,
        "round_budget_policy": {
            "semantic_unavailable_consumes_round": False,
            "hard_round_cap": HARD_ROUND_CAP,
            "round1_answer_forbidden": True,
        },
        "failure_policy": {
            "controller_parse_repairs": 2,
            "controller_deterministic_default": "search_question_then_answer",
            "tool_failure": "explicit_tool_error_result_and_continue",
            "final_responder_recovery": [
                "answer_first_full_history",
                "answer_first_digest_history",
                "plain_text_answer_over_evidence_excerpts",
            ],
            "terminal_rate_limit_propagates": True,
        },
        "final_responder_prompt": "w35-answer-first-option-certificate-v1",
        "final_responder_max_tokens": FINAL_MAX_TOKENS,
        "final_world_knowledge_firewall": True,
        "controller_prompt": "w35-safe-iterative-controller-v1",
        "controller_temporal_policy": CONTROLLER_GUIDANCE,
        "zoom_focus_alignment": "absolute_media_timestamp",
        "retrieval_fixes": {
            "question_anchor_policy": (
                "disabled_on_multi_day_banks_and_no_synthetic_midpoint"
            ),
            "zero_score_tiebreak": "recent_first",
            "morphological_query_expansion": "index_vocabulary_bounded_deterministic",
            "temporal_neighbors": "same_source_nearest_gap_overlap_tolerant_with_gap_labels",
            "history_neighbor_text_budget": HISTORY_NEIGHBOR_TEXT_BUDGET,
        },
    }
)
CORE_POLICY_HASH = hashlib.sha256(
    json.dumps(CORE_POLICY, ensure_ascii=True, sort_keys=True).encode("utf-8")
).hexdigest()


def run_reading_loop(
    core_input: dict[str, Any],
    toolkit: ReadingToolkit,
    *,
    text_call: TextCall | None = None,
    vision_call: VisionCall | None = None,
) -> dict[str, Any]:
    if not isinstance(toolkit, ReadingToolkit):
        raise TypeError("W-35 Core requires the common opaque W35MemoryToolkit")
    return run_iterative_core(
        core_input,
        toolkit,
        policy=CORE_POLICY,
        policy_hash=CORE_POLICY_HASH,
        text_call=text_call,
        vision_call=vision_call,
    )


__all__ = [
    "CONTROLLER_GUIDANCE",
    "CORE_POLICY",
    "CORE_POLICY_HASH",
    "ReadingToolkit",
    "ReadingMemoryFactory",
    "digest_history_text",
    "run_iterative_core",
    "run_reading_loop",
    "reading_history_text",
]
