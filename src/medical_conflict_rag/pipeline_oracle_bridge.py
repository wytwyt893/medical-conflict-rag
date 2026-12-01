"""Deterministic C.0 state transitions for scripted CPU simulations only."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Callable, Sequence

from .adapters import (build_query, build_setr_messages, parse_answer, parse_extraction,
                       parse_selection, parse_verdict)
from .contracts import (Candidate, ConflictUpdate, Evidence, GapItem, IdentityError,
                        LoopConfig, OutputFormatError, RetrievalHit, Sentence,
                        SimulationPorts)


@dataclass
class CandidateHistory:
    _records: dict[str, dict] = field(default_factory=dict)
    retrieval_events: list[dict] = field(default_factory=list)

    def get(self, candidate_id: str) -> Candidate:
        return copy.deepcopy(self._records[candidate_id]["candidate"])

    def first_seen(self, candidate_id: str) -> int:
        return self._records[candidate_id]["first_seen_turn"]

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(self._records)

    def ingest(self, hits: Sequence[RetrievalHit], turn: int, query: str) -> None:
        staged = {}
        for hit in hits:
            key = hit.candidate.candidate_id
            existing = self._records.get(key) or staged.get(key)
            if existing and existing["candidate"] != hit.candidate:
                raise IdentityError("Stable candidate ID reused for different text/source/version")
            if not existing:
                staged[key] = {"candidate": copy.deepcopy(hit.candidate),
                               "first_seen_turn": turn, "occurrences": []}
        # Validate all identities before changing the history.
        self._records.update(staged)
        for hit in hits:
            self._records[hit.candidate.candidate_id]["occurrences"].append(
                {"turn": turn, "query": query, "rank": hit.rank, "score": hit.score})
        self.retrieval_events.append({"turn": turn, "query": query,
                                      "hits": [asdict(hit) for hit in hits]})

    def snapshot(self) -> dict:
        return {"records": [{"candidate": asdict(row["candidate"]),
                             "first_seen_turn": row["first_seen_turn"],
                             "occurrences": copy.deepcopy(row["occurrences"])}
                            for row in self._records.values()],
                "retrieval_events": copy.deepcopy(self.retrieval_events)}


@dataclass(frozen=True)
class WorkingSet:
    turn: int = 0
    candidate_ids: tuple[str, ...] = ()


@dataclass
class EvidenceMemory:
    records: dict[str, Evidence] = field(default_factory=dict)
    occurrences: list[dict] = field(default_factory=list)
    changes: list[dict] = field(default_factory=list)
    visible_ids: tuple[str, ...] = ()

    def view(self) -> tuple[Evidence, ...]:
        return tuple(self.records[key] for key in self.visible_ids)

    def update(self, extracted: Sequence[Evidence], working: WorkingSet,
               policy: str, turn: int) -> list[dict]:
        before = self.visible_ids
        archived_before = set(self.records)
        new_ids = tuple(dict.fromkeys(item.evidence_id for item in extracted))
        for evidence in extracted:
            if evidence.candidate_id not in working.candidate_ids:
                raise IdentityError("Extracted evidence is not in the proposed Working Set")
            old = self.records.get(evidence.evidence_id)
            if old is not None and old != evidence:
                raise IdentityError("Stable evidence ID changed")
        events = []
        for evidence in extracted:
            key = evidence.evidence_id
            if key not in self.records:
                self.records[key] = evidence
                events.append({"turn": turn, "event": "extracted", "evidence_id": key,
                               "candidate_id": evidence.candidate_id})
            self.occurrences.append({"turn": turn, "evidence_id": key})
        if policy == "accumulate":
            after = tuple(dict.fromkeys((*before, *new_ids)))
        elif policy == "current_extraction":
            after = new_ids
        else:
            raise ValueError("Unknown evidence view policy")
        for key in before:
            if key not in after:
                reason = ("source_left_working_set"
                          if self.records[key].candidate_id not in working.candidate_ids
                          else "not_in_latest_extraction")
                events.append({"turn": turn, "event": "deactivated", "evidence_id": key,
                               "reason": reason})
        for key in after:
            if key not in before:
                events.append({"turn": turn, "event": "reactivated" if key in archived_before else "activated", "evidence_id": key,
                               "reason": policy})
        self.visible_ids = after
        self.changes.extend(events)
        return events

    def snapshot(self) -> dict:
        return {"records": [asdict(row) for row in self.records.values()],
                "occurrences": copy.deepcopy(self.occurrences),
                "changes": copy.deepcopy(self.changes), "visible_ids": list(self.visible_ids)}


@dataclass
class ConflictRegistry:
    """Stores external potential-conflict annotations, never predicts/resolves them."""
    records: dict[str, dict] = field(default_factory=dict)
    changes: list[dict] = field(default_factory=list)

    def apply(self, update: ConflictUpdate, history: CandidateHistory, turn: int) -> None:
        parties = update.party_candidate_ids
        if (len(set(parties)) < 2 or len(parties) != len(set(parties))
                or not set(parties) <= set(history.ids)):
            raise IdentityError("Conflict parties need distinct, known stable source IDs")
        if update.status not in {"potential", "under_review", "resolved", "dismissed"}:
            raise ValueError("Unknown conflict status")
        if not update.conflict_id or not update.reporter.strip() or not update.note.strip():
            raise ValueError("Conflict updates require ID, reporter and explanation")
        previous = self.records.get(update.conflict_id)
        if previous and tuple(previous["party_candidate_ids"]) != parties:
            raise IdentityError("Conflict identity reused for different parties")
        record = asdict(update)
        record["sources"] = [asdict(history.get(key).source) for key in parties]
        self.records[update.conflict_id] = record
        self.changes.append({"turn": turn, "before": copy.deepcopy(previous),
                             "after": copy.deepcopy(record)})

    def snapshot(self, working: WorkingSet, memory: EvidenceMemory) -> dict:
        rows = []
        for original in self.records.values():
            row = copy.deepcopy(original)
            row["visibility"] = [
                {"candidate_id": key, "in_working_set": key in working.candidate_ids,
                 "visible_evidence_ids": [item.evidence_id for item in memory.view()
                                          if item.candidate_id == key]}
                for key in original["party_candidate_ids"]]
            rows.append(row)
        return {"records": rows, "changes": copy.deepcopy(self.changes),
                "policy": "record_only_no_automatic_detection_or_resolution"}


@dataclass
class LoopState:
    question_id: str
    question: str
    history: CandidateHistory = field(default_factory=CandidateHistory)
    working: WorkingSet = field(default_factory=WorkingSet)
    memory: EvidenceMemory = field(default_factory=EvidenceMemory)
    conflicts: ConflictRegistry = field(default_factory=ConflictRegistry)
    traces: list[dict] = field(default_factory=list)
    document_selection_history: list[dict] = field(default_factory=list)
    stop_reason: str | None = None
    final_answer: dict | None = None

    def snapshot(self) -> dict:
        return {"question_id": self.question_id, "question": self.question,
                "candidate_history": self.history.snapshot(), "working_set": asdict(self.working),
                "evidence_memory": self.memory.snapshot(),
                "conflict_registry": self.conflicts.snapshot(self.working, self.memory),
                "document_selection_history": copy.deepcopy(self.document_selection_history),
                "stop_reason": self.stop_reason, "final_answer": self.final_answer}


def make_pool(state: LoopState, hits: Sequence[RetrievalHit], config: LoopConfig,
              turn: int, seen_before: set[str]) -> list[dict]:
    retrieved = list(dict.fromkeys(hit.candidate.candidate_id for hit in hits))
    eligible = [key for key in retrieved if config.novelty == "retrieval_batch"
                or state.history.first_seen(key) == turn]
    previous = state.working.candidate_ids
    if config.strategy == "A":
        old, new = [], eligible[:config.candidate_limit]
    else:
        new = [key for key in eligible if key not in previous]
        reserve = min(config.new_min, len(new))
        count = min(config.old_max, len(previous), config.candidate_limit - reserve)
        old = list(previous[:count])
        new = new[:config.candidate_limit - len(old)]
    ids = old + new if config.pool_order == "old_first" else new + old
    if len(ids) > config.candidate_limit or len(ids) != len(set(ids)):
        raise IdentityError("Candidate pool violated its budget/identity contract")
    return [{"position": index, "candidate_id": key,
             "allocation": "old" if key in old else "new",
             "was_previous_working": key in previous,
             "retrieved_this_turn": key in retrieved, "seen_before_turn": key in seen_before,
             "first_seen_turn": state.history.first_seen(key)}
            for index, key in enumerate(ids, start=1)]


def make_sentences(candidates: Sequence[Candidate], ports: SimulationPorts) -> tuple[Sentence, ...]:
    result = []
    for candidate in candidates:
        previous_end = 0
        for start, end in ports.split(candidate):
            if (type(start) is not int or type(end) is not int
                    or not 0 <= start < end <= len(candidate.text) or start < previous_end):
                raise IdentityError("Sentence offsets must preserve the exact original text")
            result.append(Sentence(len(result) + 1, candidate.candidate_id, start, end,
                                   candidate.text[start:end]))
            previous_end = end
    return tuple(result)


def run_simulation(question_id: str, question: str, config: LoopConfig,
                   ports: SimulationPorts, *,
                   conflict_updates: dict[int, Sequence[ConflictUpdate]] | None = None,
                   trace_sink: Callable[[dict], None] | None = None) -> LoopState:
    """Run mocked ports only. Formatting errors retain the question and raw output.

    Critical identity/backend/I/O errors propagate; no automatic retries.
    History is ingested even when a later model-format stage fails. Working Set
    and Evidence Memory are committed only after extraction validates.
    """
    if getattr(ports, "simulation", None) is not True:
        raise ValueError("This C.0 runner accepts scripted CPU simulation ports only")
    return _run_loop(question_id, question, config, ports, conflict_updates=conflict_updates,
                     trace_sink=trace_sink, mode="cpu_simulation",
                     runtime={"model_weights_loaded": False, "gpu_used": False})


def run_pipeline(question_id: str, question: str, config: LoopConfig, ports, *,
                 conflict_updates=None, trace_sink=None) -> LoopState:
    """Separate live entry sharing the tested state machine, never relabel mocked traces."""
    runtime = getattr(ports, "runtime", {})
    if (getattr(ports, "simulation", None) is not False
            or runtime != {"model_weights_loaded": True, "gpu_used": True}):
        raise ValueError("Live entry requires explicitly loaded real model ports")
    return _run_loop(question_id, question, config, ports, conflict_updates=conflict_updates,
                     trace_sink=trace_sink, mode="model_inference", runtime=runtime)


def _run_loop(question_id, question, config, ports, *, conflict_updates, trace_sink, mode, runtime):
    if not question_id or not question.strip():
        raise ValueError("Question identity and original question are required")
    state = LoopState(question_id, question)
    document_order_mode = getattr(ports, "document_order_mode", "none")
    if document_order_mode not in {"none", "per_turn"}:
        raise ValueError("Unknown reasoner document order mode")
    previous_gaps: tuple[GapItem, ...] = ()
    for turn in range(1, config.max_turns + 1):
        query = build_query(question, previous_gaps, mode=config.query_mode)
        before = state.working
        trace = {"schema_version": 1, "mode": mode, "question_id": question_id,
                 "turn": turn, "config": asdict(config), "retrieval_query": query,
                 "query_mode": config.query_mode,
                 "query_gap_items": [asdict(item) for item in previous_gaps],
                 "working_set_before": asdict(before), "working_set_proposed": None,
                 "working_set_after": asdict(before),
                 "working_set_update": {"committed": False},
                 "candidate_pool": None, "setr_selected_ids": None,
                 "extracted_evidence": None, "sufficiency": None, "gap_items": None,
                 "judge_evidence_view": None, "evidence_changes": [], "stop_reason": None,
                 **runtime}
        stage = "retrieval"
        try:
            hits = tuple(ports.retrieve(query, turn))
            trace["retrieval_hits"] = [asdict(item) for item in hits]
            if [item.rank for item in hits] != list(range(1, len(hits) + 1)):
                raise IdentityError("Retriever must preserve its complete ordered result list")
            seen_before = set(state.history.ids)
            state.history.ingest(hits, turn, query)
            for update in (conflict_updates or {}).get(turn, ()):
                state.conflicts.apply(update, state.history, turn)
            pool = make_pool(state, hits, config, turn, seen_before)
            trace["candidate_pool"] = pool
            trace["candidate_budget"] = {
                "limit": config.candidate_limit, "old_max": config.old_max,
                "new_min": config.new_min,
                "old_used": sum(item["allocation"] == "old" for item in pool),
                "new_used": sum(item["allocation"] == "new" for item in pool),
                "new_min_shortfall": max(0, config.new_min - sum(item["allocation"] == "new" for item in pool)),
                "unused_slots": config.candidate_limit - len(pool)}
            candidates = tuple(state.history.get(item["candidate_id"]) for item in pool)
            selected_ids = ()
            extracted = ()
            if candidates:
                stage = "setr"
                trace["setr_messages"] = build_setr_messages(question, candidates)
                raw = ports.select(question, candidates)
                trace["setr_raw"] = asdict(raw)
                positions, audit = parse_selection(raw, len(candidates))
                selected_ids = tuple(candidates[index - 1].candidate_id for index in positions)
                trace["setr_parser_audit"] = audit
                trace["setr_selected_ids"] = list(selected_ids)
                selected = tuple(state.history.get(key) for key in selected_ids)
                trace["working_set_proposed"] = list(selected_ids)
                stage = "extractor"
                sentences = make_sentences(selected, ports)
                trace["sentence_map"] = [asdict(item) for item in sentences]
                if sentences:
                    extractor_mode = getattr(ports, "extractor_mode", "joint")
                    if extractor_mode == "joint":
                        raw = ports.extract(question, sentences)
                        trace["extractor_raw"] = asdict(raw)
                        picked = parse_extraction(raw, sentences)
                    elif extractor_mode == "document_wise":
                        from .extractor_docwise import extract_document_wise
                        trace["extractor_mode"] = "document_wise"
                        trace["extractor_raw"] = None
                        trace["extractor_document_wise_calls"] = []
                        picked = extract_document_wise(
                            question, sentences, selected, ports,
                            trace["extractor_document_wise_calls"],
                        )
                    else:
                        raise ValueError("Unknown extractor_mode: " + repr(extractor_mode))
                    # ORACLE BRIDGE HOOK BEGIN
                    # Only used by the isolated Oracle runner.
                    # Original Pipeline is never modified.
                    oracle_hook = getattr(
                        ports, "oracle_sentence_additions", None
                    )
                    if oracle_hook is not None:
                        additions = oracle_hook(
                            question_id, turn,
                            tuple(sentences), tuple(picked)
                        )
                        if not isinstance(additions, (tuple, list)):
                            raise IdentityError(
                                "Oracle hook must return a sequence"
                            )

                        registry = {
                            item.local_id: item for item in sentences
                        }
                        if len(registry) != len(sentences):
                            raise IdentityError(
                                "Duplicate canonical Sentence IDs"
                            )

                        already = {
                            item.local_id for item in picked
                        }
                        new_ids = set()

                        for item in additions:
                            if not isinstance(item, Sentence):
                                raise IdentityError(
                                    "Oracle must return canonical Sentences"
                                )
                            if (
                                item.local_id not in registry
                                or registry[item.local_id] != item
                            ):
                                raise IdentityError(
                                    "Oracle Sentence not in current input"
                                )
                            if (
                                item.local_id in already
                                or item.local_id in new_ids
                            ):
                                raise IdentityError(
                                    "Duplicate Oracle Sentence"
                                )
                            new_ids.add(item.local_id)

                        # Preserve original selections, then append
                        # additions in canonical Sentence-map order.
                        picked = tuple(picked) + tuple(
                            item for item in sentences
                            if item.local_id in new_ids
                        )
                    # ORACLE BRIDGE HOOK END
                    extracted = tuple(Evidence.from_sentence(item, state.history.get(item.candidate_id))
                                      for item in picked)
                else:
                    trace["extractor_skipped"] = "no_sentences_from_selected_documents"
            else:
                trace["setr_skipped"] = "empty_candidate_pool"
                trace["setr_selected_ids"] = []
            working = WorkingSet(turn, selected_ids)
            changes = state.memory.update(extracted, working, config.evidence_view_policy, turn)
            state.working = working
            state.document_selection_history.append({"turn": turn, "selected_candidate_ids": list(selected_ids)})
            view = state.memory.view()
            if config.strategy == "B" and any(item.candidate_id not in selected_ids for item in view):
                raise IdentityError("Evidence from an exited document leaked into the B view")
            trace.update({"working_set_after": asdict(working),
                          "working_set_update": {
                              "committed": True,
                              "added": [key for key in selected_ids if key not in before.candidate_ids],
                              "removed": [key for key in before.candidate_ids if key not in selected_ids],
                              "retained": [key for key in selected_ids if key in before.candidate_ids]},
                          "extracted_evidence": [asdict(item) for item in extracted],
                          "evidence_view_policy": config.evidence_view_policy,
                          "evidence_changes": changes,
                          "judge_evidence_view": [asdict(item) for item in view],
                          "conflict_registry": state.conflicts.snapshot(working, state.memory)})
            stage = "judge"
            raw = ports.judge(question, view)
            trace["judge_raw"] = asdict(raw)
            verdict = parse_verdict(raw)
            # Empty evidence cannot stop the loop as "sufficient".
            if verdict.sufficient and not view:
                trace["empty_evidence_sufficiency_overridden"] = True
                sufficient, previous_gaps = False, ()
            else:
                sufficient, previous_gaps = verdict.sufficient, verdict.gap_items
            trace["sufficiency"] = sufficient
            trace["gap_items"] = [asdict(item) for item in previous_gaps]
            if sufficient or turn == config.max_turns:
                trace["decision_stop_reason"] = "sufficient" if sufficient else "max_turns"
                stage = "reasoner"
                trace["reasoner_evidence_view"] = [asdict(item) for item in view]
                mapper = getattr(ports, "answer_citation_id_map", None)
                citation_map = mapper(view) if mapper is not None else None
                if citation_map is not None:
                    trace["reasoner_citation_id_map"] = copy.deepcopy(citation_map)
                if document_order_mode == "per_turn":
                    trace["reasoner_document_selection_history"] = copy.deepcopy(state.document_selection_history)
                    raw = ports.answer(question, view,
                                       document_selection_history=copy.deepcopy(state.document_selection_history))
                else:
                    raw = ports.answer(question, view)
                trace["reasoner_raw"] = asdict(raw)
                answer = parse_answer(raw, view, citation_id_map=citation_map)
                state.final_answer = asdict(answer)
                state.stop_reason = trace["decision_stop_reason"]
        except OutputFormatError as exc:
            state.stop_reason = "invalid_" + stage + "_output"
            trace["format_error"] = str(exc)
            trace.setdefault("working_set_after", asdict(state.working))
            trace["conflict_registry"] = state.conflicts.snapshot(state.working, state.memory)
        except Exception as exc:
            trace.update({"stop_reason": "critical_" + stage + "_error",
                          "critical_error_type": type(exc).__name__})
            trace["conflict_registry"] = state.conflicts.snapshot(state.working, state.memory)
            state.traces.append(copy.deepcopy(trace))
            if trace_sink:
                trace_sink(copy.deepcopy(trace))
            raise
        trace["stop_reason"] = state.stop_reason
        state.traces.append(copy.deepcopy(trace))
        if trace_sink:
            trace_sink(copy.deepcopy(trace))
        if state.stop_reason:
            break
    return state
