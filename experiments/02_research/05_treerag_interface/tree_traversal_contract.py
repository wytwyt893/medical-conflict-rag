#!/usr/bin/env python3
"""CPU contract prototype of TreeRAG paper Algorithm 1's supplied-index traversal.

No author repository is asserted. This exercises supplied group/leaf lookups and
an explicit intent flag; it does NOT implement LLM Tree-Chunking, intent prediction,
title-prefixed embedding, the paper's reranker, or a complete TreeRAG retriever.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from medical_conflict_rag.contracts import IdentityError
from medical_conflict_rag.data import load_inputs


class SuppliedTreeIndex:
    def __init__(self, group_leaves):
        self.group_leaves = {group: tuple(leaves) for group, leaves in group_leaves.items()}
        self.leaf_group = {}
        if not self.group_leaves:
            raise IdentityError("A supplied tree index must be nonempty")
        for group, leaves in self.group_leaves.items():
            if not group or not leaves or len(set(leaves)) != len(leaves):
                raise IdentityError("Groups need distinct, nonempty supplied leaves")
            for leaf in leaves:
                if not leaf or leaf in self.group_leaves or leaf in self.leaf_group:
                    raise IdentityError("Ambiguous group/leaf identity or multiple immediate groups")
                self.leaf_group[leaf] = group

    def traverse(self, initial_ids, *, summarization_intent):
        if type(summarization_intent) is not bool:
            raise ValueError("Fixture intent must be an explicit boolean")
        if len(set(initial_ids)) != len(initial_ids):
            raise IdentityError("Initial retrieval IDs must be distinct")
        known = set(self.group_leaves) | set(self.leaf_group)
        if not set(initial_ids) <= known:
            raise IdentityError("Unknown initial node; never guess its siblings")
        if not summarization_intent:
            return tuple(initial_ids), {"intent": False, "branch": "unchanged_initial_nodes", "expansions": []}
        final, events = [], []
        for node in initial_ids:
            group = node if node in self.group_leaves else self.leaf_group[node]
            leaves = self.group_leaves[group]
            events.append({"initial_node": node, "supplied_immediate_group": group, "expanded_leaves": list(leaves)})
            for leaf in leaves:
                if leaf not in final:
                    final.append(leaf)
        return tuple(final), {"intent": True, "branch": "supplied_group_leaf_union", "expansions": events,
            "ordering": "first_encounter_fixture_order_paper_reranking_not_implemented"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if not output.is_relative_to(ROOT / "artifacts/runs") or output.exists():
        raise ValueError("Use a new project run directory")
    corpus, _ = load_inputs(ROOT / "artifacts/data/prepared/cpgqa_engineering_v1/inputs")
    groups = {}
    for item in corpus.values():
        path = item.candidate.source.section_path
        group = "fixture:section:" + hashlib.sha256(json.dumps(path).encode()).hexdigest()[:12]
        groups.setdefault(group, []).append(item.candidate.candidate_id)
    index = SuppliedTreeIndex(groups)
    first_group = next(iter(groups))
    initial = [groups[first_group][0]]
    ordinary, ordinary_trace = index.traverse(initial, summarization_intent=False)
    expanded, expanded_trace = index.traverse(initial, summarization_intent=True)
    assert ordinary == tuple(initial) and set(expanded) == set(groups[first_group])
    output.mkdir(parents=True)
    result = {"status": "paper_supplied_index_control_flow_fixture_passed", "source_paper": "https://aclanthology.org/2025.findings-acl.20.pdf",
        "source_section": "Algorithm 1", "fixture_basis": "existing_cpgqa_section_metadata_not_llm_tree_chunking",
        "groups": len(groups), "initial_nodes": initial, "ordinary_nodes": ordinary,
        "expanded_source_ids": expanded, "ordinary_trace": ordinary_trace, "expanded_trace": expanded_trace,
        "needs_expanded_pool_budget_and_reranking_policy": len(expanded) > 20,
        "setr_called": False, "official_author_repository_reproduced": False,
        "clinical_tree_constructed": False, "structure_invariant_method_implemented": False,
        "gpu_used": False, "model_weights_loaded": False,
        "entry_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key not in {"expanded_source_ids", "expanded_trace"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
