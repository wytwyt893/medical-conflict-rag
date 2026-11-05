#!/usr/bin/env python3
"""Exercise fixed upstream retrieval functions with an in-memory fake database.

Verified AST function nodes are compiled directly with their original filename;
upstream modules/import side effects are never executed. No database, API, model,
credential, or GPU is accessed. This is a contract check, not full reproduction.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
UPSTREAM = ROOT / "third_party/Medical-Graph-RAG-checkout"
REVISION = "d8040c7485ffbc74ef3cce07492beabb68ae150b"
EXPECTED_BLOBS = {"utils.py": "411b264b68d5363722147843c969f5b3ec068ed9",
                  "retrieve.py": "3c1a50eb96ef9d57b6f6cecab66a394d7f8695aa"}


def verified_functions(filename, selected):
    path = UPSTREAM / filename
    content = path.read_bytes()
    blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    if blob != EXPECTED_BLOBS[filename]:
        raise ValueError("Pinned upstream function file changed")
    module = ast.parse(content, filename=str(path))
    nodes = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name in selected]
    if {node.name for node in nodes} != set(selected):
        raise ValueError("Expected upstream functions not found")
    if any(isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal))
           for function in nodes for node in ast.walk(function)):
        raise ValueError("Unexpected function import/global side effect")
    return compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), blob


class FakeDatabase:
    def __init__(self, records):
        self.records = records
        self.calls = []

    def query(self, statement, parameters=None):
        self.calls.append({"statement": statement, "parameters": parameters})
        if any(word in statement for word in ("DELETE", "CREATE", "MERGE", "SET ", "mergeNodes")):
            raise ValueError("Only mocked read queries are permitted in this contract exercise")
        return self.records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if not output.is_relative_to(ROOT / "artifacts/runs") or output.exists():
        raise ValueError("Use a new project run directory")
    env = {}
    code, utils_blob = verified_functions("utils.py", ["ret_context", "link_context", "find_index_of_largest"])
    exec(code, env)
    code, retrieve_blob = verified_functions("retrieve.py", ["seq_ret"])
    # Local stubs are explicit. No original OpenAI client/module is imported.
    ratings = iter(["not similar", "very similar"])
    env.update(sys_p="Fixture prompt; no model is called", call_llm=lambda *_: next(ratings))
    exec(code, env)
    summary_db = FakeDatabase([{"s.content": ["Fixture summary A"], "s.gid": "fixture:graph:A"},
                               {"s.content": ["Fixture summary B"], "s.gid": "fixture:graph:B"}])
    gid = env["seq_ret"](summary_db, ["Fixture query summary"])
    assert gid == "fixture:graph:B"
    relation_db = FakeDatabase([{"NodeId1": "Entity_A", "relType": "RELATION", "NodeId2": "Entity_B"}])
    context = env["ret_context"](relation_db, gid)
    assert context == ["Entity_ARELATIONEntity_B"]
    reference_db = FakeDatabase([{"NodeId1": "Entity_A", "Mid": "ReferenceEntity",
        "ReferenceType": "REFERENCE", "Connections": [{"RelationType": "ASSOCIATED_WITH", "Oid": "Entity_C"}]}])
    links = env["link_context"](reference_db, gid)
    assert len(links) == 1 and "ReferenceEntity" in links[0]
    assert relation_db.calls[0]["parameters"] == {"gid": gid}
    assert reference_db.calls[0]["parameters"] == {"gid": gid}
    result = {"status": "upstream_function_contract_checks_passed_with_mocks", "revision": REVISION,
        "upstream_files": {"utils.py": utils_blob, "retrieve.py": retrieve_blob},
        "source_functions": ["seq_ret", "find_index_of_largest", "ret_context", "link_context"],
        "source_imports_executed": False, "pure_function_nodes_executed": True,
        "real_database_connected": False, "external_api_called": False, "gpu_used": False,
        "official_end_to_end_reproduction": False, "real_clinical_graph_built": False,
        "mock_outputs": {"seq_ret": gid, "ret_context": context, "link_context": links},
        "observed_boundary": {"retrieval_unit": "gid_of_summary_graph",
            "returned_context": "derived_entity_relation_strings",
            "original_source_text_or_span_returned": False,
            "candidate_adapter_needs_build_time_original_source_anchors": True},
        "mock_query_calls": summary_db.calls + relation_db.calls + reference_db.calls,
        "entry_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    output.mkdir(parents=True)
    (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "mock_query_calls"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
