import ast
import inspect
import shutil
import textwrap
from pathlib import Path

import run_classification as rc
from run_gap_selection import ExtractorGapPorts

path = Path(inspect.getfile(ExtractorGapPorts))
backup = path.with_name(
    path.name + ".pre_docwise_multicall_v1.bak"
)

source = path.read_text(encoding="utf-8")
tree = ast.parse(source)

classes = [
    n for n in tree.body
    if isinstance(n, ast.ClassDef)
    and n.name == "ExtractorGapPorts"
]
assert len(classes) == 1

methods = {
    n.name: n for n in classes[0].body
    if isinstance(n, ast.FunctionDef)
}
assert {
    "reset", "retrieve", "extract", "accept_trace"
} <= methods.keys()

assert "extractor_docwise_requests" not in source
assert not backup.exists(), "备份已存在，拒绝重复修改"

expected = {
    "reset": (
        "super().reset(question_id, question)",
        "self.extractor_messages = None",
    ),
    "retrieve": (
        "super().retrieve(query, turn)",
        "self.extractor_messages = None",
    ),
    "extract": (
        "EXTRACTOR_GAP_NOTE",
        "self.extractor_messages is not None",
    ),
    "accept_trace": (
        "supplied != recorded",
        "super().accept_trace(trace)",
    ),
}

for name, needles in expected.items():
    snippet = ast.get_source_segment(source, methods[name])
    assert all(s in snippet for s in needles), (
        name, "原版方法不符合预期，拒绝修改"
    )

replacements = {
"reset": '''
def reset(self, question_id, question):
    super().reset(question_id, question)
    self.extractor_messages = None
    self.extractor_docwise_requests = []
''',

"retrieve": '''
def retrieve(self, query, turn):
    self.extractor_messages = None
    self.extractor_docwise_requests = []
    return super().retrieve(query, turn)
''',

"extract": '''
def extract(self, question, sentences):
    mode = getattr(self, "extractor_mode", "joint")
    if mode not in {"joint", "document_wise"}:
        raise ValueError("Unknown extractor_mode: " + repr(mode))

    if (question != self.question.question or self.turn < 1
            or (mode == "joint"
                and self.extractor_messages is not None)):
        raise BASE.IdentityError(
            "提取器原问题或调用轮次不一致"
        )

    expected = (
        ADAPTER.goals_from_previous_trace(
            self.previous,
            self.question.question_id,
            self.turn,
        )
        if self.previous is not None else None
    )
    if self.context != expected:
        raise BASE.IdentityError(
            "提取器Gap必须来自同题相邻上轮Judge"
        )

    payload = [
        {
            "id": s.local_id,
            "candidate_id": s.candidate_id,
            "text": s.text,
        }
        for s in sentences
    ]

    if mode == "document_wise":
        old_ids = {
            s["id"]
            for item in self.extractor_docwise_requests
            for s in item["sentence_payload"]
        }
        ids = [s["id"] for s in payload]
        if (not ids or len(ids) != len(set(ids))
                or old_ids.intersection(ids)):
            raise BASE.IdentityError(
                "Document-wise IDs empty, duplicated or repeated"
            )

    extras = (
        {
            "MISSING INFORMATION": copy.deepcopy(self.context),
            "SELECTION INSTRUCTION": EXTRACTOR_GAP_NOTE,
        }
        if self.context and self.context["gap_items"]
        else {}
    )

    requested = _messages(
        EXTRACTOR_SYSTEM_PROMPT,
        question,
        "SENTENCES",
        payload,
        **extras,
    )
    roles = self.base.roles

    # 原版 Joint A：保持单次请求逻辑不变。
    if mode == "joint":
        self.extractor_messages = requested
        return roles.backend.generate(
            requested,
            role="extractor",
            config=roles.configs["extractor"],
        )

    # Document-wise B：逐次保存请求。
    item = {
        "sentence_payload": copy.deepcopy(payload),
        "requested_messages": copy.deepcopy(requested),
        "actual_messages": None,
        "status": "started",
    }
    self.extractor_docwise_requests.append(item)

    try:
        raw = roles.backend.generate(
            requested,
            role="extractor",
            config=roles.configs["extractor"],
        )
        item["status"] = "generated"
        return raw

    except Exception as exc:
        item["status"] = "generation_failed"
        item["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
        }
        raise

    finally:
        # 来源包装器只保存最新消息，必须逐次抓取。
        last = getattr(
            roles.backend, "last_messages", {}
        ).get("extractor")

        if last is not None:
            try:
                actual_payload = json.loads(
                    last[1]["content"]
                ).get("SENTENCES")
                if actual_payload == payload:
                    item["actual_messages"] = copy.deepcopy(last)
            except (
                ValueError, TypeError, KeyError, IndexError
            ):
                pass
''',

"accept_trace": '''
def accept_trace(self, trace):
    mode = getattr(self, "extractor_mode", "joint")

    if mode == "joint":
        # Joint A 保留原 Trace 校验。
        if self.extractor_messages is not None:
            supplied = json.loads(
                self.extractor_messages[1]["content"]
            )["SENTENCES"]
            recorded = [
                {
                    "id": s["local_id"],
                    "candidate_id": s["candidate_id"],
                    "text": s["text"],
                }
                for s in trace["sentence_map"]
            ]
            if supplied != recorded:
                raise BASE.IdentityError(
                    "提取器原句或编号与Trace不一致"
                )
            actual = getattr(
                self.base.roles.backend,
                "last_messages", {},
            ).get("extractor", self.extractor_messages)
            trace["extractor_messages"] = copy.deepcopy(actual)

    elif mode == "document_wise":
        calls = trace.get("extractor_document_wise_calls")
        records = self.extractor_docwise_requests

        if calls is None:
            if records:
                raise BASE.IdentityError(
                    "Document-wise Trace 缺少调用记录"
                )
        else:
            if len(calls) != len(records):
                raise BASE.IdentityError(
                    "Document-wise 调用数量不一致"
                )

            all_rows = [
                {
                    "id": s["local_id"],
                    "candidate_id": s["candidate_id"],
                    "text": s["text"],
                }
                for s in trace["sentence_map"]
            ]
            registry = {
                s["id"]: s for s in all_rows
            }
            if len(registry) != len(all_rows):
                raise BASE.IdentityError(
                    "sentence_map 存在重复全局ID"
                )

            seen = set()
            per_doc = []

            for core, port_record in zip(calls, records):
                rows = port_record["sentence_payload"]
                ids = [s["id"] for s in rows]

                if ids != core["allowed_global_ids"]:
                    raise BASE.IdentityError(
                        "分组ID与Pipeline Trace不一致"
                    )

                if any(
                    i not in registry or registry[i] != row
                    for i, row in zip(ids, rows)
                ):
                    raise BASE.IdentityError(
                        "分组句子内容与原Trace不一致"
                    )

                if (len(ids) != len(set(ids))
                        or seen.intersection(ids)):
                    raise BASE.IdentityError(
                        "不同文档出现重复全局ID"
                    )
                seen.update(ids)

                if set(core["candidate_ids"]) != {
                    row["candidate_id"] for row in rows
                }:
                    raise BASE.IdentityError(
                        "Candidate ID 不一致"
                    )

                actual = (
                    port_record["actual_messages"]
                    or port_record["requested_messages"]
                )
                user = json.loads(actual[1]["content"])

                if user.get("SENTENCES") != rows:
                    raise BASE.IdentityError(
                        "实际Prompt中的句子与分组不一致"
                    )

                metadata = user.get("SOURCE_METADATA")
                if metadata is not None:
                    doc_ids = {
                        d["document_id"]
                        for d in metadata.get("documents", [])
                    }
                    candidate_ids = {
                        c["candidate_id"]
                        for c in metadata.get(
                            "candidate_sources", []
                        )
                    }
                    if (
                        doc_ids != {core["document_id"]}
                        or candidate_ids != set(
                            core["candidate_ids"]
                        )
                    ):
                        raise BASE.IdentityError(
                            "SOURCE_METADATA 跨文档泄漏"
                        )

                per_doc.append({
                    "document_id": core["document_id"],
                    "status": core["status"],
                    "messages": copy.deepcopy(actual),
                })

            # 成功轮次必须完整覆盖全部输入句子。
            # 失败轮次保留部分调用记录，不掩盖原错误。
            if trace.get("extracted_evidence") is not None:
                if (
                    seen != set(registry)
                    or any(
                        c["status"] != "validated"
                        for c in calls
                    )
                ):
                    raise BASE.IdentityError(
                        "Document-wise 未完整覆盖本轮句子"
                    )

            trace["extractor_messages_by_document"] = per_doc

    else:
        raise ValueError("Unknown extractor_mode: " + repr(mode))

    trace["extractor_gap_mode"] = "full_gap_v1"
    trace["extractor_gap_context"] = copy.deepcopy(self.context)
    super().accept_trace(trace)
''',
}

lines = source.splitlines(keepends=True)

# 从后向前替换，避免 AST 原始行号发生偏移。
for name in sorted(
    replacements,
    key=lambda n: methods[n].lineno,
    reverse=True,
):
    node = methods[name]
    replacement = textwrap.indent(
        textwrap.dedent(replacements[name]).strip("\n") + "\n",
        "    ",
    )
    lines[node.lineno - 1:node.end_lineno] = (
        replacement.splitlines(keepends=True)
    )

updated = "".join(lines)

# 写入之前完成完整语法检查。
compile(updated, str(path), "exec")

shutil.copy2(path, backup)
path.write_text(updated, encoding="utf-8")

print("===== Gap Adapter 补丁安装成功 =====")
print("修改:", path)
print("备份:", backup)
print("Joint A: 原单次调用逻辑")
print("Document-wise B: 多文档调用 + 逐次Prompt记录")
print("未启动GPU")
