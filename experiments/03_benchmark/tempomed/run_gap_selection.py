#!/usr/bin/env python3
"""同10题逐项对照：Gap进入SetR／提取器；每批用卡单独批准。"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tarfile
import tomllib

ROOT = Path(__file__).resolve().parents[3]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


BASE = load('tempomed_selection_runtime', Path(__file__).with_name('run_smoke.py'))
ADAPTER_PATH = ROOT / 'experiments/02_research/07_gap_selection/preview_inputs.py'
ADAPTER = load('tempomed_gap_adapter', ADAPTER_PATH)
from medical_conflict_rag.model_ports import EXTRACTOR_SYSTEM_PROMPT, _messages
BASE_CHECK = BASE.check_gap_comparison_config
BASE_PATHS = BASE.source_paths
BASE_PORTS = BASE.ModelPorts
DEFAULT_CONFIG = 'experiments/03_benchmark/tempomed/gap_selection.toml'
PRESSURE_LIMITS = {role: {'input_limit': 32768, 'context_limit': 36864}
                   for role in ('extractor', 'judge')}
AUTHORIZATION_FIELDS = {'gpu_execution_approved', 'approved_run', 'approved_config', 'user_instruction'}
EXTRACTOR_GAP_NOTE = (
    'The following feedback describes unresolved information needs, not verified medical facts. '
    'Select supplied sentences that help resolve these needs or answer the ORIGINAL QUESTION, '
    'preserving nearby conditions and context. A need may be mistaken; do not assume a numerical '
    'definition or supporting source exists. Keep the original sentence-ID output format.'
)


class ExtractorGapPorts(ADAPTER.GapAwarePorts):
    """在第三组之上只给提取器补同题上轮Gap；其他角色仍用原实现。"""
    def reset(self, question_id, question):
        super().reset(question_id, question)
        self.extractor_messages = None
        self.extractor_docwise_requests = []

    def retrieve(self, query, turn):
        self.extractor_messages = None
        self.extractor_docwise_requests = []
        return super().retrieve(query, turn)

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


def normalized_generation(cfg):
    """仅验证时去掉精确获批的32K覆盖，不修改实际传给模型的预算。"""
    generation = dict(cfg['generation'])
    profile = cfg.get('input_budget_profile', 'original_16k')
    if profile == 'extractor_judge_32k':
        if generation.get('role_limits') != PRESSURE_LIMITS:
            raise ValueError('32K对照仅允许提取器/Judge输入32768、上下文36864')
        del generation['role_limits']
    elif profile != 'original_16k' or 'role_limits' in generation:
        raise ValueError('预算必须显式选择原16K或既定提取器/Judge 32K')
    return generation


def without_authorization(cfg):
    return {**cfg, 'runtime': {k: v for k, v in cfg['runtime'].items() if k not in AUTHORIZATION_FIELDS}}


def check_config(cfg):
    BASE_CHECK({**cfg, 'physical_gpu': 0, 'generation': normalized_generation(cfg)})
    if (cfg['physical_gpu'] != 1 or cfg.get('resume_from')
            or cfg.get('setr_gap_mode') != 'full_gap_v1' or not cfg.get('reference_run')):
        raise ValueError('第三组固定GPU1、同10原题、完整Gap检索和SetR；不续接或训练')
    extractor_mode = cfg.get('extractor_gap_mode', 'none')
    if (extractor_mode not in {'none', 'full_gap_v1'} or (extractor_mode == 'full_gap_v1'
            and cfg.get('input_budget_profile') != 'extractor_judge_32k')):
        raise ValueError('提取器Gap对照固定既定32K预算，不同时改变长度设置')


def check_reference_sources(source, reference):
    """验证原源码归档；只允许当前运行器更新及参考配置清空原授权。"""
    runner = str(Path(__file__).resolve().relative_to(ROOT))
    config_path = reference['config']['runtime']['approved_config']
    with tarfile.open(source / 'source_snapshot.tar.gz', 'r:gz') as archive:
        for rel, expected in reference['source_sha256'].items():
            archived = archive.extractfile(rel)
            if archived is None or hashlib.sha256(archived.read()).hexdigest() != expected:
                raise BASE.IdentityError('参考源码归档与原记录不一致：' + rel)
            if rel == config_path:
                current = tomllib.loads((ROOT / rel).read_text())
                if without_authorization(current) != without_authorization(reference['config']):
                    raise BASE.IdentityError('参考配置发生授权字段之外的变化')
            elif rel != runner and BASE.fingerprint(ROOT / rel)['sha256'] != expected:
                raise BASE.IdentityError('参考组冻结代码或配置变化：' + rel)


def check_reference(cfg, questions):
    """参考组可以仍在运行；只读其固定manifest，不读未冻结预测或gold。"""
    source = BASE.task.local(cfg['reference_run'], ROOT / 'artifacts/runs/03_benchmark/tempomed')
    path = source / 'manifest.json'
    reference = json.loads(path.read_text())
    profile = cfg.get('input_budget_profile', 'original_16k')
    expected_mode = 'gap_setr_comparison' if profile == 'extractor_judge_32k' else 'gap_query_comparison'
    if (reference['mode'] != expected_mode
            or reference['question_ids'] != [q.question_id for q in questions]):
        raise BASE.IdentityError('参考组类型或同题名单不一致')
    keys = ('prepared_data', 'index_output', 'question_count', 'variants', 'query_modes',
            'generation_batch_size', 'reuse_index', 'device', 'compute_dtype', 'retrieval', 'loop')
    if any(BASE.config_value(cfg, k) != BASE.config_value(reference['config'], k) for k in keys):
        raise BASE.IdentityError('第三组改变了SetR目标之外的科学参数')
    if normalized_generation(cfg) != normalized_generation(reference['config']):
        raise BASE.IdentityError('改变了原输出预算或SetR/Reasoner预算')
    if profile == 'extractor_judge_32k':
        previous = reference['config']
        status = json.loads((source / 'status.json').read_text())
        extractor_gap = cfg.get('extractor_gap_mode', 'none') == 'full_gap_v1'
        expected_profile = 'extractor_judge_32k' if extractor_gap else 'original_16k'
        if (status['state'] != 'completed' or status['questions_completed'] != 10
                or previous.get('input_budget_profile', 'original_16k') != expected_profile
                or previous.get('extractor_gap_mode', 'none') != 'none'
                or previous.get('setr_gap_mode') != cfg['setr_gap_mode']):
            raise BASE.IdentityError('参考组必须已完成；预算重跑参考16K第三组，提取器Gap参考32K第三组')
        if extractor_gap and cfg['generation'] != previous['generation']:
            raise BASE.IdentityError('提取器Gap对照不能同时修改任何输入或输出预算')
    check_reference_sources(source, reference)
    version = BASE.task.local(cfg['prepared_data'])
    if BASE.fingerprint(version / 'manifest.json') != reference['data_manifest']:
        raise BASE.IdentityError('参考数据版本变化')
    index = BASE.task.local(cfg['index_output'])
    for name, expected in reference['index_files'].items():
        if BASE.fingerprint(index / name) != expected:
            raise BASE.IdentityError('参考检索索引变化')
    return path, reference


def run(config, run_dir):
    cfg_path = BASE.task.local(config)
    cfg = tomllib.loads(cfg_path.read_text())
    BASE.shared.require_gpu_approval(cfg['runtime'], run_dir, config)
    check_config(cfg)
    path = BASE.task.local(run_dir, ROOT / 'artifacts/runs/03_benchmark/tempomed')
    path.mkdir(parents=True, exist_ok=True)
    lock = (path / 'run.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (path / 'status.json').exists(): raise FileExistsError('已有第三组记录，不自动重启')
    import os
    status = {'state': 'running', 'stage': 'preflight', 'pid': os.getpid(),
        'started_at': datetime.now(timezone.utc).isoformat(), 'questions_completed': 0,
        'questions_total': 10, 'physical_gpu': 1, 'setr_gap_mode': 'full_gap_v1',
        'extractor_gap_mode': cfg.get('extractor_gap_mode', 'none'),
        'input_budget_profile': cfg.get('input_budget_profile', 'original_16k'),
        'training': False, 'automatic_retry': False}
    BASE.write_json(path / 'status.json', status)
    try:
        BASE.task.verify_files(BASE.task.local(cfg['prepared_data']))
        questions = BASE.read_gap_comparison_questions(cfg)
        reference_path, reference = check_reference(cfg, questions)
        reference_files = [reference_path, reference_path.parent / 'source_snapshot.tar.gz']
        if cfg.get('input_budget_profile') == 'extractor_judge_32k':
            reference_files += [reference_path.parent / 'full_gap_v1' / name for name in
                               ('manifest.json', 'status.json', 'predictions.jsonl', 'traces.jsonl',
                                'model_calls.jsonl', 'states.jsonl')]
        code = list(dict.fromkeys([*BASE_PATHS(cfg_path), Path(__file__).resolve(), ADAPTER_PATH]))
        manifest = {'mode': 'gap_setr_comparison', 'config': cfg,
            'question_ids': [q.question_id for q in questions], 'selection_uses_gold': False,
            'data_manifest': reference['data_manifest'], 'index_files': reference['index_files'],
            'source_sha256': {str(p.relative_to(ROOT)): BASE.fingerprint(p)['sha256'] for p in code},
            'reference_manifest': {'path': str(reference_path.relative_to(ROOT)),
                                   **BASE.fingerprint(reference_path)},
            'reference_files': {str(p.relative_to(ROOT)): BASE.fingerprint(p) for p in reference_files},
            'input_budget_profile': cfg.get('input_budget_profile', 'original_16k'),
            'extractor_gap_mode': cfg.get('extractor_gap_mode', 'none'),
            'extractor_gap_note': (EXTRACTOR_GAP_NOTE if cfg.get('extractor_gap_mode') == 'full_gap_v1' else None),
            'setr_goal_note': ADAPTER.GOAL_NOTE, 'bge_query_mode': 'full_gap_v1',
            'raw_labels_visible_to_models': False, 'training': False}
        BASE.write_json(path / 'manifest.json', manifest)
        with tarfile.open(path / 'source_snapshot.tar.gz', 'x:gz') as archive:
            for p in code: archive.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
        # 仅当前进程装配适配器；磁盘上的共享运行器/核心代码保持原字节。
        BASE.check_gap_comparison_config = check_config
        BASE.source_paths = lambda _: code
        wrapper = ExtractorGapPorts if cfg.get('extractor_gap_mode') == 'full_gap_v1' else ADAPTER.GapAwarePorts
        BASE.ModelPorts = lambda *args, **kwargs: wrapper(BASE_PORTS(*args, **kwargs))
        BASE.run_pipeline = ADAPTER.run_gap_pipeline
        status['stage'] = 'full_gap_v1'; BASE.write_json(path / 'status.json', status)
        BASE.run(config, run_dir, comparison_arm='full_gap_v1')
        worker = json.loads((path / 'full_gap_v1/status.json').read_text())
        if worker['state'] != 'completed': raise BASE.IdentityError('Gap对照未完整结束')
        status['questions_completed'] = worker['questions_completed']
        check_reference(cfg, questions)
        if any(BASE.fingerprint(ROOT / rel) != expected for rel, expected in manifest['reference_files'].items()):
            raise BASE.IdentityError('运行期间参考组原始记录变化')
        files = [path / 'full_gap_v1' / n for n in
                 ('predictions.jsonl', 'traces.jsonl', 'model_calls.jsonl', 'states.jsonl')]
        frozen = {p: BASE.fingerprint(p) for p in files}
        ids = {q.question_id for q in questions}
        labels = [r for r in BASE.read_rows(BASE.task.local(cfg['prepared_data']) / 'evaluation/labels.jsonl')
                  if r['question_id'] in ids]
        predictions = BASE.merge_predictions(questions, [BASE.read_rows(files[0])])
        score = BASE.task.score_rows(labels, predictions)
        summary = BASE.summarize_gap_traces(BASE.read_rows(files[1]))
        profile = cfg.get('input_budget_profile', 'original_16k')
        arm = 'full_gap_setr_extractor_v1' if cfg.get('extractor_gap_mode') == 'full_gap_v1' else 'full_gap_setr_v1'
        print(f'[score] {arm}/{profile}: {score["counts"]}; ACC={score["accuracy"]:.2%}; n=10', flush=True)
        print(f'[loop] {dict(summary)}', flush=True)
        if any(BASE.fingerprint(p) != before for p, before in frozen.items()):
            raise BASE.IdentityError('计分期间第三组原记录变化')
        status.update(state='completed', stage='finished')
    except BaseException as exc:
        (path / 'STOP').touch()
        status.update(state='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        worker_path = path / 'full_gap_v1/status.json'
        if worker_path.exists():
            status['questions_completed'] = json.loads(worker_path.read_text())['questions_completed']
        status['finished_at'] = datetime.now(timezone.utc).isoformat()
        BASE.write_json(path / 'status.json', status)
        lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    parser.add_argument('--run-dir')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check:
        cfg = tomllib.loads(BASE.task.local(args.config).read_text()); check_config(cfg)
        BASE.task.verify_files(BASE.task.local(cfg['prepared_data']))
        questions = BASE.read_gap_comparison_questions(cfg); check_reference(cfg, questions)
        print('CPU准备通过：同10原题，GPU1；完整Gap进入BGE与SetR，'
              + '预算=' + cfg.get('input_budget_profile', 'original_16k'))
        print('SetR与Reasoner预算、所有输出预算不变；提取器Gap=' + cfg.get('extractor_gap_mode', 'none'))
        print('未加载模型或访问GPU；实际运行检查本批明确授权。')
    elif args.run_dir:
        run(args.config, args.run_dir)
    else:
        parser.error('运行需要--run-dir')
