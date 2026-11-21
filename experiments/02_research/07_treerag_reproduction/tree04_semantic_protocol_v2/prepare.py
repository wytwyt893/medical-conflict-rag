#!/usr/bin/env python3
"""Read-only legacy replay and a locked 8-row/6-call compact-protocol plan."""
from __future__ import annotations

import argparse
from collections import Counter
from importlib import import_module
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
G = import_module('experiments.02_research.07_treerag_reproduction.tree04_semantic_protocol_v2.protocol')
P = G.P
OLD = ROOT/'artifacts/runs/02_research/07_treerag_reproduction/tree04_semantic_audit_v1_20261121_01'
DEFAULT = OLD.parent/'tree04_protocol_v2_20261121_02'


def rows(path):
    return P.read_rows(path)


def replay(old=OLD):
    units = {u['unit_id']:u for u in rows(old/'evidence_units.jsonl')}
    jobs = rows(old/'model_jobs.jsonl')
    calls = rows(old/'qwen_smoke_01/model_calls.jsonl')
    legacy = rows(old/'qwen_smoke_01/per_unit_validation.jsonl')
    statuses = {r['unit_id']:r['status'] for r in legacy}
    result = []
    for job, call in zip(jobs, calls):
        raw = call.get('raw')
        if raw is None:
            continue
        if raw['finish_reason'] == 'length':
            result += [dict(unit_id=uid, call=call['call'], old_status=statuses[uid],
                primary='truncated', replay_acceptance=False, errors=[dict(category='truncated', code='finish_reason_length')])
                for uid in job['unit_ids']]
            continue
        payload = P.strict_json(G.V1.RawOutput(**raw))
        counts = Counter(r.get('unit_id') for r in payload['units'])
        if set(counts) != set(job['unit_ids']) or any(n != 1 for n in counts.values()):
            raise ValueError('Legacy identity mismatch; manual diagnosis required')
        for row in payload['units']:
            uid = row['unit_id']; item = G.legacy_row(row, units[uid])
            cats = {e['category'] for e in item['errors']}
            primary = next((s for s in ('semantic_assignment', 'evidence', 'protocol') if s in cats), 'lexical_or_representation_only')
            result.append(dict(unit_id=uid, call=call['call'], old_status=statuses[uid],
                primary=primary, replay_acceptance=not item['errors'], **item,
                old_row=row))
    diagnosed = {r['unit_id'] for r in result}
    for i, job in enumerate(jobs):
        for uid in job['unit_ids']:
            if uid not in diagnosed:
                result.append(dict(unit_id=uid, call=i+1, old_status='timeout' if i < len(calls) else 'not_executed',
                    primary='timeout' if i < len(calls) else 'not_executed', replay_acceptance=False, errors=[]))
    if len(result) != 106 or len({r['unit_id'] for r in result}) != 106:
        raise ValueError('Lost or double-counted recommendation row')
    return result, units, calls


def select_units(units, replayed):
    candidates = [u for u in units.values() if u['kind'] == 'table_recommendation']
    criteria = [
        ('topic_anchor_missing', lambda u:u['document_id']=='pubmed:33068941' and u.get('population',{}).get('value')=='Any patient'),
        ('who_and_risk_wrong_field', lambda u:'Uninfected cancer patients (WHO 0)' in u['evidence_quote']),
        ('who_not_severity', lambda u:'Ambulatory cancer patients' in u['evidence_quote']),
        ('spelling_and_no_oxygen', lambda u:'no oxygen therapy (WHO 3)' in u['evidence_quote']),
        ('oxygen_contrast', lambda u:'oxygen therapy (WHO 4–7)' in u['evidence_quote']),
        ('excluded_sample_types', lambda u:'other than nasopharyngeal sample and saliva' in u['evidence_quote']),
        ('duration_condition', lambda u:'more than 7-day onset' in u['evidence_quote']),
        ('negative_and_risk_control', lambda u:'asymptomatic patients ≥12' in u['evidence_quote'] and 'without risk factors' in u['evidence_quote']),
    ]
    chosen = []; seen = set(); by_id = {r['unit_id']:r for r in replayed}
    for reason, condition in criteria:
        found = next((u for u in candidates if condition(u) and u['equivalence_id'] not in seen), None)
        if found is None:
            raise ValueError('Cannot select actual input row: '+reason)
        chosen.append(dict(unit_id=found['unit_id'], selection_reason=reason,
            previous_status=by_id[found['unit_id']]['old_status'], previous_call=by_id[found['unit_id']]['call'],
            document_id=found['document_id'], row_number=found['row_number'], equivalence_id=found['equivalence_id'],
            human_verified=False, selection_is_diagnostic_not_gold=True))
        seen.add(found['equivalence_id'])
    return chosen


def verify_history(old=OLD):
    manifest = json.loads((old/'cpu_preparation_manifest.json').read_text())
    original_records = manifest['files'] + manifest['code'] + manifest['logical_freeze']
    P.verify(original_records)
    paths = list(old.rglob('*'))
    records = original_records + [P.record(p) for p in paths if p.is_file()]
    # Include the real original files, not just a hash of the manifest describing them.
    return list({r['path']:r for r in records}.values())


def prepare(output=DEFAULT, old=OLD):
    protected = verify_history(old)
    replayed, units, calls = replay(old)
    chosen = select_units(units, replayed)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(P.model_path('qwen3_4b_instruct_2507'), local_files_only=True, trust_remote_code=False)
    ntext = lambda text:len(tok.encode(text, add_special_tokens=False))
    jobs=[]
    for size in (2,4):
        for start in range(0,len(chosen),size):
            batch = [units[x['unit_id']] for x in chosen[start:start+size]]
            messages = G.messages(batch)
            count = len(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
            jobs.append(dict(job_id=f'rows{size}_{start//size+1:02}', rows_per_call=size,
                unit_ids=[u['unit_id'] for u in batch], messages=messages, input_tokens=count,
                max_new_tokens=512*size, input_limit=16384, context_limit=20480))
    # Cost-only serialization preserves ALL legacy assertions, including rejected ones.
    # Missing fields represented as unknown here ONLY to estimate the native output length.
    # These fixtures are NEVER accepted as replay/model output or sent to a model.
    costs=[]; templates=[]
    for r in replayed:
        if 'row' not in r:
            continue
        compact = json.loads(json.dumps(r['row']))
        compact['unknown_fields'] += [f for f in r['legacy_undeclared_fields']]
        old_text=json.dumps(r['old_row'],ensure_ascii=False,indent=2)
        new_text=json.dumps(compact,ensure_ascii=False,separators=(',',':'))
        costs.append(dict(unit_id=r['unit_id'], old_pretty_tokens=ntext(old_text),
            old_compact_tokens=ntext(json.dumps(r['old_row'],ensure_ascii=False,separators=(',',':'))),
            v2_cost_fixture_tokens=ntext(new_text), medical_correctness=None))
        templates.append(dict(unit_id=r['unit_id'], purpose='COST_ONLY_NOT_MODEL_OUTPUT_NOT_ACCEPTED',row=compact))
    diagnosed44=[r for r in replayed if r['old_status'] in ('rejected','needs_review_not_automatically_grouped')]
    if len(diagnosed44)!=44:
        raise ValueError('Expected exactly 44 rejected/pending records')
    categories=Counter(r['primary'] for r in diagnosed44)
    overlaps={cat:sum(any(e['category']==cat for e in r['errors']) for r in diagnosed44)
              for cat in ('protocol','semantic_assignment','evidence')}
    error_fields=Counter((e['category'],e['code'],e.get('field','')) for r in diagnosed44 for e in r['errors'])
    summary=dict(total_recommendations=106, legacy_status_counts=dict(Counter(r['old_status'] for r in replayed)),
        fully_parseable_rows=len(costs), rejected_or_pending=44,
        mutually_exclusive_primary=dict(categories), overlapping_categories=overlaps,
        priority_order=['semantic_assignment','evidence','protocol','lexical_or_representation_only'],
        all44_replay_passing=sum(r['replay_acceptance'] for r in diagnosed44),
        old8_replay_passing=sum(r['replay_acceptance'] for r in replayed if r['old_status']=='source_reference_valid_semantics_pending'),
        replay_pass_is_not_native_v2_generation=True, medical_accuracy=None,
        error_field_counts=[dict(category=c,code=code,field=f,count=n) for (c,code,f),n in error_fields.items()],
        lexical_normalizations=sum(len(r.get('normalizations',[])) for r in replayed),
        native_v2_gpu_calls=0, api_calls=0, model_weight_loads=0,
        tokenizer_only=True, shared_schema_validator='existing standard-library subset; only supported keywords used')
    # Preserve the old first-error classification separately from the new full scan.
    old_ds=rows(old/'qwen_smoke_01/per_unit_validation.jsonl')
    summary['old_first_error_counts']=[dict(reason=list(key),count=count) for key,count in Counter(
        tuple(d['reasons']) for d in old_ds if d['status'] in ('rejected','needs_review_not_automatically_grouped')).items()]
    cost_summary=dict(rows=len(costs), old_pretty_tokens=sum(r['old_pretty_tokens'] for r in costs),
        old_compact_tokens=sum(r['old_compact_tokens'] for r in costs),
        v2_cost_fixture_tokens=sum(r['v2_cost_fixture_tokens'] for r in costs),
        max_fixture_tokens_per_row=max(r['v2_cost_fixture_tokens'] for r in costs),
        measured_v1_output_tokens=sum(c.get('output_tokens') or 0 for c in calls),
        note='Serialization estimate, NOT a prediction of new Qwen verbosity or semantic quality. Cost fixtures are not prompts or accepted records.')
    plan=dict(gpu_approved=False, api_approved=False, automatic_retry=False, lora=None,
        model='qwen3_4b_instruct_2507', revision='cdbee75f17c01a7cc42f958dc650907174af0554',
        unique_rows=8, row_presentations=16, max_calls=6, generation_batch_size=1,
        rows_per_call=[2,4], input_limit=16384, context_limit=20480,
        max_output_tokens=sum(j['max_new_tokens'] for j in jobs),
        input_tokens=sum(j['input_tokens'] for j in jobs),
        max_input_tokens=max(j['input_tokens'] for j in jobs),
        max_new_tokens_by_rows={'2':1024,'4':2048},
        compute_dtype='bfloat16',attention='sdpa',do_sample=False,
        gpu='one strictly idle A100 80GB, GPU0 or GPU1; 0MiB/0%/no compute processes twice 30s apart',
        expected_active_minutes=[5,10], hard_limit_seconds=900,
        estimated_from_v1_decode_tokens_per_second=round(40156/sum(c['elapsed_seconds'] for c in calls if c.get('raw')),2),
        memory_estimate='about 9–12 GiB from old observed peak 8.81GiB; new peak must be measured, not guaranteed',
        constraints=['no full106','no embedding','no retrieval','no reranker','no SetR QA','no API','no LoRA or training'],
        comparison='same8 rows in same order; fixed prompt/schema/512 output tokens per row; 4 calls of2 vs2 calls of4; one-pass engineering contrast, no causal quality claim',
        acceptance=['all8 IDs accounted for in each arm, no silent loss', 'no truncation/timeout; token/time/memory saved',
                    'schema field pairing consistent; zero fabricated or cross-unit references',
                    'no severity/performance inference from WHO number',
                    'unknown and missing counted separately; no unsupported conditions silently removed',
                    'manual source/condition review; medical accuracy remains NA until annotated'],
        full_t3_gate='A new user decision and GPU batch approval are required; this plan never launches full106.')
    if any(j['input_tokens']>j['input_limit'] or j['input_tokens']+j['max_new_tokens']>j['context_limit'] for j in jobs):
        raise ValueError('Planned prompt exceeds budget')
    output.mkdir(parents=True,exist_ok=False)
    P.write_json(output/'schema_before.json',G.V1.output_schema())
    P.write_json(output/'schema_after.json',G.output_schema())
    P.write_rows(output/'legacy_regression.jsonl',replayed)
    P.write_rows(output/'rejected44_diagnostics.jsonl',diagnosed44)
    P.write_rows(output/'smoke_selection.jsonl',chosen)
    P.write_rows(output/'model_jobs.jsonl',jobs)
    P.write_rows(output/'cost_fixtures.jsonl',templates)
    P.write_rows(output/'cost_per_row.jsonl',costs)
    P.write_json(output/'regression_summary.json',summary)
    P.write_json(output/'token_cost_estimate.json',cost_summary)
    P.write_json(output/'gpu_plan.json',plan)
    report=make_report(summary,cost_summary,plan,chosen,len(protected))
    (output/'protocol_repair_audit.md').write_text(report)
    P.verify(protected)
    code=[P.record(p) for p in Path(__file__).parent.glob('*.py')]
    code.append(P.record(ROOT/'tests/research/test_tree_compact_protocol.py'))
    files=[P.record(p) for p in output.iterdir() if p.is_file()]
    P.write_json(output/'manifest.json',dict(source_directory=str(old.relative_to(ROOT)), protected_history=protected,
        files=files,code=code,historical_files_unchanged=True, GPU_calls=0, API_calls=0))
    P.write_json(output/'gpu_approval.json',dict(gpu_approved=False,closed=False,
        manifest_sha256=P.fingerprint(output/'manifest.json')['sha256'],
        reason='CPU preparation only; a new six-call GPU batch requires explicit user approval'))
    return summary,cost_summary,plan


def make_report(s,c,p,chosen,protected_count):
    """One concise result report; all detailed rows stay in auditable JSONL."""
    before=s['old_first_error_counts']
    first_errors='\n'.join(f'| {r["count"]} | `{r["reason"][0]}` |' for r in before)
    selections='\n'.join(f'| `{r["unit_id"]}` | {r["document_id"]} / Row {r["row_number"]} | {r["selection_reason"]} | {r["previous_status"]} |' for r in chosen)
    return f'''# Tree04 T3：协议修复与下一轮小测准备

本轮只做CPU：旧106行逐条有状态，旧44条没有因“修格式”而变成医学正确。新版Qwen尚未调用。

## 1. 修了什么，没改什么

原代码 `tree04_semantic_audit_v1/grouping.py` 原样保留。新增 `tree04_semantic_protocol_v2/`，Schema、Prompt的枚举及Parser都从同一份 `FIELDS` 生成；原文校验继续独立执行。

| 项目 | V1真实实现 | V2独立协议 |
|---|---|---|
| 字段和值 | 全局value枚举，Schema允许错配；Parser另查配对 | 每个字段有自己的value枚举，Schema即拒绝WHO→severity等错配 |
| 输出条件 | dimension/value/span_ids数组 | conditions按字段命名，value＋行内短refs |
| 来源 | 完整unit前缀在每个引用中反复输出；另附document_id等输入 | 只输出一次原unit_id及C1/T1等短引用；CPU恢复原文、Chunk、XML node_path |
| unknown | Prompt要求省略，模型却常写unknown；不一致 | unknown_fields明确列出“当前未能确定”；不是论文没写 |
| not_applicable | 没有独立协议 | 仅原文明确写not applicable/N/A时可用，必须引用；不能由缺失推断 |
| 缺失 | 和未知容易混淆 | 未进入任何状态的字段为missing_output_field，拒收并保留原因 |
| null | 没有明确可用表示 | 不是合法observed value；用unknown_fields，不自动补null |
| WHO/体能状态 | 旧模型把WHO塞进clinical_severity | who_scale保留原编号；performance_status独立，须明确WHO performance status/ECOG原句；不由数字推断 |
| 拼写 | hospitalized唯一合法，hospitalised被拒 | 仅hospitalised→hospitalized、WHO数字间横线排版规范化；记录before/after；不搬字段 |
| 接收 | 每行独立，但旧首错掩盖后续问题 | 每行独立，尽量收集全部错误；通过后CPU附来源，human_verified仍false |

原文33068941第88号BioC passage标题是“Treatment Recommendations for cancer patients with COVID-19 by WHO Ordinal Scale Patient State.”（原offset41424）。本小库的WHO编号不能冒充WHO体能状态。这里仅据已存原文记录量表身份，**不自动推导任何严重程度**。

Schema负责类型、枚举、必填键；跨字段状态互斥、unit/ref身份和原文支持由Parser/Validator做运行时检查。所有这些规则写入Prompt并共享字段表；没有声称JSON Schema独自验证医学含义。现后端仍为生成后校验，**未启用约束解码**。

## 2. 44条为什么拒收

旧程序只记录“碰到的第一处错误”，互斥计数如下，合计44：

| 条数 | 旧首个错误（原样） |
|---:|---|
{first_errors}

其中23条对应hospitalised拼写；8条value错误对应把cancer_patients放setting；1条dimension错误为额外population字段。9条显式配对错误，以及3条主题引用不支持。首错不是完整错因。

完整扫描后：

| 分类 | 行数 | 人话解释 |
|---|---:|---|
| 主题引用未能支持标签 | 44/44 | 主题写在栏目标题里，模型引用C1—C6却没有引用真正的主题标题。不能替模型补上T1后声称它正确 |
| 同时有字段/概念错放 | 41/44 | 比如with_risk放infection_status、WHO编号放clinical_severity；另有cancer_patients当就诊场景 |
| 仅剩引用问题、未发现上述错放 | 3/44 | 主题可能有出处，但当前模型引用没有给对 |
| 确定性拼写规范化 | {s['lexical_normalizations']}处 | 可以修复表示；与上面行数重叠，不是额外23条被救回 |
| 规范化后新增可接收旧行 | {s['all44_replay_passing']}/44 | 还有真实字段/来源问题，不能放宽检查 |

41和44是重叠标签，不相加。互斥主因按“字段错放优先，其次引用”划分为41＋3；这只是排查顺序，不证明41条医学理解全错。额外缺少症状/风险等明确原文依据的情况见 `rejected44_diagnostics.jsonl` 的全部errors。

旧8条来源检查通过的记录在保守回放中仍为{s['old8_replay_passing']}条；旧遗漏字段只标undeclared，不自动升级explicit unknown。该回放不是V2真实生成。

106行的整体状态仍为：8接口/来源通过、44拒收/待审、32所在批次截断、8调用超时、14未执行。截断不补括号、不拼造剩余行；超时与未执行没有可恢复的生成正文。医学准确率/Recall仍NA。

## 3. 精简能省多少

以下对52条完整可解析旧输出做**同内容序列化成本估计**，保留其中错误断言；不是新模型成绩。为估算新协议长度，成本样例把未声明字段占位为unknown，但这些样例不会进入模型Prompt、接收结果或医学统计。

| 52行合计 | Token | 比较说明 |
|---|---:|---|
| 旧结构，带缩进序列化 | {c['old_pretty_tokens']:,} | 约{c['old_pretty_tokens']/52:.0f}/行 |
| 旧结构，仅压紧JSON | {c['old_compact_tokens']:,} | 区分“去空格”和“简化协议”的收益 |
| 新短引用结构，成本样例 | {c['v2_cost_fixture_tokens']:,} | 约{c['v2_cost_fixture_tokens']/52:.0f}/行；最长{c['max_fixture_tokens_per_row']} |

新结构较旧带缩进约省{100*(1-c['v2_cost_fixture_tokens']/c['old_pretty_tokens']):.1f}%，较旧紧凑结构约省{100*(1-c['v2_cost_fixture_tokens']/c['old_compact_tokens']):.1f}%。实际Qwen可能更啰嗦或仍输出错误，须由新Smoke实测。旧40156输出token还包括4批截断，不能与52行成本样例直接算同分母提速。

## 4. 下一批：8行，2行/4行对照（未批准、未启动）

| 原稳定ID | 来源/原表行 | 选择理由（仅审计，不送入Prompt） | 旧状态 |
|---|---|---|---|
{selections}

8行具有不同equivalence_id，不拿重复表行充数。覆盖旧正常对照、错配/引用、unknown、否定/排除条件及旧截断批次中的行。所有Prompt仅含当前推荐原文、scope cell与固定协议；不含错误答案、审计目标标签或期望分类。

真实8行没有明确WHO/ECOG体能状态表达，该字段目前只有模拟CPU测试覆盖；不据此声称真实模型已掌握体能状态分类。

| 预算 | 设定 |
|---|---|
| 调用数 | 同8行：每次2行×4次，再每次4行×2次；共6次、16行次 |
| 模型 | 原Qwen3-4B-Instruct-2507，原固定revision，无LoRA |
| GPU | GPU0/1任一单张A10080GB；0MiB/0%/无进程，间隔30秒两次 |
| 推理 | batch1、BF16、SDPA、greedy；这里2/4指同Prompt行数，不是GPU batch2/4 |
| 输入/总上下文 | 16384 / 20480；实际输入共{p['input_tokens']:,}，最长{p['max_input_tokens']:,}token |
| 输出 | 2行1024、4行2048，固定每行512；总输出硬预算8192 |
| 时间 | 预计5—10分钟活动时间，硬上限15分钟；等卡/文件校验另计；依据旧约{p['estimated_from_v1_decode_tokens_per_second']}token/s估算，不保证 |
| 显存 | 旧已测allocated8.81GiB，新粗估9—12GiB；须记录真实allocated/reserved |
| 失败处理 | 普通格式/证据错误逐行留存；OOM、超时、设备/身份/I/O关键错误停止，不自动重启 |
| 排除范围 | 不重跑106行，不编码/检索/重排/SetR问答/API/微调 |

比较每臂的8行ID覆盖、Schema合法、原文支持、missing/unknown、截断、Token、耗时和显存；逐行接收同时保存原始输出。固定顺序会有预热与上下文影响，本轮只能作工程小测，不能把微小分差当稳定语义收益。

## 5. 进入完整T3前的验收条件

1. 两种行数均不丢ID、不截断、不超时；字段错配、虚构ID和跨行引用得到准确拒收。
2. 每个字段的unknown、not_applicable、漏写有独立记录；错误条件没有被CPU静默删除或搬家。
3. 抽查真实主题/临床条件与原文对应，尤其WHO、门诊/住院、吸氧/不吸氧、排除样本和年龄/病程；通过接口不替代人工医学审查。
4. 根据真实输出选2行或4行，重新估算106行总Token/活动时间；保留全行失败账本与重复来源身份。
5. **完整T3另获用户确认和新GPU授权**。这6次脚本不会衔接全106行、建新Embedding索引或QA。

## 6. 文件与复现

代码：`experiments/02_research/07_treerag_reproduction/tree04_semantic_protocol_v2/`。
本目录含前后Schema、106行回放、44条完整错误、8行选择、6份完整Prompt、成本样例和锁定GPU预算。`gpu_approval.json`为false；{protected_count}份历史文件Hash已复查不变。测试结果另见 `cpu_acceptance.json`。

CPU预检（不加载权重、不用GPU）：

```bash
artifacts/envs/inference/bin/python -B experiments/02_research/07_treerag_reproduction/tree04_semantic_protocol_v2/run_smoke.py --run {DEFAULT.relative_to(ROOT)}
```

真实执行需新批准且批准记录绑定manifest；未批准时即使加`--execute`也会在读权重前拒绝。不沿用旧14次批准。本轮模型/GPU/API新增调用全部0；未改T0/T1/T2/Baseline、旧原始输出或旧grouping.py。
'''


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=DEFAULT)
    args=parser.parse_args()
    summary,cost,plan=prepare(args.output.resolve())
    print(json.dumps(dict(summary=summary,cost=cost,plan=plan),ensure_ascii=False,indent=2))
