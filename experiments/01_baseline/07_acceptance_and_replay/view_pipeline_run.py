#!/usr/bin/env python3
"""Create a local, offline input/output viewer from a COMPLETED saved run.

No model calls, label reads, network or edits to the original run. A displayed
generation must match the recorded call and trace; missing stages stay missing.
"""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from medical_conflict_rag.data import fingerprint


def read_rows(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def link_calls(traces, calls):
    """Check all four generation roles in execution order, never infer skipped calls."""
    result = []
    cursor = 0
    for trace in traces:
        mapped = {}
        for role in ('setr', 'extractor', 'judge', 'reasoner'):
            raw = trace.get(role + '_raw')
            failed_input = (raw is None and trace.get('format_error') is not None
                            and trace.get('stop_reason') == 'invalid_' + role + '_output')
            if raw is None and not failed_input:
                continue
            if cursor >= len(calls):
                raise ValueError('Trace contains generation without a matching model call')
            call = calls[cursor]
            if call['role'] != role or call['question_id'] != trace['question_id'] or call['raw'] != raw:
                raise ValueError('Call/trace role, question or raw output mismatch')
            if failed_input and call.get('error_type') != 'OutputFormatError':
                raise ValueError('Input failure has no matching recorded model-call error')
            if role == 'setr' and call['messages'] != trace['setr_messages']:
                raise ValueError('SetR recorded input differs from trace')
            if role != 'setr':
                body = json.loads(call['messages'][1]['content'])
                if 'ORIGINAL QUESTION' not in body:
                    raise ValueError('Missing original-question identity in Qwen call')
                if role == 'extractor':
                    expected = [{'id':s['local_id'], 'candidate_id':s['candidate_id'], 'text':s['text']} for s in trace['sentence_map']]
                    if body.get('SENTENCES') != expected:
                        raise ValueError('Extractor sentence input changed')
                else:
                    evidence = trace[role + '_evidence_view']
                    citation_map = trace.get('reasoner_citation_id_map') if role == 'reasoner' else None
                    reverse = {v:k for k,v in citation_map.items()} if citation_map is not None else None
                    expected = [{'evidence_id': reverse[e['evidence_id']] if reverse is not None else e['evidence_id'],
                        'text':e['text'], 'candidate_id':e['candidate_id'],
                        'document_id':e['source']['document_id'], 'version':e['source']['version'],
                        'date':e['source']['date'], 'section_path':e['source']['section_path']} for e in evidence]
                    if body.get('CONTEXT' if role == 'judge' else 'EVIDENCE') != expected:
                        raise ValueError('Judge/reasoner evidence input changed')
                    if role == 'reasoner' and body.get('document_selection_history') != trace.get('reasoner_document_selection_history'):
                        raise ValueError('Reasoner document selection history changed')
            mapped[role] = {k:v for k,v in call.items() if k not in ('output_token_ids','_source_line')}
            mapped[role]['call_file_line'] = call.get('_source_line', cursor + 1)
            cursor += 1
        result.append(mapped)
    if cursor != len(calls):
        raise ValueError('Unmatched model calls; do not hide or attach them to another turn')
    return result


def index_assets(manifest):
    index_path = (ROOT/manifest['config']['index_output']).resolve()
    index_path.relative_to(ROOT/'artifacts/indexes')
    index = json.loads((index_path/'manifest.json').read_text())
    if index['mode'] != 'model_embeddings' or index['encoding']['simulation'] is not False:
        raise ValueError('This viewer requires recorded real model embeddings, not simulated ones')
    if fingerprint(index_path/'vectors.npy') != index['vector_file']:
        raise ValueError('Stored BGE vector index changed')
    return {'models':manifest['models'], 'index':{
        k:index[k] for k in ('mode','rows','dimension','encoding','vector_file')},
        'index_path':str(index_path.relative_to(ROOT)), 'query_vectors_saved':False,
        'query_vector_note':'原运行未保存逐题查询向量；可查看真实召回分数，不能离线重算该次查询分数。'}


def check_evidence_spans(traces):
    """检查摘录仍是已选中文档的原文；不把字符一致解释成医学支持。"""
    known, checked = {}, 0
    for trace in traces:
        for hit in trace.get('retrieval_hits', []):
            candidate = hit['candidate']; key = candidate['candidate_id']
            if key in known and known[key] != candidate:
                raise ValueError('Candidate identity changed between turns')
            known[key] = candidate
        for e in trace.get('extracted_evidence') or []:
            candidate = known[e['candidate_id']]
            if (e['candidate_id'] not in trace['setr_selected_ids']
                    or not 0 <= e['start'] < e['end'] <= len(candidate['text'])
                    or candidate['text'][e['start']:e['end']] != e['text']
                    or candidate['source'] != e['source']):
                raise ValueError('Extracted evidence differs from its selected source span')
            checked += 1
    return checked


def build_sharded_view(run, manifest, question_ids=None):
    """支持完整分卡／续批结果；只导出指定题，不混入旧批次未完成调用、不读gold。"""
    names = ('manifest.json', 'status.json', 'predictions.jsonl')
    before = {str((run/n).relative_to(ROOT)): fingerprint(run/n) for n in names}
    predictions = read_rows(run/'predictions.jsonl')
    ids = [p['question_id'] for p in predictions]
    if ids != manifest['question_ids'] or len(ids) != len(set(ids)):
        raise ValueError('Final prediction identities/order changed')
    wanted = set(ids if question_ids is None else question_ids)
    if not wanted or not wanted <= set(ids):
        raise ValueError('Requested question IDs are empty or absent from the final run')
    reused = set(manifest.get('reused_question_ids', []))
    sources = [(run, set(ids) - reused)]
    if reused:
        old = (ROOT/manifest['resume']['source_run']).resolve()
        old.relative_to(ROOT/'artifacts/runs')
        sources.append((old, reused))
    by_q, by_call, by_prediction = defaultdict(list), defaultdict(list), {}
    for folder, allowed in sources:
        for gpu in manifest['config']['physical_gpus']:
            for name in ('predictions.jsonl', 'traces.jsonl', 'model_calls.jsonl'):
                path = folder/f'gpu{gpu}'/name
                rel = str(path.relative_to(ROOT)); before[rel] = fingerprint(path)
                if folder != run and before[rel] != manifest['resume']['files'][rel]:
                    raise ValueError('A reused source file differs from the final manifest')
                for line, row in enumerate(read_rows(path), 1):
                    qid = row['question_id']
                    if qid not in wanted or qid not in allowed:
                        continue
                    if name == 'predictions.jsonl':
                        if qid in by_prediction: raise ValueError('Duplicate contributing prediction')
                        by_prediction[qid] = row
                    elif name == 'traces.jsonl': by_q[qid].append(row)
                    else:
                        row.update(_source_line=line, call_file=rel)
                        by_call[qid].append(row)
    cases, spans = [], 0
    for p in predictions:
        qid = p['question_id']
        if qid not in wanted: continue
        if by_prediction.get(qid) != p:
            raise ValueError('Merged prediction differs from its contributing shard')
        traces = by_q[qid]
        if ([t['turn'] for t in traces] != list(range(1, len(traces) + 1))
                or len(traces) != p['turns'] or traces[-1]['stop_reason'] != p['stop_reason']):
            raise ValueError('Trace turns or final stop differ from prediction')
        mappings = link_calls(traces, by_call[qid])
        for mapped in mappings:
            for call in mapped.values():
                if call['role'] != 'setr' and json.loads(call['messages'][1]['content'])['ORIGINAL QUESTION'] != p['question']:
                    raise ValueError('Model call question changed')
        spans += check_evidence_spans(traces)
        cases.append({'prediction':p, 'turns':[dict(trace=t, calls=c) for t,c in zip(traces,mappings,strict=True)]})
    assets = index_assets(manifest)
    if any(fingerprint(ROOT/rel) != expected for rel, expected in before.items()):
        raise ValueError('Original files changed while exporting')
    return {'schema':'saved_pipeline_view_v1', 'source_run':str(run.relative_to(ROOT)),
        'source_mode':'saved_sharded_benchmark', 'source_files':before, 'assets':assets,
        'verification':{'integrity_status':'call_trace_and_span_checks_passed',
            'questions':len(cases), 'total_run_questions':len(ids),
            'model_calls_matched':sum(len(v) for v in by_call.values()), 'source_spans_checked':spans,
            'original_run_unchanged':True, 'new_model_predictions_generated':False,
            'gpu_used_for_export':False, 'reference_labels_read':False,
            'medical_support_evaluated':False,
            'scope':'all_run_cases' if wanted == set(ids) else 'selected_cases_only'}, 'cases':cases}


def build_view(run, question_ids=None):
    manifest = json.loads((run/'manifest.json').read_text())
    status = json.loads((run/'status.json').read_text())
    if status['state'] != 'completed':
        raise ValueError('Only completed source runs are supported; do not read an active partial file')
    if 'shards' in manifest:
        return build_sharded_view(run, manifest, question_ids)
    if question_ids is not None:
        raise ValueError('Question selection is currently supported for sharded benchmark runs')
    names = ('manifest.json','status.json','result.json','predictions.jsonl','traces.jsonl','model_calls.jsonl')
    before = {n: fingerprint(run/n) for n in names}
    manifest = json.loads((run/'manifest.json').read_text())
    status = json.loads((run/'status.json').read_text())
    if status['state'] != 'completed':
        raise ValueError('Only completed source runs are supported; do not read an active partial file')
    # Reuse the existing label-free integrity checker instead of duplicating it.
    entry = ROOT/'experiments/01_baseline/04_pipeline_qa/audit_smoke.py'
    spec = importlib.util.spec_from_file_location('saved_run_integrity', entry)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    audit = module.audit(run)
    predictions = read_rows(run/'predictions.jsonl')
    traces = read_rows(run/'traces.jsonl')
    calls = read_rows(run/'model_calls.jsonl')
    by_q, by_call = defaultdict(list), defaultdict(list)
    for t in traces:
        by_q[t['question_id']].append(t)
    for line, c in enumerate(calls, 1):
        c['_source_line'] = line
        by_call[c['question_id']].append(c)
    cases = []
    for p in predictions:
        qid = p['question_id']
        mappings = link_calls(by_q[qid], by_call[qid])
        for mapped in mappings:
            for c in mapped.values():
                if c['role'] != 'setr' and json.loads(c['messages'][1]['content'])['ORIGINAL QUESTION'] != p['question']:
                    raise ValueError('Model call question changed')
        cases.append({'prediction':p, 'turns':[dict(trace=t, calls=m) for t,m in zip(by_q[qid],mappings)]})
    assets = index_assets(manifest)
    if before != {n:fingerprint(run/n) for n in names}:
        raise ValueError('Source run changed during export')
    return {'schema':'saved_pipeline_view_v1', 'source_run':str(run.relative_to(ROOT)),
        'source_mode':manifest['mode'], 'source_files':before,
        'verification':{'integrity_status':audit['status'],'questions':len(cases),
            'model_calls_matched':len(calls), 'original_run_unchanged':True,
            'new_model_predictions_generated':False,'gpu_used_for_export':False,
            'reference_labels_read':False},
        'assets':assets,
        'cases':cases}


HTML = r'''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pipeline 逐题追踪</title>
<style>
:root{font-family:system-ui,"Noto Sans CJK SC",sans-serif;color:#172c3d;background:#f3f6f8;line-height:1.65}
body{max-width:1280px;margin:auto;padding:24px}h1{font-size:25px;margin-bottom:8px}h2{font-size:20px}h3{font-size:17px}
section,details.card{background:white;border:1px solid #dbe4e9;border-radius:10px;padding:16px;margin:14px 0}
.note{background:#e8f2fa;border-left:4px solid #286a95;padding:12px}select,button{font:inherit;padding:7px;max-width:100%}
.row{display:flex;gap:12px;align-items:center;flex-wrap:wrap}.pill{padding:3px 10px;border-radius:20px;background:#e5f1e8}
.warn{background:#fff0d5}.muted{color:#526979}summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px;background:#f5f7f9;padding:10px;border-radius:5px}
table{width:100%;border-collapse:collapse;font-size:14px}td,th{text-align:left;vertical-align:top;border-bottom:1px solid #e3e9ed;padding:8px;overflow-wrap:anywhere}th{background:#f1f5f7}code{font-size:12px;overflow-wrap:anywhere}
.path{font-family:monospace;font-size:12px;overflow-wrap:anywhere}.flow{font-weight:650;color:#235c7d}details details{margin:8px 0}
@media(max-width:700px){body{padding:10px}td,th{padding:5px}}
</style>
<h1>Pipeline 逐题输入／输出追踪</h1>
<p class="note">页面来自已完成的真实运行记录。本次导出只用 CPU，没有重新推理。可查看每步收到什么、输出什么；调用和来源检查通过不代表医学答案正确。具体数据集、题目与模型见下方运行目录和记录。</p>
<section><div id="source" class="path"></div><p id="verified"></p><div class="row"><label for="question">选择问题：</label><select id="question"></select><button id="prev">上一题</button><button id="next">下一题</button></div></section>
<div id="case"></div><details class="card"><summary>BGE 索引、模型与导出校验信息</summary><div id="assets"></div></details>
<script id="payload" type="application/json">__PAYLOAD__</script>
<script>
const data=JSON.parse(document.getElementById('payload').textContent);
function el(tag,text,parent,cls){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;if(parent)parent.append(n);return n;}
function dump(parent,label,value){const d=el('details',undefined,parent);el('summary',label,d);el('pre',typeof value==='string'?value:JSON.stringify(value,null,2),d);return d;}
function section(parent,title){const n=el('section',undefined,parent);el('h3',title,n);return n;}
function callInfo(parent,call,skip){if(!call){el('p','未调用：'+(skip||'本轮没有此步骤的记录；参见停止原因。'),parent,'muted');return;}
 el('p',`${call.asset_id} · 输入 ${call.input_tokens} tokens · 输出 ${call.output_tokens===undefined?'未生成':call.output_tokens} tokens · ${Number(call.elapsed_seconds).toFixed(2)} 秒 · ${call.call_file||'model_calls.jsonl'} 第 ${call.call_file_line} 行`,parent,'muted');
 if(call.error_type)el('p','调用错误：'+call.error_type+'；此次未得到有效生成结果。',parent,'note');
 dump(parent,'查看实际模型输入（完整 messages）',call.messages);dump(parent,'查看模型原始输出（未修复）',call.raw);}
const select=document.getElementById('question');data.cases.forEach((c,i)=>{const p=c.prediction,idx=p.question_id.match(/:idx:(\d+):/);const o=el('option',`${idx?'idx='+idx[1]:p.question_id} · ${p.turns} 轮 · ${p.stop_reason} · 答案 ${p.answer?p.answer.answer:'无有效答案'}`,select);o.value=i;});
el('span','来源：'+data.source_run,document.getElementById('source'));
document.getElementById('verified').textContent=`本页展示并检查 ${data.verification.questions} 题${data.verification.total_run_questions?'（全批共 '+data.verification.total_run_questions+' 题）':''}、${data.verification.model_calls_matched} 次模型调用；原始记录未修改。这里不读取标准答案、不检查医学正确性。`;
dump(document.getElementById('assets'),'索引与权重身份（不加载权重）',data.assets);dump(document.getElementById('assets'),'导出校验与原文件指纹',data.verification);dump(document.getElementById('assets'),'原文件 SHA256',data.source_files);
function render(){const c=data.cases[Number(select.value)],p=c.prediction,root=document.getElementById('case');root.replaceChildren();
const head=section(root,'原问题与最终状态');el('pre',p.question,head);el('span',`停止原因：${p.stop_reason}`,head,'pill '+(p.stop_reason==='sufficient'?'':'warn'));
el('p','流程：BGE 召回 → SetR 选文档 → Qwen 摘录 → S2G-style 充分性判断 → 不足则下一轮；结束时 Qwen 回答。',head,'flow');
if(p.needs_review && p.needs_review.length)dump(head,'需要复查的事项',p.needs_review);
c.turns.forEach(({trace:t,calls},ti)=>{const wrap=el('details',undefined,root,'card');wrap.open=true;el('summary',`第 ${t.turn} 轮 · ${(t.retrieval_hits||[]).length} 条召回 → ${(t.setr_selected_ids||[]).length} 条选中 → ${(t.extracted_evidence||[]).length} 条新证据`,wrap);
let n=section(wrap,'① BGE：实际检索 Query 与召回资料');el('pre',t.retrieval_query,n);
el('p','语料在建索引时共享编码；每轮用当前 Query 检索。以下为原记录中的 rank/score，不是本页重新计算。',n,'muted');
const tab=el('table',undefined,n),hr=el('tr',undefined,tab);['召回名次 / 分数','候选编号与状态','原文与来源'].forEach(h=>el('th',h,hr));
(t.retrieval_hits||[]).forEach(h=>{const tr=el('tr',undefined,tab),cand=h.candidate,pool=(t.candidate_pool||[]).find(x=>x.candidate_id===cand.candidate_id),chosen=(t.setr_selected_ids||[]).indexOf(cand.candidate_id);el('td',`#${h.rank}\n${h.score===null?'无分数':Number(h.score).toFixed(6)}`,tr);
el('td',`${pool?'SetR 本轮 ['+pool.position+'] · '+pool.allocation:'未进入本轮 SetR 池'}${chosen>=0?' · 输出第 '+(chosen+1)+' 位':''}`,tr);const td=el('td',undefined,tr);el('code',cand.candidate_id,td);dump(td,'展开完整原文与来源',{text:cand.text,source:cand.source});});
dump(n,'SetR 实际候选池（含旧／新名额，顺序保持不变）',t.candidate_pool);
n=section(wrap,'② SetR：选择了哪些文档，顺序是什么');
(t.setr_selected_ids||[]).forEach((id,i)=>{const entry=(t.candidate_pool||[]).find(p=>p.candidate_id===id);el('p',`输出第 ${i+1} 位 ← 本轮候选 [${entry?entry.position:'?'}]：${id}`,n);});
if(!(t.setr_selected_ids||[]).length)el('p','本轮没有有效的选中列表。',n,'muted');callInfo(n,calls.setr,t.setr_skipped);dump(n,'Working Set 本轮变化',t.working_set_update);
n=section(wrap,'③ Qwen Extractor：原文摘录和字符位置');(t.extracted_evidence||[]).forEach(e=>{const d=el('details',undefined,n);el('summary',`${e.candidate_id} · 原文 [${e.start},${e.end})`,d);el('pre',e.text,d);dump(d,'证据 ID 与来源',e);});
if(!(t.extracted_evidence||[]).length)el('p','本轮没有有效的新摘录。',n,'muted');callInfo(n,calls.extractor,t.extractor_skipped);dump(n,'供 Extractor 选择的句子编号和原文位置',t.sentence_map);
n=section(wrap,'④ S2G-style Judge：证据够不够，还缺什么');el('p',`充分性：${t.sufficiency===null?'未得到有效解析':t.sufficiency?'充分':'不足'}`,n);dump(n,'缺口 Gap',t.gap_items);dump(n,'Judge 实际可见的累计／当前证据',t.judge_evidence_view);callInfo(n,calls.judge);
if(ti+1<c.turns.length)el('pre','下一轮 Query：\n'+c.turns[ti+1].trace.retrieval_query,n);
n=section(wrap,'⑤ Reasoner：最终回答及引用');callInfo(n,calls.reasoner,t.stop_reason && t.stop_reason.startsWith('invalid_')?'此前步骤异常，未进入回答。':'尚未达到停止条件，下一轮继续检索。');
if(calls.reasoner){dump(n,'回答时真正可见的证据',t.reasoner_evidence_view);dump(n,'逐轮文档选择顺序（不代表句子优先级）',t.reasoner_document_selection_history);dump(n,'短引用编号 ↔ 稳定证据 ID',t.reasoner_citation_id_map);}
if(t.format_error)el('p','格式异常：'+t.format_error,n,'note');dump(wrap,'本轮完整 Trace',t);
});
const end=section(root,'最终解析后的答案');
if(p.answer){el('p','答案：'+p.answer.answer+'；引用 '+p.answer.citation_ids.length+' 条证据。',end);
p.answer.citation_ids.forEach((id,i)=>{const e=(p.final_evidence||[]).find(v=>v.evidence_id===id);if(e){el('p',`引用 ${i+1}：${e.source.document_id} · 原文 [${e.start}, ${e.end})`,end);el('pre',e.text,end);}});}
dump(end,p.answer?'答案与引用原始字段':'本题没有有效最终答案',p.answer);el('p','这里没有读取标准答案，也没有评估医学正确性。某步异常或跳过会保留记录，不能算所有模块均成功。',end,'muted');}
select.onchange=render;document.getElementById('prev').onclick=()=>{select.value=Math.max(0,Number(select.value)-1);render();};document.getElementById('next').onclick=()=>{select.value=Math.min(data.cases.length-1,Number(select.value)+1);render();};render();
</script></html>'''


def render_html(view):
    # Embedded JSON is data, never markup; all dynamic browser text uses textContent.
    payload = json.dumps(view, ensure_ascii=False).replace('&','\\u0026').replace('<','\\u003c').replace('>','\\u003e')
    return HTML.replace('__PAYLOAD__', payload)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source-run', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--question-ids', nargs='+', help='分卡Benchmark可指定少量题，降低网页大小；不按gold筛选')
    args = ap.parse_args()
    run, output = (ROOT/args.source_run).resolve(), (ROOT/args.output).resolve()
    run.relative_to(ROOT/'artifacts/runs')
    output.relative_to(ROOT/'artifacts/runs')
    if output.exists():
        raise FileExistsError(output)
    view = build_view(run, args.question_ids)
    output.mkdir(parents=True)
    (output/'viewer.html').write_text(render_html(view))
    # 页面已内嵌来源、检查结果和全部所选记录，不再写一份重复JSON。
    print(json.dumps({'viewer':str((output/'viewer.html').relative_to(ROOT)),**view['verification']},ensure_ascii=False))


if __name__ == '__main__':
    main()
