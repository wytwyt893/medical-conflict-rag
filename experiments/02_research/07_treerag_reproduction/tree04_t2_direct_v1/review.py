"""Local, offline candidate review; no automatic promotion to medical Gold."""
from collections import defaultdict
from html import escape
import json


def write(out,queries,records,summaries,annotations,groups,aux):
    lookup={(r['query_id'],r['method']):r for r in summaries}
    methods=('Flat-BGE','T2-Chunk','T2-Direct')
    table=[]
    for kind in ('published_PICO','authored_condition_probe'):
        for method in methods:
            rs=[r for r in summaries if r['kind']==kind and r['method']==method];n=len(rs)
            avg=lambda key:sum(r[key] for r in rs)/n
            table.append(f'| {kind} | {method} | {avg("tokens"):.1f} | {avg("complete_source_rows"):.1f} | '
                f'{avg("rows_missing_required_context"):.1f} | {sum(r["source_hint_all_covered"] for r in rs)}/{n} | NA |')
    probes=[];conditions=[]
    for q in queries:
        if q['kind']!='authored_condition_probe':continue
        rs=[lookup[q['query_id'],m] for m in methods]
        probes.append('| '+q['query_id'].split(':')[-1]+' | '+' | '.join(f'{r["source_hint_covered"]}/{r["source_hint_total"]}' for r in rs)+' |')
        for r in rs:conditions.append(f'| {q["query_id"].split(":")[-1]} | {r["method"]} | '
            f'{r["condition_wording_matches"]} | {r["condition_wording_differences"]} | {r["condition_wording_unknown"]} |')
    repeated=[]
    for kind in ('published_PICO','authored_condition_probe'):
        rs=[r for r in aux if r['kind']==kind] if aux and 'kind' in aux[0] else [r for r in aux if next(q['kind'] for q in queries if q['query_id']==r['query_id'])==kind]
        live=[lookup[r['query_id'],'T2-Direct'] for r in rs]
        repeated.append(f'| {kind} | {sum(r["complete_source_rows"] for r in rs)/len(rs):.1f} | '
            f'{sum(r["complete_source_rows"] for r in live)/len(live):.1f} |')
    cases=[]
    for qid in ('authored_condition_probe:ambulatory','authored_condition_probe:anticoagulation'):
        ann=next(a for a in annotations if a['query_id']==qid)
        sample=next(c for c in ann['candidates'] if c['registered_source_hint'])
        cases.append('### '+qid.split(':')[-1]+'：固定来源提示的第一行\n\n'+
            '`'+sample['unit_id']+'`，原表Row '+str(sample['row_number'])+'：\n\n> '+sample['original_quote']+'\n\n'+
            '| 方法 | 该原行正文完整在场 | 尚缺原文上下文 |\n|---|---|---|')
        for method in methods:
            flow=next(x for x in lookup[qid,method]['flow'] if x['unit_id']==sample['unit_id'])
            cases.append('| '+method+' | '+('是' if flow['row_present'] else '否')+' | '+(', '.join(flow['missing_context_kinds']) or '无已知结构缺项')+' |')
    report='''# T2-Direct：最终4K直接证据交付验证

**本轮只用CPU和冻结向量，未生成新Embedding或调用模型。决策：INCONCLUSIVE；保留T2原文单元，停止自动追加Tree实验。**

## 1. 比较口径

A=Flat-BGE原Chunk，B=T2行排序后回填原Chunk，C=T2-Direct原推荐行＋真实表头/栏目/表题/文章与章节标题＋全部真实表格脚注。C不改写、不翻译等级、不添加临床条件，不带同Chunk无关推荐行。106推荐行＋4图注、56Chunk、同BGE revision、同16Query及Qwen Tokenizer全部固定。

A/B缓存4K输出逐题重放完全相同。C复用同57组行向量和16个Query向量，排序不变；精确重复推荐行可逆归为53临床组，4个导航图注组单独标记并消耗预算。所有方法按分数前缀停，不跳过超长项、不切掉半行。A/B原20块上限在4K并未触发；C不设任意行数上限，主要比较最终Token。C将相同原文上下文按来源/文本精确共享，行内保留显式context引用；患者条件仍在每条完整原行中，未被省略。

预算包含实际返回文本、共享上下文以及C的Document/Unit/行号/上下文引用；全量XML偏移、重复位置及Chunk ID在JSON来源侧表保留，如同A/B的机器可读metadata。不是把引文去掉来省Token。无需为补齐脚注重新编码：这里只改输出层，原向量内容和排序冻结。

## 2. 同4096 Token的实际交付

“完整来源行”指行全部原文与本轮要求的原文上下文在交付结果中可回溯，按equivalence_id去重；不是临床上已经充分、可独立解读的人工判定。

| Query组 | 方法 | 平均实际Token | 平均完整来源行 | 平均可见整行但缺上下文 | 全部source hints交付题数 | 医学Recall |
|---|---|---:|---:|---:|---:|---|
'''+ '\n'.join(table)+'''

12条PICO在语料内出现，存在自匹配；4条条件探针单列，不把两组混算为真实用户收益。source hints仍是候选，不是医学Gold。人工确认充分证据集合为0，正式Recall、临床错误率、医学可独立理解数、无关上下文Token均为NA。

## 3. 四个条件探针与历史案例

下表是完整来源提示行交付数/预登记来源提示数，不是正确答案数。预登记候选与本轮结果无关，标注目录在加载分数前生成，并且向研究者展示全部53种医学行；没有从C的结果里倒选Gold。

| 探针 | Flat-BGE | T2-Chunk | T2-Direct |
|---|---|---|---|
'''+ '\n'.join(probes)+'''

门诊、抗凝两例的真实原文及三路返回内容见HTML对应Query；每个候选保留精确XML节点位置、父Chunk与重复来源。HTML同时展示“原行在场”和“必要原文上下文在场”，不会把一篇文献命中当作整条证据已交付。

尤其是门诊例：B中8种患者条件/推荐原文已经在场，旧0/8是因为缺少真实“Antiviral or immunomodulatory treatment”栏目标题，不是8条疗法原文全丢了。C补齐标题确实改善了来源包装，但这一保守结构指标的提升不能直接换算成医学推理收益。抗凝例则不同：Flat未完整交付预登记的4条抗凝原行，B和C均保住4条；C在此并未新增目标来源行，只改变了交付的粒度与附带内容。

'''+ '\n'.join(cases)+'''

## 4. 临床条件与上下文风险

以下只用原Population/PICO单元格的门诊/住院、吸氧/不吸氧、WHO原编号做有限字面检查。数字不被转换成严重程度或WHO/ECOG体能状态；相反条件可能是必要对照，**差异数不是错误数**。缺少条件或区间重叠保守记unknown。按可见完整原行的等价组计数，表格只覆盖这些有限字段，不代表临床可比性已验证。

| 探针 | 方法 | 字面条件匹配行 | 显式条件不同的行 | 条件不足/unknown |
|---|---|---:|---:|---:|
'''+ '\n'.join(conditions)+'''

原始表脚注包含抗凝剂在肾衰、血小板减少或出血风险下调整剂量的说明，以及缩写、推荐强度/证据等级说明。本轮C完整保留；A/B覆盖也按这些额外真实脚注重核，不沿用较宽松的旧计数。旧行向量未包含脚注，并不等于原始Chunk没有脚注。

两条重复位置的“Intermediate dose of LMWH (see before)”仍需前文才能解释，明确标记context_incomplete，不自动选择另一剂量行补全。其余单元只有原文结构完整性通过；SoR A/B/C/D、QoE等原编码原样保留，医学解释及所需额外图例由人审，不能声称原文完整就等于医学可独立理解。导航图注不计推荐行。

## 5. Token与去重收益拆分

CSV逐题记录实际Token、原ID映射、整行/上下文缺失、重复Chunk正文Token、条件字面差异及非hint候选数。非hint行可能有用或是对照，不能直接计“不相关”。重复Chunk正文占用按“原文本Token－去掉完全相同正文后的Token”诊断；这不是医学无关Token。

额外以相同顺序、同4K预算让C逐行重复全部上下文，以区分“直接行交付”与“共享上下文去重”的收益。该诊断也没有丢掉表头、条件或脚注：

| Query组 | C逐行重复上下文：平均完整来源行 | C共享上下文：平均完整来源行 |
|---|---:|---:|
'''+ '\n'.join(repeated)+'''

相同行集合重复上下文需要的额外Token也逐题记录，不能把这一部分全部称为BGE检索提升。全部原文位置的可逆别名仍保留，不按字面相似度合并临床条件。

## 6. 人工审核与结论

先审核4个探针，再看预先固定的第1/4/7/10条PICO。每题展示全部临床候选，标注“必要 / 可能有用 / 对照 / 不需要 / 不确定”，确认患者条件、脚注、等级含义和必要上下文；允许多组等价的充分证据。source hint标志只能提示来源，不能预填“必要”。没有完整医学Gold时，程序不会填写Recall。

[逐题三路原文与候选标注](t2_direct_review.html) · [逐题CSV](t2_direct_comparison.csv) · [待人审候选](evidence_gold_candidates.jsonl) · [最终决策](t2_final_decision.md)
'''
    (out/'t2_direct_comparison.md').write_text(report)
    (out/'t2_final_decision.md').write_text('''# Tree04最终决策：INCONCLUSIVE

有了可复核的原文交付对照，但没有人确认“哪些行是必要证据、哪些条件必须保留、等级含义是否完整”。不能把source hints转换成Gold来给GO，也不能仅因未标Gold断言完全无收益而给NO-GO。

1. **行级检索是否提高有效证据交付？**先看comparison表的完整来源行与探针候选覆盖；这衡量原文交付，不是医学有效性。更不能称QA收益。
2. **Chunk回填是否主要瓶颈？**B和C使用完全相同的向量与排序，确认这批案例存在输出粒度/预算损失；但门诊例B已保住8条条件/推荐，只缺栏目标题，抗凝例B和C都命中4条，不能说医学关键证据全在Chunk回填时丢失。共享上下文去重另有诊断，不能据此说整个MCR的主要瓶颈已经确定。
3. **是否新增条件缺失？**C不省略行内患者条件、表头、真实脚注；已知显式前文引用仍标不完整，SoR/QoE解释继续人审。格式/来源检查不能排除未知医学上下文需要。
4. **值得再占研究时间吗？**本阶段到此停止，不继续调T3、扩库或加模型。若研究者愿意，应只对现有4个探针和4个固定PICO做一次有限人工核查；没有这项投入，就冻结Tree主动开发，保留T2可追踪Evidence Unit作为工程资产。即使人审支持GO，也需另议接口与实验，不自动接完整MCR。

新增GPU、模型、API、训练、SetR/QA调用均0；本轮完成即停止。
''')
    # Compact source catalog once, rather than duplicating XML trees in every query panel.
    catalog=[]
    for g in groups:
        u=g['representative']
        catalog.append(dict(group_id=g['group_id'],unit_id=u['unit_id'],alias_unit_ids=g['alias_unit_ids'],
            document_id=u['document_id'],parent_chunk_ids=g['parent_chunk_ids'],kind=u['kind'],row_number=u['row_number'],
            quote=u['row']['text'],contexts=[dict(kind=s['kind'],text=s['text'],context_id=s['context_id']) for s in u['contexts']],
            raw_source_files=u['raw_source_files'],
            XML_source_spans=[dict(origin=s['origin'],quote=s['quote']) for s in u['source_spans']],
            context_incomplete=u['context_incomplete'],unresolved_reasons=u['unresolved_reasons'],warnings=u['warnings']))
    views=[dict(query_id=r['query_id'],method=r['method'],text=r['text'],tokens=r['tokens']) for r in records]
    minimal_ann=[dict(query_id=a['query_id'],review_priority=a['review_priority'],
        candidates=[{k:c[k] for k in ('group_id','registered_source_hint','condition_wording_relation')} for c in a['candidates']]) for a in annotations]
    minimal_stats=[{k:v for k,v in s.items() if k!='flow'} for s in summaries]
    data=json.dumps(dict(queries=queries,views=views,stats=minimal_stats,catalog=catalog,annotations=minimal_ann),ensure_ascii=False).replace('<','\\u003c')
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>T2-Direct最终原文审核</title>
<style>body{font:16px/1.55 sans-serif;margin:22px;background:#fafbfc}button,select,input{font:inherit}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#edf1f5;padding:10px;max-height:650px;overflow:auto}.panels{display:grid;grid-template-columns:repeat(3,minmax(240px,1fr));gap:12px}section,article{border:1px solid #bbb;padding:12px;margin:12px 0}textarea{width:96%;min-height:55px}summary{cursor:pointer}h3{margin-top:6px}label{margin-right:12px}</style>
<h1>T2-Direct：三路原文与人工候选审核</h1><p>人工Gold为0。source hints不是答案。先审核必要证据及患者条件，不按C命中与否选择Gold。来源检查通过不等于医学可独立理解；条件不同可能是必要对照。所有文本均本地显示，无网络请求。</p>
<label>Query <select id="query"></select></label><label>审核者 <input id="reviewer"></label><button id="download">导出本地审核草稿</button><p>草稿保留human_verified=false/gold_complete=false，需研究者复核必要证据组合后才能进入正式评分；不会修改原数据。</p>
<h2 id="question"></h2><p id="kind"></p><div id="panels" class="panels"></div><h2>全部原文候选（固定来源顺序，不按本轮检索排序）</h2><p>图注单独标记，不能当推荐行。选择必要/对照等状态并写理由；旧source hint不会预选为必要。原ID、XML及完整来源见direct_units.jsonl。</p><div id="candidates"></div>
<script id="data" type="application/json">'''+data+'''</script><script>
const d=JSON.parse(document.getElementById('data').textContent), qbox=document.getElementById('query');
const key='mcr-t2-direct-final-v1';let saved={};try{saved=JSON.parse(localStorage.getItem(key)||'{}')}catch(e){}
function el(tag,text,parent){let x=document.createElement(tag);if(text!==undefined)x.textContent=text;if(parent)parent.append(x);return x}
function store(){try{localStorage.setItem(key,JSON.stringify(saved))}catch(e){}}
for(const q of d.queries){let a=d.annotations.find(a=>a.query_id===q.query_id);let o=el('option',q.query_id+' ['+a.review_priority+']',qbox);o.value=q.query_id}
function show(){let id=qbox.value,q=d.queries.find(q=>q.query_id===id),ann=d.annotations.find(a=>a.query_id===id);document.getElementById('question').textContent=q.query;document.getElementById('kind').textContent=q.kind+'；'+ann.review_priority;
let panels=document.getElementById('panels');panels.replaceChildren();for(const method of ['Flat-BGE','T2-Chunk','T2-Direct']){let v=d.views.find(v=>v.query_id===id&&v.method===method),s=d.stats.find(s=>s.query_id===id&&s.method===method),p=el('section',undefined,panels);el('h3',method,p);el('p','实际Token '+v.tokens+'；完整来源行 '+s.complete_source_rows+'；source hints '+s.source_hint_covered+'/'+s.source_hint_total+'（非Gold）',p);el('pre',v.text,p);let det=el('details',undefined,p);el('summary','交付统计/缺失/条件差异',det);el('pre',JSON.stringify(s,null,2),det)}
let list=document.getElementById('candidates');list.replaceChildren();for(const u of d.catalog){let a=ann.candidates.find(x=>x.group_id===u.group_id),art=el('article',undefined,list);el('h3',(u.kind==='navigation_caption'?'图注/导航（非医学行）':'原表Row '+u.row_number)+' · '+u.document_id,art);el('p',u.unit_id+(a?'；source hint='+a.registered_source_hint+'；条件字面='+a.condition_wording_relation:''),art);el('pre',u.quote,art);let c=el('details',undefined,art);el('summary','必要表头、条件、脚注及XML来源',c);el('pre',JSON.stringify(u,null,2),c);if(!a)continue;
let sk=id+'|'+u.group_id,state=saved[sk]||{status:'pending',note:'',context:'unknown'};let sel=el('select',undefined,art);for(const [v,t] of [['pending','待审核'],['necessary','必要证据'],['candidate_only','可能有用'],['contrast','需要的对照'],['not_needed','本题不需要'],['uncertain','无法确定']]){let o=el('option',t,sel);o.value=v}sel.value=state.status;let ctx=el('select',undefined,art);for(const [v,t] of [['unknown','独立理解：待核对'],['complete','独立理解：上下文足够'],['incomplete','独立理解：缺上下文']]){let o=el('option',t,ctx);o.value=v}ctx.value=state.context;
let note=el('textarea',undefined,art);note.placeholder='必要条件、等级含义、是否需要相反条件证据、缺什么上下文';note.value=state.note;function update(){saved[sk]={query_id:id,group_id:u.group_id,unit_id:u.unit_id,status:sel.value,context:ctx.value,note:note.value};store()}sel.onchange=ctx.onchange=note.oninput=update}}
qbox.onchange=show;show();document.getElementById('download').onclick=()=>{let rows=d.queries.map(q=>({query_id:q.query_id,query:q.query,reviewer:document.getElementById('reviewer').value,human_verified:false,gold_complete:false,required_evidence_groups:[],review_draft:Object.values(saved).filter(s=>s.query_id===q.query_id)}));let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows.map(r=>JSON.stringify(r)).join('\\n')+'\\n'],{type:'application/x-ndjson'}));a.download='evidence_review_draft.jsonl';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};
</script></html>'''
    (out/'t2_direct_review.html').write_text(html)
