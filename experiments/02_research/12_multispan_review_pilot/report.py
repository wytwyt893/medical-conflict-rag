#!/usr/bin/env python3
"""只读本Pilot实际产物写四份短报告与操作说明；未运行的GPU项明确待批准。"""
from __future__ import annotations
from collections import Counter
from importlib import import_module
import json
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
D=import_module('experiments.02_research.12_multispan_review_pilot.domain');K=D.K

def table(headers,rows):
    cell=lambda x:str(x).replace('|','／').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|',*['| '+' | '.join(map(cell,r))+' |' for r in rows]])

def write():
    run=D.RUN;package=run/'annotation/review_pilot';bundle=json.loads((package/'bundle.json').read_text())
    phase=json.loads((run/'phase0_checks.json').read_text());plan=json.loads((run/'gpu_plan.json').read_text())
    checks=json.loads((run/'cpu_checks.json').read_text()) if (run/'cpu_checks.json').exists() else {}
    data=json.loads((run/'qid3_fixed_input.json').read_text());reports=D.ROOT/'reports';reports.mkdir(exist_ok=True)
    status_path=run/'gpu_smoke_01/status.json';status=json.loads(status_path.read_text()) if status_path.exists() else dict(state='not_started',calls=0)
    results=list(K.read_rows(run/'gpu_smoke_01/results.jsonl')) if (run/'gpu_smoke_01/results.jsonl').exists() else []
    acceptance=json.loads((run/'gpu_smoke_01/acceptance.json').read_text()) if (run/'gpu_smoke_01/acceptance.json').exists() else None
    by_stage={r['stage']:r for r in results}
    def actual(stage):
        r=by_stage.get(stage,{})
        if stage=='X2' and r.get('claims')==[]:return '空集合：0条可用Claim，未完成提取验证'
        if stage=='J2' and acceptance and acceptance['j2_empty_context']:return '输出格式通过，空证据对照不适用'
        return r.get('status','未运行，待批准')
    tests=(run/'unit_tests.log').read_text() if (run/'unit_tests.log').exists() else ''
    count=re.search(r'Ran (\d+) tests',tests);test_note=(str(count[1])+'项通过') if count and tests.rstrip().endswith('OK') else '待完成最终检查'
    base=str(package.relative_to(D.ROOT));pilot=[c for c in bundle['cases'] if c['cohort_role']=='review_pilot'];dev=[c for c in bundle['cases'] if c['cohort_role']!='review_pilot']
    glossary='本轮统一区分：**工程已检查（Confirmed Engineering Fact）**、**模型候选（Model-generated Silver）**、**人工确认（Human-reviewed Evidence）**、**待验证想法（Unverified Hypothesis）**。'
    human=['# 12题人工辅助证据审核 Pilot',glossary,
        '**先打开工作台看真实原句。当前人工提交0份、Gold 0份；没有代替研究者填写医学判断。**',
        table(['交付','位置／结果'],[
            ['可编辑工作台',f'[{base}/index.html](../{base}/index.html)，单文件约30MB，可下载本地打开'],
            ['VS Code阅读卡',base+'/review_cards/，12题＋3个独立开发案例'],
            ['人工记录初始模板',base+'/human_review_template.jsonl，全部pending'],
            ['数据与原文',base+'/bundle.json、corpus.jsonl；默认隐藏的参考单放reference_answers.json'],
            ['检查／合并入口',base+'/validate_reviews.py、merge_reviews.py；共用实现为实验目录reviews.py'],
            ['CPU检查',test_note+'；HTML默认隐藏参考、编辑、导出、导入往返用现有jsdom检查，无需新增依赖'],
            ['原文回溯',str(checks.get('candidate_units_checked','待检查'))+'条候选／'+str(checks.get('exact_support_spans_checked','待检查'))+'处支持位置逐字匹配；不代表医学语义正确']]),
        '## 12题与独立案例',table(['Benchmark','题号','查看重点（尚非医学类型标签）'],[(c['dataset'],c['official_id'],c['coverage_intent']) for c in pilot]),
        '独立开发诊断：'+', '.join(c['dataset']+' '+str(c['official_id']) for c in dev)+'。Health117原本在72题中，但不占这12题；Tempo5/Med3是原72之外的开发案例。原72身份不变，开发案例不算独立测试成绩。',
        '## 研究者具体做什么',table(['审核项','需要判断'],[
            ['原句相关性','相关、部分相关、无关或未知；不能因关键词相同就认定相关'],
            ['医学字段','人群、干预、对照、结局及测量方式、效果方向和显著性是否正确'],
            ['多Span与原子性','条件来自哪句；是否误把不同研究／亚组／Outcome拼成一个Claim；一原句可拆多条'],
            ['关系','可比但结论分歧、条件不同、版本更新、无法比较等；不是正负措辞就自动冲突'],
            ['充分性','证据已能支持什么结论；还缺什么；是否应回答不确定'],
            ['完整性','只看优先10句不能声称找齐证据；无法确认就保留false／unknown']]),
        '每题先显示10条来源分散、含结果／测量／条件词面提示的候选，可展开全部剩余原句和完整Chunk。原先12句之外的候选同样可审核。全部候选仅来自已有池，没有重新全库定位。',
        '## 此前12句预选的风险',table(['检查','实际数值／解释'],[
            ['规则','关键词加权得分；B/A交替与来源分散；30—3500字符过滤；不足时回填'],
            ['否定／不确定措辞','72题中'+str(phase['questions_no_negative_cue_selected_despite_candidates'])+'题池内有这类措辞，但原12句没有；只是词面风险，不是医学遗漏率'],
            ['来源分散限制',''+str(phase['questions_fallback_exceeded_three_per_document'])+'题补齐后超过同篇3句，不是硬性最多3句'],
            ['其他Outcome是否遗漏','没有人工Outcome/Evidence标签，目前不能给医学层面的系统遗漏率']]),
        '## 保存和提交','1. Windows本地先下载index.html再用浏览器打开；不要把服务器/data路径当作Windows file路径。也可在VS Code使用HTML预览。\n2. 填审核者代号，检查原句与字段；勾选“我已检查本条”。不确定时写明原因。\n3. 完成初步原文审核后，再打开独立参考区。\n4. 本题意见完成后选择“已提交本次意见”，点击“导出审核JSONL”。浏览器缓存只是辅助，下载文件才是可提交记录。\n5. 将文件放回项目本轮目录，先validate，再由合并工具比较不同审核者。',
        '命令见工作包review_guideline.md。没有人工文件时只检查pending模板，不生成假Gold。两名审核者一致也保持待裁决；显式人工裁决文件通过后才导出Gold，仍保留证据完整性标记。',
        '多Span继续使用时必须区分“这些位置共同需要”与“任选一个等价位置即可”。旧评估supports把多个位置当替代命中，不能直接把新的source_spans塞进去。先按人工确认的必要Span组合评局部保留；未补AND/替代映射前，不计算新的完整Gold Recall。',
        '## 尚需人工确认','全部医学语义、可比关系、同篇多段是否属于同一研究/亚组、证据充分性仍pending。程序确认的是ID、Quote、Span、字段来源与记录格式；目前没有临床正确率或Gold Recall。']
    (reports/'human_annotation_pilot.md').write_text('\n\n'.join(human)+'\n')
    original=data['original_module_calls']['extractor']['record'];judge=data['original_module_calls']['judge']['record']
    extraction=['# qid3 Multi-span Claim Extraction Pilot',glossary,
        '问题：'+data['question'],
        table(['固定项','值'],[['历史范围','G2第1轮，2篇／2个真实已选Chunk，26句'],['新引用预算','各方案最多1024 token；精确按原文并集计数，整句/Span超预算报错，不截断'],['数据隔离','不加Pool B、发布方来源提示、Gold或Explanation'],['权重','原Qwen3-4B-Instruct-2507，无LoRA、无训练'],['当前执行状态',status['state']+'；新增模型调用'+str(status['calls'])]]),
        table(['组','实现','当前结果'],[
            ['X0','原Extractor真实输出复用；只对这些原句做新Claim结构化','历史只保留1句/43 token；新Builder：'+actual('X0')],
            ['X1','允许结果句＋必要相邻上下文，仍返回原句ID，再做Claim',actual('X1')],
            ['X2','仅从原选中块取4个有界窗口；多Span原子Claim＋独立选择','窗口初始797—952 token；'+actual('X2')],
            ['X3','在可靠Claim基础上，保留临床可比的互补结果','未启用，先等人工语义复核与X2结果，不自动执行']]),
        'X2窗口是原题词面匹配锚点±1句并补块首句；不同位置始终保留独立Span，不能拼造连续正文。它仍可能漏候选，不是新的Gold搜索器。',
        '## 已知历史遗漏（离线诊断，不作新效果）',
        '> Donepezil-treated patients did not show significant improvements on other cognitive tests, but were more than twice as likely to report memory improvement than those in the placebo group (p = 0.006).',
        '上句来自pubmed:15534239，是原Extractor留下的句子。pubmed:21519001的“No significant treatment effects…”与“Donepezil did not improve memory…”也在已选Chunk内，但未被留下。人工还需确认它们与题目self-reported结局的对应，不能直接按正负词判矛盾。',
        '## 多Span结构',table(['字段','作用／检查边界'],[
            ['atomic_proposition','候选原子命题；一原句可拆多条，原子性仍需人工确认'],
            ['source_spans[]','保留多段Quote与Chunk内部偏移；不允许跨文献把不同研究并成一个Claim'],
            ['field_provenance','每个PICO/时间/测量字段单独指向原句，程序逐字验证；不等于临床含义正确'],
            ['document_scope','研究、亚组与比较范围；未知不补，自动程序不设human_confirmed'],
            ['outcome_measurement','区分自报、客观测试、预防或治疗结局；缺证据保持未知'],
            ['context_support_status','当前全部是needs_review；出处通过不升级医学Gold']]),
        '## 成本与验收',table(['调用','输入token','输出token','耗时秒','性质'],[
            ['历史X0 Extractor',original['input_tokens'],original['output_tokens'],round(original['elapsed_seconds'],3),'复用旧调用，不是本批测速'],
            ['历史Judge',judge['input_tokens'],judge['output_tokens'],round(judge['elapsed_seconds'],3),'复用旧调用'],
            ['新X0/X1/X2','见下表' if results else '待实际调用','见下表' if results else '待实际调用','见下表' if results else '待实际调用','已调用；医学语义待审核' if results else '未获批GPU；不能填成0成本或已通过医学检查']]),
        '实际运行后逐组记录原文/Claim、两篇研究是否被保留、错误合并/无来源字段、token/调用/延迟。人工关键Evidence未确认前，Evidence Recall与Relation F1一律NA。CPU合成测试只验证解析和拒绝错误来源，不冒充真实Qwen Smoke。']
    if acceptance:
        extraction.extend(['## 本批实际结论',table(['检查','结果'],[
            ['执行','11次生成／'+str(round(acceptance['elapsed_gpu_seconds']/60,2))+'分钟；11次均自然结束，无输入输出上限耗尽'],
            ['显存','峰值allocated '+str(round(acceptance['peak_allocated_gib'],2))+' GiB；仅本批Qwen调用，不是完整Pipeline显存；结束后两卡均0MiB'],
            ['X1原句','仍只选第9句，与原X0完全相同，没有补进另一篇研究结果'],
            ['X0／X1 Builder','均因字段Schema不一致拒收；原始输出保留，不代表所有命题医学错误'],
            ['X2四窗口','0个窗口整体通过，最终0条可用Claim；不能把silver_ready空集合当作提取成功'],
            ['CPU逐条复查','窗口1的3条中有1条可单独通过；原程序整窗口拒收，未将这条事后回填给选择器或Judge'],
            ['预算','全部未到上限，本批优先修字段／引用格式及接收粒度，暂无提高长度预算的依据']]),
            table(['调用','原始提议数','逐条可通过数（仅CPU诊断）','整体失败原因'],[
                [c['job'],c['proposed_claims'] if c['proposed_claims'] is not None else 'JSON未通过',c['individually_accepted'],
                 '；'.join(dict.fromkeys([v.get('error','') for v in c['claim_checks'] if not v['accepted']])) or c.get('json_error','—')]
                for c in acceptance['posthoc_individual_claim_checks']]),
            '具体例子：X0把direction直接输出为字符串higher，但接口要求带value和原文anchors的对象；X2另有引用ID不匹配、字段值不在所指原句中、JSON及必需字段不完整。所有原文和原始输出在gpu_smoke_01/model_calls.jsonl，未自动修复、猜ID或重新生成。'])
    if results:
        extraction.extend(['## 已保存新运行记录',table(['阶段','状态','原文token','保留文献'],[(r['stage'],r['status'],r.get('quoted_tokens','—'),','.join(r.get('documents',[]))) for r in results])])
        calls=list(K.read_rows(run/'gpu_smoke_01/model_calls.jsonl'))
        extraction.extend(['## 本批实际模型调用成本',table(['角色','输入token','输出token','生成秒'],[
            [c.get('job',c['role']),c.get('input_tokens','NA'),c.get('output_tokens','NA'),round(c['elapsed_seconds'],3) if c.get('elapsed_seconds') is not None else 'NA'] for c in calls])])
        for result in results:
            if result['stage'] not in {'X0','X1','X2'} or result['status']!='silver_ready':continue
            if not result.get('claims'):continue
            extraction.append('## '+result['stage']+'真实Claim与原文（语义pending）')
            for c in result['claims']:
                extraction.extend(['`'+c['claim_id']+'`：'+c['atomic_proposition'],
                    table(['字段','候选值'],list(c['context'].items())+list(c['finding'].items()))])
                for s in c['source_spans']:extraction.extend(['`'+s['chunk_id']+'` '+str(s['span']),'> '+s['quote'].strip()])
    (reports/'multispan_claim_extraction.md').write_text('\n\n'.join(extraction)+'\n')
    grounding=['# Judge Evidence-grounded Decision Pilot',glossary,
        '目标是在一次Judge生成中留下简短、可引用的判断依据。它是可检查的输出，不是模型内部思维过程，也不保证理由真实正确。',
        table(['组','输入／Prompt','当前状态'],[
            ['J0_history','原G2输入＋原Prompt；真实输出sufficient=true、gap=[]','原始消息、输出、调用成本与行Hash已保留'],
            ['J0_control','为公平对照加入稳定Claim ID与原题要求，仍用原Judge Prompt',actual('J0_control')+'；不冒充原历史调用'],
            ['J1','与J0_control完全相同输入，改为结构化依据Prompt',actual('J1')],
            ['J2','固定J1 Prompt，改读X2结构化Claim及原文',actual('J2')+'；证据内容和表示也变了，不能称纯模型能力提升']]),
        '输出字段：sufficient、decision_basis、supporting_claim_ids、unresolved_requirement_ids、unresolved_relation_ids、gap_items。当前题目要求只由原题逐字取值，不读答案；关系未确认时不补造关系ID。',
        '## 可以自动检查什么',table(['检查','处理'],[
            ['引用了不存在／未来Claim','标unsupported_decision_basis，原始输出保留'],
            ['充分但没有当前证据引用','标引用依据异常'],
            ['sufficient=true','仍保留未解决要求，不自动全改成supported'],
            ['Gap与Schema','复用原Verdict解析；原Pipeline接口不变，新接口独立'],
            ['依据真的支持医学条件吗','需要人工复核；引用ID合法时unsupported_decision_basis保持null，而不是直接判false']]),
        '语义不支持但ID合法的情况，须由审核者结合人群、比较对象、测量结局和原句判断。不能仅凭关键词重合替代医学一致性。',
        '## 当前结论','Judge接口、引用拒绝测试和公平对照输入已准备；实际GPU状态为'+status['state']+'。没有人工标签时，医学依据正确率仍NA，也没有最终QA成绩。Health117素材在工作台可审核，本批11次qid3调用不包含其额外GPU测试。']
    if results:
        grounding.extend(['## 实际新决策（人工语义复核pending）',table(['阶段','状态','充分','说明','引用Claims','仍缺要求'],[
            [r['stage'],r['status'],r.get('decision',{}).get('sufficient','—'),r.get('decision',{}).get('decision_basis',r.get('error','原Schema无basis字段'))[:180],
             ','.join(r.get('decision',{}).get('supporting_claim_ids',[])),','.join(r.get('decision',{}).get('unresolved_requirement_ids',[]))]
            for r in results if r['stage'].startswith('J')])])
    if acceptance:
        grounding.extend(['## 如何解释这次变化',table(['对照','能说明什么／不能说明什么'],[
            ['J0_control→J1','同一输入由充分变成不充分，说明Prompt影响了停止判断；尚不能说变得更正确'],
            ['J1依据与Gap','引用的Claim ID合法。但Gap称缺少变化幅度，而原句有more than twice as likely；是否索要了多余信息，须结合题目要求人工确认'],
            ['J2','CONTEXT为空，只继承原Judge的一篇来源元数据；该结果不能代表X2新证据的效果，不能作为有效证据对照'],
            ['下一次接口准备','来源元数据应按当前实际Claim重建；无Claim时明确标记空证据／跳过证据效果对照，不能沿用旧来源冒充新证据'],
            ['当前界限','没有新QA答案、医学依据正确率或Gold Recall；原始决策与本批输出不改']]),
            '表中依据只展示前180字符；完整依据、Gap、输入与输出保留在gpu_smoke_01/model_calls.jsonl和results.jsonl。'])
    (reports/'judge_grounding_pilot.md').write_text('\n\n'.join(grounding)+'\n')
    failure=['# Pipeline Failure Map：本轮能确认和不能确认的断点',glossary,
        table(['环节','已有具体事实','尚不能断言什么','接下来检查'],[
            ['候选预选','原72题中41题有否定/不确定词面候选却未进原12句','不能当作41道医学漏证据题','展开全部候选，人工确认相关Outcome和反方结果'],
            ['Retriever→SetR，qid3','两个相关研究Chunk已召回并选中','不能因此保证证据充分','固定这两个Chunk做提取对照'],
            ['Extractor，qid3','只留下pubmed:15534239的一句；另一研究相关结果句未留下','不能直接将不同测量结果视为同条件矛盾','X0/X1/X2保留、测量方式和多Span检查'],
            ['Claim结构化','上一阶段608/822条至少一字段不满足单句字面约束','不是608条医学结论全部错误，也不能证明多Span已解决','区分原文未报告、跨句条件、模型错提与校验过严'],
            ['Judge，qid3','原输入只有单研究一句，随后判充分','缺人工逐轮充分性标签，不能把全部错误归为Judge','J0_control/J1同输入；J2明确记录证据变化'],
            ['版本/条件，Tempo5','新版条件性手术建议与旧版两者皆可同在证据中，4轮未新增原句','不能凭答案倒推出固定生存月数阈值','先核对版本适用与临床条件的原文支持'],
            ['结局/停止，Health117','第2轮新增抗癌句，原Judge转充分','未完成临床复核，不能把词面不同当成真矛盾','审核预防风险、治疗效果和新增句是否补了Gap']]),
        '## Candidate Memory',f'已从原G2的155轮生成3100条候选记忆项：{D.CFG["run"]}/candidate_memory.jsonl。包含轮次、Rank、SetR选择/顺序、Extractor是否生成、是否有原句留下。relevant_claim_extracted全部保留null，未选/未提取原文不冒充已核验Claim；未执行Rank Fusion或新检索。',
        '## 下一步的进入条件',table(['顺序','进入条件'],[
            ['先人工审核','先完成少量原句/PICO/测量方式/关系审核；不强迫给未知临床问题定答案'],
            ['再GPU Smoke','本批11次已结束；先处理Schema/引用/空集合问题，再另批下一批GPU' if acceptance else '具体11次qid3单卡范围获批后执行，不训练、不调用Retriever/API'],
            ['再X3','先确认X2出处和医学语义可靠，再讨论互补保留策略；不是默认自动衔接'],
            ['后续微调/在线State','独立训练数据、固定输入对照及明确批准后另排；正式测试题不转训练']]),
        '本轮没有新增QA ACC、Gold Evidence Recall或医学Relation F1；不能把工作台/解析通过写成算法效果提升。']
    if acceptance:
        failure.extend(['## 本批新增的明确问题',table(['优先级','问题所在','实际表现','下一步'],[
            ['1 工程','Claim输出→严格接收','6次Builder中没有一次整体通过；其中1条候选可逐条通过却随窗口被丢掉','给出完整字段示例、保留每条失败原因；研究按Claim拒收而非整窗口全丢，不静默补字段'],
            ['2 工程','Claim→Judge输入','X2空集合，J2仍继承原一篇来源元数据','来源跟随当前可见Claim重建；空集合不进入证据收益比较'],
            ['3 待验证模型问题','Extractor','允许相邻上下文后仍只保留原句9','先人工指出必要结果／测量条件，再做固定输入保留对照'],
            ['4 待验证语义问题','Judge','同输入转不充分，但可能提出证据已覆盖或题目不需要的缺口','人工逐项检查依据与Requirement；不因更保守就判提升']]),
            '本批已停止且显存已释放；没有额外重测、API、训练或X3。逐条CPU复查只作诊断，未改原GPU输入输出。'])
    (reports/'pipeline_failure_map.md').write_text('\n\n'.join(failure)+'\n')
    instructions=f'''# 人工审核怎么做

本包12题用于审核，另3题仅开发诊断。默认不展示参考答案。程序预填的原句/模型字段均为Silver，所有人工状态pending。

1. 在VS Code资源管理器右键同目录index.html并下载到Windows，用Chrome直接打开。单文件已内置全部内容，不用一起下载其余JSON，也不需要额外服务。填写审核者代号。页面包括全部原句及Chunk上下文，可以展开原先12句之外的候选。
2. 检查相关性、PICO、Outcome与测量、方向/显著性、Span完整性。拿不准选未知并说明，不凭医学常识补造文献事实。手工勾选“我已检查本条”。
3. “修改/拆分Claim”可复制当前原句容器，再编辑corrected_claims数组；同一句可拆多条，但要给每条不同claim_id（例如manual:qid:1），不能复制同ID后相互覆盖。source_spans可包含同篇不同句，field_provenance逐项引用。引用整句作为字段依据时，可直接复制其span_id、quote、span，不必手算短语偏移。
4. 当前工作台可引用本题已有候选Chunk中的Span；超出包范围的原文需先补真实本地来源后扩包，不能编造ID。不同文献/不同亚组/不同Outcome不能未经确认并成一个Claim。
5. 关系可标支持、同条件结论分歧、条件不同、时间更新、无法比较、无关或未知。确认关系需要双方原句与理由，不是方向相反就算矛盾。
6. 填题目必要条件、缺口与充分证据组合；可引用Unit/Claim/Span ID。数组内部为同时需要，不同数组为替代方案。Claim若需要多段原文，应明确标出共同需要的Span；不能把它们直接映射为旧评估supports的任选位置。只看优先候选不能声明完整证据。
7. 完成初步原文审核后，再打开参考区核对。隐藏只减少偏见，不能防止通过源码查看答案；此区不能发给模型。
8. 本题状态改“已提交本次意见”，导出JSONL。浏览器缓存不是交付；将下载文件传回Linux。可以只先完成几题，其余保留pending。

## Linux检查与合并

项目根目录执行（文件名换成实际导出文件）：

```bash
artifacts/envs/inference/bin/python {base}/validate_reviews.py --reviews /path/to/human_reviews_reviewer_A.jsonl

artifacts/envs/inference/bin/python {base}/merge_reviews.py --reviews /path/to/reviewer_A.jsonl /path/to/reviewer_B.jsonl --out {D.CFG['run']}/human_merge_01
```

每人每题只交一份最终导出；工具不暗中用后一次覆盖前一次。合并保留原意见、差异字段与pending裁决模板。单人或两人一致都不自动升级Gold。

需要Gold时，研究者在新合并目录的adjudication_template.jsonl填写adjudicator、reviewed_at（含时区）、review_notes与完整final_review，将status明确改为adjudicated。final_review仍用原人工审核格式，不自行填human_verified。未审核项必须完成审核或从最终裁决中明确移除，不能随已审核条目一起升级。至少两名独立审核者已提交，引用与字段检查通过后，再用同一merge命令加 --adjudication /path/to/completed_adjudication.jsonl，输出到另一个新目录。程序此时才在审定输出层设置Gold；不完整仍保留evidence_set_complete=false，未知医学字段不变成已确认事实。

这批Benchmark题及审核答案用于评估/开发诊断，不进入训练或选checkpoint。没有人工提交的当前阶段，Gold数量为0。
'''
    (package/'review_guideline.md').write_text(instructions)
    print('Wrote4 reports and review instructions; actual GPU state:',status['state'],'CPU tests:',test_note)

if __name__=='__main__':write()
