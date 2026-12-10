"""Publish the CPU acceptance evidence without changing frozen results."""
import csv,json,os
from pathlib import Path
out=Path(__file__).resolve().parent
run=out.parent
repo=run.parents[2]
doc=repo/'docs/Stage1_Claim提取_240条最终验收-2026-12-10.md'
def get(p):return json.loads(p.read_text())
scores=get(out/'metrics.json')
groups=get(out/'group_metrics.json')
ids=get(out/'group_ids.json')
defs=get(run/'reports/metric_definitions.json')
notes=get(run/'reports/metric_notes.json')
info=get(out/'acceptance.json')
repairs=get(out/'repair_counts.json')
sensitivity=get(out/'repair_paired_sensitivity.json')
weights=get(out/'weight_hashes.json')
cfg=get(run/'configs/run_config.json')
arms=list(scores['new_test'])
def arm(a):return a.split()[0]+' B'+str(['P2','P2+Repair','P3','P3+Repair'].index(a.split()[1]))
def val(v):
    return v['value'] if isinstance(v,dict) else v
def pct(v):
    v=val(v)
    return 'NA' if v is None else f'{100*v:.2f}%'
def detail(k,v):
    if v is None:return 'NA（未测）'
    if isinstance(v,dict):return pct(v)+(f" ({v['num']}/{v['den']})" if v['value'] is not None else '（无分母）')
    if k=='Statement Type Macro F1':return pct(v)
    return str(v) if isinstance(v,int) else f'{v:.4f}'
parts=[]
def text(s):parts.append(s)
def tab(head,rows):
    parts.append('| '+' | '.join(head)+' |\n|'+'|'.join(['---']*len(head))+'|\n'+'\n'.join('| '+' | '.join(str(v).replace('|','／') for v in row)+' |' for row in rows))
def link(p,label):return '['+label+']('+os.path.relpath(p,doc.parent)+')'
def section(s):text('## '+s)
text('# Stage 1 Compact Claim 提取 · 240 条最终 CPU 验收')
text('2026-12-10。建议冻结 **27B + P3** 为 Stage 1 的工程基线，保留版本锁定的 Repair V2。27B 的 P3 全部 240 条均可解析，Repair 改动 0 次。医学语义验收仍待独立复核，跨句条件绑定是当前最值得检查的问题。')
section('1　推理身份、样本与失败账本')
text('新集由 240 条合成 Evidence、340 个构造参考命题组成，六类各 40 条。原开发集含 24 条、34 个参考命题。两集无完全相同的 Evidence，仍共享部分构造模式。每条新 Evidence 都由两模型分别跑 P2、P3，再用同一原始输出在 CPU 上计算有无 Repair 两臂。B0=P2，B1=P2+Repair，B2=P3，B3=P3+Repair。')
tab(['模型（配置登记名）','revision','重新逐字节核验的文件','GPU0 / GPU1 实际调用','唯一任务键'],[[cfg['models'][m]['repo'],'`'+v+'`',len(weights[m]),str(info['gpu_ownership'][m].get('0',0))+' / '+str(info['gpu_ownership'][m].get('1',0)),480]for m,v in info['revisions'].items()])
text('计划、盲输入与参考的 ID 和原文逐条一致。按模型、Prompt、Evidence ID 组成的预期 960 个键与实际输出完全相等，960 个任务指纹均唯一。8B 与原 27B worker 的生成日志、GPU0 接管收据、每个结果的 SHA-256 及合并清单一致。推理输入只有系统 Prompt 和当前原文，Gold 在离线评分阶段读取。两个 27B worker 共用生成函数及后处理版本。BF16、SDPA、batch 1、greedy、关闭 thinking，输入上限 16,384、上下文上限 20,480、输出上限 2,048。参数一致性由锁定配置、实际执行代码和任务指纹验证，逐调用另有真实输入输出 Token。')
text('唯一失败为 **27B / P2 / N101**。正常终止，输出 856 token。原始回答使用 Markdown 代码围栏，严格 JSON 解析在第一个字符报错。B0、B1 各计同一失败，分母均为 240；此次保留原始输出、按 0 个可用命题评分。源定位统计不把无法解析的整条样本虚算成若干字段。')
text('本次从原始生成文本重新解析新集，复放新集 1,920 个后处理结果和开发集 192 个后处理结果。除计时外，Claim、逐字段验收与修复日志逐项一致。重新运行冻结评价器后，16 个整组指标字典及新集 48 个分层指标字典与历史输出完全一致。费用表取自原推理计时。')
section('2　八组核心结果与原开发集对照')
tab(['组','新集 JSON','新集引用可定位','新集命题识别 F1','字段 F1 开发→新集','严格整条 F1 开发→新集','新集秒/条'],[
    [arm(a),pct(z['JSON Parse Rate']),pct(z['Source Locatability']),pct(z['Identity F1']),pct(scores['dev24'][a]['Semantic Field F1'])+' → '+pct(z['Semantic Field F1']),pct(scores['dev24'][a]['Strict Claim Semantic F1'])+' → '+pct(z['Strict Claim Semantic F1']),f"{z['Mean Evidence Latency']:.2f}"]for a,z in scores['new_test'].items()])
text('单改 P2→P3，8B、27B 的新集字段 F1 分别增加 8.72、11.64 个百分点。P3 上追加 Repair 的增益分别为 2.14、0.00 个百分点。27B P3 比 8B P3 每条平均多用 31.45 秒，约为 3.23 倍。以上为相同输入的代理成绩；每条只有一次生成，无法据此估计生成波动或真实临床泛化。')
section('3　六类样本')
cats={'atomic':'单个命题','multi':'多个命题','conditions':'临床条件','modality':'语气、否定与不确定','quantitative':'定量结果','cross_sentence':'跨句条件绑定'}
text('每格为字段 F1 / 严格整条 F1（%，新集每类 40 条）。后者同时检查动词与宾语表达、其他已观察字段和额外字段，任一不合可使整条失分。')
tab(['新集类别']+[arm(a) for a in arms],[[cn]+[' / '.join(f'{100*val(groups["new_test/"+a+"/"+g][k]):.2f}' for k in ('Semantic Field F1','Strict Claim Semantic F1')) for a in arms] for g,cn in cats.items()])
text('原开发集的分组更细。下表沿用原标签把单一类型、多命题、条件、语气、跨句归到对应类；定量另取参考中明确有 quantitative_result 的条目，与其他类重叠。两集分层不可配对，开发集小分母只作描述。')
tab(['开发集类别','条数','原开发集 ID','8B B3 字段 / 整条','27B B3 字段 / 整条'],[[cn,len(ids['dev24'][g]),'、'.join(ids['dev24'][g])]+[' / '.join(pct(groups['dev24/'+m+' P3+Repair/'+g][k]) for k in ('Semantic Field F1','Strict Claim Semantic F1'))for m in ('8B','27B')] for g,cn in cats.items()])
text(link(out/'six_groups.csv','两个数据集 × 六类 × 八组的全指标表')+'。27B B3 在定量类的整条代理 F1 为 100%，跨句类为 0%。跨句类的字段 F1 仍有 85.93%；80 个对齐命题中没有一个满足整条匹配。')
section('4　Repair V2 的实际作用与负收益')
text('一次修改指有明确 before/after 的规则事件。下表仅统计 240 条新集；“正确字段”指命题成功对齐后与参考匹配的观察字段。逐事件按原顺序回放；逐 Evidence 的 F1 还受分母影响，能发现仅比较正确字段数会漏掉的退步。')
tab(['修复臂','实际修改事件','涉及 Evidence / Claim','R1 / R2 / R3 / R4','事件使正确字段数 增/平/减','涉及 Evidence 的字段 F1 升/平/降','引用支持代理下降的 Evidence'],[
    [arm(r['model']+' '+r['prompt']+'+Repair'),r['changed_events'],f"{r.get('affected_evidence',0)} / {r.get('affected_claims',0)}",' / '.join(str(r.get('changed_R'+str(i),0))for i in range(1,5)),' / '.join(str(r.get('event_'+k,0))for k in ('gain','same','loss')),' / '.join(str(len(sensitivity[r['model']+' '+r['prompt']].get('Semantic Field F1',{}).get(k,[])))for k in ('gain','unchanged','loss')),len(sensitivity[r['model']+' '+r['prompt']].get('Source Semantic Support',{}).get('loss',[]))] for r in repairs if r['split']=='new_test'])
text('共 512 次修改，476 次增加了参考匹配字段数，36 次持平，0 次降低该计数。按 Evidence 字段 F1 衡量，8B P2 有 **8 条负向修复**；按引用语义支持代理衡量有 23 条下降。两种负收益口径可能重叠。例 N142 写的是记录测量的方法；8B 把它判为 result。R1 将非法状态键改为 observed，错误的 result 成了可计分预测，精确率下降。这个例子说明 Python 可以修格式，同时使原有语义错误更明显。')
text('R1 修复把类型写进状态键的错误，R2 在严格词面条件下校正极性档位，R3 补方向或极性引用，R4 补三元组引用。守卫拒绝或作用域不确定的跳过事件独立保留。真实临床正向/负向修复率均未测。'+link(out/'repair_counts.json','含开发集、逐规则及跳过次数')+' · '+link(out/'repair_changes.csv','逐事件收益')+' · '+link(out/'repair_paired_sensitivity.json','不同口径的逐条收益与退步 ID'))
section('5　失分归因与冻结决定')
tab(['来源','可直接复核的现象','能得出的判断'],[
 ['模型输出','同一 P3 下，8B/27B 跨句字段 F1 为 67.56% / 85.93%；27B 仍出现改写时间短语。','模型选择影响字段表现。当前记录不能区分模型内部原因与提示理解。'],
 ['Prompt','P3 新增条款明确要求绑定人群、条件和结论，区分方向、强度及统计显著性。两模型换 P3 的字段得分均上升。','收益可定位到整版 Prompt，单条措辞的贡献未做消融。'],
 ['Python 解析与 Repair','N101 为围栏 JSON；N142 语法修复后仍错分；27B P3 的 84 次 scope 跳过没有造成修改。','解析失败、守卫跳过和真实修改分开计数。当前数据不支持为 27B 放宽守卫。'],
 ['Schema','同一年龄人群可同时落在入组条件的 object 和 population；严格整条评价会检查额外的 observed 槽位。','字段归属存在约定。建议记录该歧义；目前不能量化 Schema 造成的独立医学错误率。'],
 ['Gold','N031 的入组命题只在 object 填 younger adults，参考 population 未观察；模型在两处都填。两者均可在原句找到这组人。','参考由模板构造，能核对生成约定；须由独立审核决定哪种表达足够。尚无已确认 Gold 错误率。'],
 ['评价器','同一 N031 的结果命题中，模型把 after 11 weeks 改为 at 11 weeks follow-up。参考同时给出了前句时间与后句 that follow-up 两处锚点。','原文确有跨句时间联系，改写失去逐字出处且可能改变含义。匹配失败可定位，临床含义是否等价仍待审。']
])
thresholds={'json_parse_rate':'JSON Parse Rate','evidence_coverage':'Evidence Coverage','required_declaration_rate':'Required Declaration Rate','required_completeness':'Required Completeness','claim_match_f1_proxy':'Legacy Claim F1','field_match_f1_proxy':'Legacy Field F1','type_accuracy_matched':'Statement Type Accuracy','polarity_direction':'Polarity Direction Accuracy','polarity_exact':'Polarity Exact Accuracy','raw_source_locatability':'Source Locatability'}
tab(['原配置门槛','要求','8B B3 新集','27B B3 新集','27B B3 开发集'],[[defs[k]['zh'],pct(cfg['thresholds'][t])]+[pct(z[k])+(' 达到' if val(z[k])>=cfg['thresholds'][t] else ' 未达') for z in (scores['new_test']['8B P3+Repair'],scores['new_test']['27B P3+Repair'],scores['dev24']['27B P3+Repair'])] for t,k in thresholds.items()])
text('**工程决策：冻结 27B P3 和现有 Repair V2 版本作为可重复的 Stage 1 基线。** 27B P3 在新集达到所列原配置门槛；8B B3 的旧版字段 F1 和精确极性仍低于原阈值。新定义的字段 F1、整条 F1 和条件绑定代理没有预登记通过线。')
text('**医学决策：证据不足以验收临床语义。** 27B B3 新集整条代理 F1 为 60.00%，条件绑定代理为 39.68%。优先人工复核现有跨句样本，区分漏掉条件、错误转述和同义字段归属；同时检查评价器对多种合法锚点的处理。现有结果没有给出扩大字段表或全面重调 Prompt 的依据。真实医学语义正确率、真实过拆/漏拆、人工引用蕴涵率、下游 Judge 改善、临床 QA 或冲突 F1 均为 NA。')
section('6　三级评价和效率全表')
text('下列数值均对应 240 条新集。比例后列出冻结评价器分子/分母，F1 使用其计分分子与分母。字段 F1 的分母覆盖未对齐预测及参考的全部观察字段；一些分类、绑定与极性指标仅在成功对齐命题内计算。开发集与新集全部数值另见 '+link(out/'bilingual_metrics.csv','双语长表')+'。')
keys=list(defs)
assert len(keys)==54 and all(set(v)==set(keys) for ss in scores.values() for v in ss.values())
breaks=[('一级 · 格式和可追溯性',0,10),('二级 · 命题识别与数量',10,20),('三级 · 字段和命题语义代理',20,39),('效率、资源及后处理成本',39,54)]
rows=[]
for level,start,end in breaks:
    text('### '+level)
    sectionrows=[]
    for k in keys[start:end]:
        purpose=notes.get(k,defs[k]['purpose'])
        if k=='Conditional Field Recall':purpose='已对齐命题中，参考已观察的人群、限制或对照字段，与预测匹配的比例。'
        if k=='Throughput':purpose='Evidence/累计生成秒数。双 worker 仍按每次生成时间相加，实际双卡墙钟吞吐另计。'
        if k=='Mean Claim Latency':purpose='总生成秒数/成功解析的原始候选命题数，解析失败的生成成本仍计入分子。'
        if k=='Statement Type Macro F1':purpose+='。以百分数显示。'
        sectionrows.append([k,defs[k]['zh'],purpose]+[detail(k,scores['new_test'][a][k]) for a in arms])
        for split,s in scores.items():
            for a in arms:
                v=s[a][k]
                rows.append(dict(dataset=split,arm=arm(a),level=level,english=k,chinese=defs[k]['zh'],purpose=purpose,
                    value='NA' if val(v) is None else val(v),numerator=v['num'] if isinstance(v,dict) else '',denominator=v['den'] if isinstance(v,dict) else ''))
    tab(['English','中文','评价作用 / 单位']+[arm(a) for a in arms],sectionrows)
with (out/'bilingual_metrics.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
text('耗时和吞吐采用原始生成计时。四个模型×Prompt 组合各 240 次，GPU 生成累计约 7.86 小时；Repair 复用相同原始生成，不重复累加工时。模型装载、等待和完整请求墙钟均未纳入单条耗时。原始证据保留、引用可定位、条件与原文的语义支持为三个不同口径。')
section('7　核验入口')
text(' · '.join([link(out/f,label)for f,label in [('acceptance.json','CPU 验收收据'),('call_identity.csv','960 个任务与逐文件哈希'),('weight_hashes.json','两模型权重及配置哈希'),('group_ids.json','分组题单'),('metrics.json','含分子分母的全部成绩'),('accept.py','原始输出回放与评分脚本')]])+'。')
doc.write_text('\n\n'.join(parts)+'\n')
print(doc)
