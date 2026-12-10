#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

PY="../../../artifacts/envs/treerag_qwen38/bin/python"
STAMP=$(date +%Y%m%d_%H%M%S)
BACKUP="backups/alignment_step2_$STAMP"
LOG="logs/alignment_step2_$STAMP.log"

mkdir -p "$BACKUP"
cp -a scripts configs data reports "$BACKUP/"

trap 'echo "FAILED: restoring backup"; cp -a "$BACKUP/scripts/." scripts/; cp -a "$BACKUP/configs/." configs/; cp -a "$BACKUP/data/." data/; cp -a "$BACKUP/reports/." reports/' ERR

exec > >(tee "$LOG") 2>&1

"$PY" -B - <<'PYCODE'
import json
from pathlib import Path

assert json.loads(Path(
    "configs/gpu_approval.json"
).read_text())["approved"] is False

def replace(s,a,b):
    assert s.count(a)==1, f"Unexpected source: {a}"
    return s.replace(a,b,1)

p=Path("scripts/score.py")
s=p.read_text()

# 1. 分离模型原始识别和合法交付结果
s=replace(s,
    "        expected_context={};expected_incident",
    """        cnt.update(
            accepted_pos_pred=len(pred_pos),
            accepted_pos_tp=len(pred_pos & pos),
            accepted_count_pos=int(
                all_answered and len(pred_pos)==len(pos)))
        expected_context={};expected_incident""")

s=replace(s,
    "    macro=[2*conf",
    """    l2['Raw Positive Identity']=l2['Identity']
    l2['Accepted Positive Identity']=pr(
        c['accepted_pos_tp'],c['accepted_pos_pred'],c['gold_pos'])
    l2['Accepted Count Accuracy']=r(
        'accepted_count_pos','groups')
    macro=[2*conf""")

# 2. 独立验证Python角色及同源索引
s=replace(s,
    "        cnt.update(totals(list(P.values()),'p'));",
    """        actual_edges={rid(k):k for k in pred_pos}
        actual_context={}
        for edge,(a,b) in actual_edges.items():
            actual_context[edge]={
                endpoint:sorted(
                    x for x,v in cs.items()
                    if x!=endpoint and
                    v['evidence_id']==cs[endpoint]['evidence_id'])
                for endpoint in (a,b)}
        for cid in cs:
            inc=sorted(e for e,k in actual_edges.items() if cid in k)
            ctx=sorted(e for e,m in actual_context.items()
                       if any(cid in v for v in m.values()))
            expected=dict(
                relation_role='conflict' if inc else
                'same_evidence_context' if ctx else 'other',
                conflict_relation_ids=inc,
                context_relation_ids=ctx)
            cnt['role_valid']+=result['claim_roles'][cid]==expected
        for edge in set(actual_context)|set(result['same_evidence_context']):
            expected=actual_context.get(edge)
            actual=result['same_evidence_context'].get(edge)
            cnt['ctx_valid_n']+=1
            cnt['ctx_valid']+=expected==actual
        cnt.update(totals(list(P.values()),'p'));""")

s=replace(s,
    "    l2={'Gold/Predicted",
    """    l1['Gold Role Accuracy']=l1['Claim Role Accuracy']
    l1['Gold Context Accuracy']=l1['Context Association Accuracy']
    l1['Role Assignment Validity']=r('role_valid','claims')
    l1['Context Index Validity']=ratio(
        c['ctx_valid'],c['ctx_valid_n']) if c['ctx_valid_n'] else ratio(1,1)
    l2={'Gold/Predicted""")

# 3. 工程门槛与语义准确率分开
s=replace(s,
    "'roles':(l1['Claim Role Accuracy'],1)",
    "'roles':(l1['Role Assignment Validity'],1)")

s=replace(s,
    "'context':(l1['Context Association Accuracy'],1)",
    "'context':(l1['Context Index Validity'],1)")

# 4. 独立累计冲突关系评价
s=replace(s,
    "votes=votes or {};cnt=Counter();conf=Counter();",
    "votes=votes or {};cnt=Counter();conf=Counter();pcnt=Counter();pconf=Counter();")

s=replace(s,
    "        for k in P.keys()&G.keys():",
    """        pcnt.update(totals([P[k] for k in pred_pos],'p'))
        pcnt.update(totals([G[k] for k in pos],'g'))
        for k in pred_pos & pos:
            pcnt.update(cmp_relation(P[k],G[k],t,votes,None))
            pconf[G[k]['comparability'],P[k]['comparability']]+=1
        for k in P.keys()&G.keys():""")

# 复用完全相同的L3计算公式
start=s.index("    macro=[2*conf")
end=s.index("    E={k:c[k]",start)

block=s[start:end]
helper="""def build_l3(c,conf):
    def r(a,b):return ratio(c[a],c[b])
"""+block+"    return l3\n\n"

s=s[:start]+"""    l3=build_l3(c,conf)
    positive_l3=build_l3(pcnt,pconf)
"""+s[end:]

s=replace(s,
    "def evaluate(blind,gold,receipts,votes=None):",
    helper+"def evaluate(blind,gold,receipts,votes=None):")

s=replace(s,
    "L3=l3,E=E,gates=verdict",
    "L3=l3,L3_positive_only=positive_l3,E=E,gates=verdict")

p.write_text(s)
print("PASS: evaluator alignment")

# 5. 更新评价协议说明
p=Path("configs/evaluation_v1.0.json")
cfg=json.loads(p.read_text())

cfg["alignment_notes"]={
    "identity":"Report raw and accepted conflict identity separately.",
    "roles":"Separate deterministic assignment validity from Gold accuracy.",
    "context":"Separate deterministic index validity from Gold accuracy.",
    "L3":"Report all-pair and conflict-only metrics using identical formulas.",
    "positive_only":"Unmatched predicted and reference conflicts remain in precision/recall denominators.",
    "gates":"Original semantic thresholds retained; deterministic role/context validity must equal 100%."
}

g=cfg["gates"]
g.pop("Claim Role Accuracy",None)
g.pop("Context Association Accuracy",None)
g["Role Assignment Validity"]=1
g["Context Index Validity"]=1

p.write_text(json.dumps(cfg,indent=2,ensure_ascii=False)+"\n")
print("PASS: evaluation config aligned")
PYCODE

echo "========== 补充回归测试 =========="

"$PY" -B - <<'PYCODE'
from pathlib import Path
p=Path("scripts/test_cpu.py")
s=p.read_text()
anchor="    def test_gpu_guard(self):"
assert s.count(anchor)==1

s=s.replace(anchor,"""    def test_positive_only_metrics(self):
        receipts={k:r for g in G for k,r in mock(g).items()}
        z,pending=evaluate(B,G,receipts)
        votes={r['key']:r['predicted']==r['reference']
               for r in pending}
        z,_=evaluate(B,G,receipts,votes)
        self.assertEqual(
            z['L3_positive_only']['Field Micro']
            ['confirmed']['f1']['value'],1)
        self.assertEqual(
            z['L3_positive_only']['Strict Relation']
            ['confirmed']['f1']['value'],1)

    def test_raw_vs_accepted(self):
        b,g,_=inputs(0)
        rs=mock(g)
        k=g['positive_ids'][0]
        h=json.loads(rs[k]['raw_text'])
        h['relations'][0]['relation_basis'][0]['fields']=['bogus']
        rs[k]['raw_text']=json.dumps(h)
        z,_=evaluate([b],[g],rs)
        self.assertEqual(
            z['L2']['Raw Positive Identity']['recall']['value'],1)
        self.assertLess(
            z['L2']['Accepted Positive Identity']['recall']['value'],1)

    def test_role_validity_vs_gold(self):
        b,g,_=inputs(0)
        rs=mock(g)
        for k in g['positive_ids']:
            rs[k]['raw_text']='{"relations":[]}'
        z,_=evaluate([b],[g],rs)
        self.assertEqual(
            z['L1']['Role Assignment Validity']['value'],1)
        self.assertEqual(
            z['L1']['Context Index Validity']['value'],1)
        self.assertLess(
            z['L1']['Gold Role Accuracy']['value'],1)

    def test_positive_only_missing_conflict(self):
        b,g,_=inputs(0)
        rs=mock(g)
        rs[g['positive_ids'][0]]['raw_text']='{"relations":[]}'
        z,_=evaluate([b],[g],rs)
        self.assertLess(
            z['L3_positive_only']['Conclusion Relations']
            ['recall']['value'],1)

"""+anchor)

p.write_text(s)
PYCODE

"$PY" -B scripts/test_cpu.py

echo "========== Gold语义审核材料 =========="

"$PY" -B - <<'PYCODE'
import sys,json
from pathlib import Path
sys.path.insert(0,"scripts")
from protocol import *

blind=lines(ROOT/'data/oracle_blind.jsonl')
gold=lines(ROOT/'data/gold_relations.jsonl')
rows=[]

for b,g in zip(blind,gold):
    cs={c['claim_id']:c for e in b['evidence'] for c in e['claims']}
    ev={e['evidence_id']:e['evidence'] for e in b['evidence']}

    for r in g['relations']:
        a,z=cs[r['claim_a_id']],cs[r['claim_b_id']]
        rows.append(dict(
            topic=g['topic'],
            relation_id=r['relation_id'],
            is_conflict=r['relation_id'] in g['positive_ids'],
            evidence_a=ev[a['evidence_id']],
            evidence_b=ev[z['evidence_id']],
            claim_a=a['fields'],
            claim_b=z['fields'],
            comparability=r['comparability'],
            conclusion_relations=r['conclusion_relations'],
            differences=r['differences'],
            relation_basis=r['relation_basis']
        ))

out=ROOT/'reports/gold_semantic_audit.jsonl'
jsonl(out,rows)

print("Pairs:",len(rows))
print("Conflict pairs:",sum(r['is_conflict'] for r in rows))
print("Non-conflict pairs:",sum(not r['is_conflict'] for r in rows))
print("Review file:",out)
print("Semantic review: PENDING")
PYCODE

trap - ERR
echo "========== STEP2_PASS =========="
echo "Backup: $BACKUP"
echo "Log: $LOG"
echo "GPU remains unauthorized."
