#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

PY="../../../artifacts/envs/treerag_qwen38/bin/python"
STAMP=$(date +%Y%m%d_%H%M%S)
BACKUP="backups/alignment_step1_$STAMP"
LOG="logs/alignment_step1_$STAMP.log"

mkdir -p "$BACKUP"
cp -a scripts configs data reports "$BACKUP/"

rollback() {
    echo "FAILED: restoring backup"
    for d in scripts configs data reports; do
        cp -a "$BACKUP/$d/." "$d/"
    done
}
trap rollback ERR

(
echo "========== 1. 审批状态检查 =========="

"$PY" -B - <<'PYCODE'
import json
from pathlib import Path
p = Path("configs/gpu_approval.json")
assert json.loads(p.read_text())["approved"] is False
print("GPU approval: false")
PYCODE

echo "========== 2. 工程逻辑修复 =========="

"$PY" -B - <<'PYCODE'
from pathlib import Path

def replace_once(text, old, new):
    assert text.count(old) == 1, f"Unexpected source: {old}"
    return text.replace(old, new, 1)

p = Path("scripts/protocol.py")
s = p.read_text()

# 保留离线全量评价接口，增加在线交付模式。
s = replace_once(
    s,
    "def finalize(claims,raw,allowed):",
    "def finalize(claims,raw,allowed,*,conflict_only=False):"
)

s = replace_once(
    s,
    "    role,context=roles(claims,edges)",
    """    role,context=roles(claims,edges)
    deferred=sorted(k for k,v in role.items()
                    if v['relation_role']=='other')
    if conflict_only:
        edges=[r for r in edges if conflict(r)]
        support={r['relation_id']:support[r['relation_id']]
                 for r in edges}"""
)

s = replace_once(
    s,
    "deferred_candidate_ids=[]",
    "deferred_candidate_ids=deferred"
)

p.write_text(s)
print("PASS: P3 index and conflict-only delivery")

# 评分仍使用全部合法关系，最终交付只输出冲突。
p = Path("scripts/score.py")
s = p.read_text()
s = replace_once(
    s,
    "finalize(cs,raw,set(candidates(cs))))",
    "finalize(cs,raw,set(candidates(cs)),conflict_only=True))"
)
p.write_text(s)
print("PASS: offline/online separation")

# 合法空状态等价，不放宽 uncertainty。
p = Path("scripts/build.py")
s = p.read_text()
s = replace_once(
    s,
    "    if s==t and equiv(v,w):return None",
    """    if s==t and equiv(v,w):return None
    empty={'not_reported','not_applicable'}
    if s in empty and t in empty and v is None and w is None:
        return None"""
)
p.write_text(s)
print("PASS: legitimate empty-state equivalence")

# 新增针对性测试。
p = Path("scripts/test_cpu.py")
s = p.read_text()
s = replace_once(
    s,
    "    def test_gpu_guard(self):",
    """    def test_deferred_candidates(self):
        for ix in range(len(B)):
            _,g,cs=inputs(ix)
            z=finalize(cs,[wire(r) for r in g['relations']],
                       set(candidates(cs)))
            expected=sorted(k for k,v in z['claim_roles'].items()
                            if v['relation_role']=='other')
            self.assertEqual(z['deferred_candidate_ids'],expected)

    def test_conflict_only_delivery(self):
        for ix in range(len(B)):
            _,g,cs=inputs(ix)
            raw=[wire(r) for r in g['relations']]
            all_rel=finalize(cs,raw,set(candidates(cs)))
            online=finalize(cs,raw,set(candidates(cs)),
                            conflict_only=True)
            self.assertEqual(
                online['relations'],
                [r for r in all_rel['relations'] if conflict(r)])
            self.assertEqual(online['claims'],cs)
            self.assertEqual(online['claim_roles'],
                             all_rel['claim_roles'])
            self.assertEqual(
                online['same_evidence_context'],
                all_rel['same_evidence_context'])
            self.assertEqual(set(online['basis_lookup']),
                             set(g['positive_ids']))

    def test_legitimate_empty_equivalence(self):
        from build import diff
        def claim(state,value=None):
            return {'fields':{'population':
                    {'state':state,'value':value}}}
        self.assertIsNone(diff(
            claim('not_reported'),
            claim('not_applicable'),'population'))
        self.assertEqual(diff(
            claim('uncertain'),
            claim('not_reported'),'population'
        )['comparison_status'],'uncertain')
        self.assertEqual(diff(
            claim('observed','adults'),
            claim('not_reported'),'population'
        )['comparison_status'],'missing')

    def test_gpu_guard(self):"""
)
p.write_text(s)
print("PASS: three regression tests added")
PYCODE

echo "========== 3. 重建Stage2参考数据 =========="
"$PY" -B scripts/build.py

echo "========== 4. CPU单元测试 =========="
"$PY" -B scripts/test_cpu.py

echo "========== 5. 修复前后数据对比 =========="

"$PY" -B - "$BACKUP" <<'PYCODE'
import sys,json
from pathlib import Path
from collections import Counter

def load(p):
    return [json.loads(x) for x in p.read_text().splitlines()]

backup=Path(sys.argv[1])
old=load(backup/"data/gold_relations.jsonl")
new=load(Path("data/gold_relations.jsonl"))

assert load(backup/"data/oracle_blind.jsonl")==load(
    Path("data/oracle_blind.jsonl"))

def stats(rows):
    rel=[r for g in rows for r in g["relations"]]
    return {
        "groups":len(rows),
        "pairs":len(rel),
        "positive":sum(len(g["positive_ids"]) for g in rows),
        "differences":sum(len(r["differences"]) for r in rel),
        "difference_status":dict(Counter(
            d["comparison_status"]
            for r in rel for d in r["differences"]))
    }

a,b=stats(old),stats(new)
print("BEFORE:",json.dumps(a))
print("AFTER: ",json.dumps(b))

assert a["pairs"]==b["pairs"]==100
assert a["positive"]==b["positive"]==45
assert all(x["positive_ids"]==y["positive_ids"]
           for x,y in zip(old,new))

print("PASS: Evidence and Claim inputs unchanged")
print("PASS: conflict labels unchanged")
print("PASS: 100 pairs, 45 positive, 55 negative")
PYCODE

echo "========== STEP1_PASS =========="

) 2>&1 | tee "$LOG"

trap - ERR
echo "Backup: $BACKUP"
echo "Log: $LOG"
echo "GPU remains unauthorized."
