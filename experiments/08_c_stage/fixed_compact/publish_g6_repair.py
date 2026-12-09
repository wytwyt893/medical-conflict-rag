"""Publish a complete repair only after independently checking full ID coverage and preserved predictions."""
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'artifacts/runs/03_benchmark/tempomed'
SOURCE = BASE / 'partner_setr_e1_4b_judge4_reason8_20261209_01'
RUN = BASE / 'g6_invalid69_repair_20261209_01'
TABLE_SUFFIX = '医学 RAG 架构消融与成绩总表.md'


def read(path):
    return json.loads(path.read_text())


def unique(rows):
    by_id = {r['question_id']: r for r in rows}
    if len(rows) != len(by_id):
        raise ValueError('duplicate question IDs')
    return by_id


def publish():
    source = unique([read(p) for shard in ('gpu0','gpu1') for p in (SOURCE/shard/'samples').glob('*.json')])
    merged = unique(read(RUN/'merged_predictions.json'))
    plan = read(RUN/'plan.json')
    repairs = unique([read(p) for sub in ('offline_samples','live24/samples') for p in (RUN/sub).glob('*.json')])
    assert len(source)==len(merged)==721 and set(source)==set(merged)
    assert len(repairs)==69 and set(repairs)==set(plan['offline']+plan['live'])=={i for i,r in source.items() if r['answer'] is None}
    assert all(row['answer']==repairs.get(i,source[i])['answer'] for i,row in merged.items())
    result = read(RUN/'merged_score.json')
    scored=unique(result['details'])
    assert result['denominator']==721 and set(scored)==set(source)
    assert Counter(r['status'] for r in scored.values())==result['counts']
    c=Counter(result['counts'])
    assert c['missing']==0 and sum(c.values())==721
    acc=f"{c['correct']/721:.2%}"
    matches = list((ROOT / 'docs').glob('*' + TABLE_SUFFIX))
    if len(matches) != 1:
        raise ValueError(f'Expected one architecture table, found {matches}')
    doc = matches[0]
    text=doc.read_text()
    old_row=next(line for line in text.splitlines() if line.startswith('| G6 |'))
    target=f"**{c['correct']}/721（{acc}）**"
    new_row=old_row.replace('**510/721（70.74%）**',target)
    heading='### G6 无效题工程补跑'
    stamp='**69 题补跑已合并。**'
    if stamp in text:
        assert target in old_row
        return
    assert heading in text and '**510/721（70.74%）**' in old_row
    report=(f"{stamp}正确 {c['correct']}、有效错答 {c['incorrect']}、合法弃答 {c['unknown']}、无效 {c['invalid']}；"
            f"ACC {acc}，较原始全量新增 {c['correct']-510} 题。652 题原预测保持一致。"
            f"[合并评分](../{RUN.relative_to(ROOT)}/merged_score.json)")
    updated=text.replace(old_row,new_row,1).replace(heading,heading+'\n\n'+report+'\n',1)
    updated=updated.replace('完整合并成绩待 69 道均有新记录后登记，分母仍为 721。','合并成绩分母为 721。')
    tmp=doc.with_name(doc.name+f'.{os.getpid()}.tmp')
    try:
        tmp.write_text(updated)
        if doc.read_text()!=text:
            raise RuntimeError('Concurrent table edit; refusing to overwrite')
        os.replace(tmp,doc)
    finally:
        tmp.unlink(missing_ok=True)


if __name__=='__main__':
    import sys
    if '--wait' in sys.argv:
        # Exit on an upstream stop. A reviewed continuation can invoke this file after scoring.
        while not (RUN/'merged_score.json').exists():
            if read(RUN/'status.json').get('stage')=='已停止':
                sys.exit(0)
            time.sleep(10)
    publish()
