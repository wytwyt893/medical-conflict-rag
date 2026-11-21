#!/usr/bin/env python3
"""CPU-only UI finalization: add per-row delivery badges; preserve original HTML."""
from importlib import import_module
from pathlib import Path
import argparse,json,re,sys

ROOT=Path(__file__).resolve().parents[4];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
C=import_module('experiments.02_research.07_treerag_reproduction.tree04_parallel_v1.common')


def finalize(run):
    output=run/'t2_direct_review_with_delivery.html'
    if output.exists():raise FileExistsError(output)
    html=(run/'t2_direct_review.html').read_text()
    pattern=r'(<script id="data" type="application/json">)([\s\S]*?)(</script>)'
    data=json.loads(re.search(pattern,html).group(2))
    stats={(r['query_id'],r['method']):r for r in C.P.read_rows(run/'delivery_metrics.jsonl')}
    units={u['unit_id']:u for u in C.P.read_rows(run/'direct_units.jsonl')}
    for s in data['stats']:
        s['flow']=[{k:r[k] for k in ('unit_id','row_present','required_source_context_present','missing_context_kinds','context_incomplete')}
                   for r in stats[s['query_id'],s['method']]['flow']]
    for u in data['catalog']:
        raw=units[u['unit_id']];u['equivalence_id']=raw['equivalence_id']
        u['context_XML_sources']=[dict(kind=s['kind'],text=s['text'],origins=[f['origin'] for f in s['source_spans']]) for s in raw['contexts']]
    payload=json.dumps(data,ensure_ascii=False).replace('<','\\u003c')
    m=re.search(pattern,html);html=html[:m.start(2)]+payload+html[m.end(2):]
    marker="el('pre',u.quote,art);let c=el('details',undefined,art);"
    extension="""el('pre',u.quote,art);
let delivery=[];for(const method of ['Flat-BGE','T2-Chunk','T2-Direct']){let st=d.stats.find(s=>s.query_id===id&&s.method===method),flows=st.flow.filter(f=>u.alias_unit_ids.includes(f.unit_id));let row=flows.some(f=>f.row_present),full=flows.some(f=>f.required_source_context_present);let missing=Array.from(new Set(flows.filter(f=>f.row_present).flatMap(f=>f.missing_context_kinds)));delivery.push(method+': '+(u.kind==='navigation_caption'?'图注，不计医学行':('正文'+(row?'在场':'未完整交付')+'；原文上下文'+(full?'完整':'未完整交付')+(missing.length?'（缺'+missing.join(', ')+')':''))))}el('p',delivery.join(' | '),art);
let c=el('details',undefined,art);"""
    if html.count(marker)!=1:raise ValueError('Unexpected review template; do not patch heuristically')
    html=html.replace(marker,extension)
    output.write_text(html)
    C.write_new_json(run/'review_finalization_manifest.json',dict(code=C.P.record(Path(__file__)),
        source_files=[C.P.record(run/n) for n in ('t2_direct_review.html','delivery_metrics.jsonl','direct_units.jsonl')],
        output=C.P.record(output),GPU_calls=0,model_calls=0,no_retrieval_rerun=True))
    print(output)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path,
        default=C.DEFAULT.parent/'tree04_t2_direct_20261121_03');args=ap.parse_args();finalize(args.run.resolve())
