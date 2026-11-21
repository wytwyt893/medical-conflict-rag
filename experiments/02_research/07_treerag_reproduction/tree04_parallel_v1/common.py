"""Read-only T2/source utilities shared by two independent experiments."""
from __future__ import annotations
from importlib import import_module
import json
from pathlib import Path
import time

BASE='experiments.02_research.07_treerag_reproduction.'
V=import_module(BASE+'tree04_semantic_protocol_v2.protocol');P=V.P
Q=import_module(BASE+'tree04_semantic_protocol_v2.prepare')
A=import_module(BASE+'tree04_semantic_audit_v1.audit')
U=import_module(BASE+'tree04_semantic_audit_v1.units')
M=import_module(BASE+'tree04_semantic_audit_v1.metrics')
ROOT=P.ROOT;OLD=Q.OLD;V2=OLD.parent/'tree04_protocol_v2_20261121_02'
DEFAULT=OLD.parent/'tree04_parallel_20261121_02'


def inputs():
    candidates=P.T.load_corpus(A.T0/'corpus.jsonl')
    units=P.read_rows(OLD/'evidence_units.jsonl')
    queries=P.read_rows(OLD/'query_review.jsonl')
    if len(candidates)!=56 or sum(u['kind']=='table_recommendation' for u in units)!=106 or len(queries)!=16:
        raise ValueError('Frozen T2 scope changed')
    return candidates,units,queries


def freeze():
    records=Q.verify_history()
    manifest=json.loads((V2/'manifest.json').read_text())
    records+=manifest['files']+manifest['code']+manifest['protected_history']
    execution=json.loads((V2/'execution_manifest.json').read_text());records+=execution['files']
    records += [P.record(f) for f in V2.rglob('*') if f.is_file()]
    unique=list({r['path']:r for r in records}.values());P.verify(unique)
    return unique


def source_context(unit,registry,candidates):
    """Add only actual headings/captions present in the frozen source coverage."""
    spans=V.compact_spans(unit)
    for c in unit['context']:
        if c['kind']=='column_header':
            spans['H1']=dict(span_id=unit['unit_id']+':column_header',kind='column_header',text=c['text'],source_spans=c['source_spans'])
    if unit.get('parent_chunk_ids') and unit.get('passage_id'):
        parent=candidates[unit['parent_chunk_ids'][0]]
        _,passages=registry.reader.passages(parent)
        number=int(unit['passage_id'].rsplit(':',1)[1]);table=passages[number]
        for i,passage in enumerate(passages):
            info=passage.get('infons',{})
            if info.get('type')!='table_caption' or info.get('id')!=table['infons'].get('id'):continue
            text=passage.get('text','')
            if not text:continue
            origin=dict(kind='passage',passage_id=unit['passage_id'].rsplit(':',1)[0]+':'+str(i),char_start=0,char_end=len(text))
            links=registry.source_links(origin)
            if not U.covers([(x['origin_start'],x['origin_end']) for x in links],0,len(text)):continue
            if registry.resolve(origin)!=text:raise ValueError('Table caption identity mismatch')
            spans['K1']=dict(span_id=unit['unit_id']+':table_caption',kind='table_caption',text=text,
                source_spans=[dict(unit_start=0,unit_end=len(text),origin=origin,quote=text,chunk_links=links,covered_by_frozen_chunks=True)])
            break
    for span in spans.values():
        for fragment in span['source_spans']:
            if registry.resolve(fragment['origin'])!=fragment['quote'] or span['text'][fragment['unit_start']:fragment['unit_end']]!=fragment['quote']:
                raise ValueError('Current Unit source text does not match original XML')
    return spans


def public_queries(queries):
    """Targets/condition annotations never enter any encoder or model request."""
    return [dict(query_id=q['query_id'],query=q['query'],kind='published_PICO' if q['query_id'].startswith('published_pico:') else 'authored_condition_probe') for q in queries]


def write_new_json(path,value):
    with path.open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')


def register_branch(directory,shared,files,code,plan):
    write_new_json(directory/'gpu_plan.json',plan)
    manifest=dict(shared_freeze=P.record(shared),files=[P.record(f) for f in files]+[P.record(directory/'gpu_plan.json')],
        code=[P.record(f) for f in code],models=plan.get('models',[]),gpu_used=False,API_calls=0)
    write_new_json(directory/'manifest.json',manifest)
    write_new_json(directory/'gpu_approval.json',dict(gpu_approved=False,closed=False,manifest_sha256=P.fingerprint(directory/'manifest.json')['sha256']))


def validate_branch(directory,*,approved=False):
    manifest=json.loads((directory/'manifest.json').read_text())
    P.verify(manifest['files']+manifest['code']+[manifest['shared_freeze']])
    shared=json.loads(P.path(manifest['shared_freeze']['path']).read_text());P.verify(shared['protected_files'])
    if approved:
        a=json.loads((directory/'gpu_approval.json').read_text())
        if a.get('gpu_approved') is not True or a.get('manifest_sha256')!=P.fingerprint(directory/'manifest.json')['sha256']:
            raise PermissionError('This independent new GPU batch has not been approved')
    return manifest,json.loads((directory/'gpu_plan.json').read_text())


def reserve_idle(*,reader=None,sleeper=time.sleep,lock_directory=None):
    """Project-local advisory locks avoid A/B choosing the same card concurrently.

    Does not reserve GPU against other researchers; real occupancy is still checked
    twice. This function is called only after explicit GPU approval validation.
    """
    import fcntl
    from scripts.watch_gpu import read_snapshot,is_idle
    reader=reader or read_snapshot
    directory=lock_directory or ROOT/'artifacts/tmux/tree04_parallel_gpu_locks'
    directory.mkdir(parents=True,exist_ok=True)
    first=reader((0,1));handles=[]
    try:
        for i,d in first.items():
            if not is_idle(d,max_memory_mib=0):continue
            handle=(directory/f'gpu{i}.lock').open('a+')
            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:handle.close();continue
            handles.append((i,handle))
            # Claim one candidate, leaving the other card available to the other branch.
            break
        if not handles:raise RuntimeError('No unclaimed strictly idle GPU; stop without retry')
        sleeper(30);second=reader((0,1));i,handle=handles[0]
        if first[i]['uuid']!=second[i]['uuid'] or not is_idle(second[i],max_memory_mib=0):
            raise RuntimeError('Chosen GPU did not remain strictly idle on both checks')
        return i,handle,dict(first=first,second=second,interval_seconds=30,lock_scope='this project only')
    except BaseException:
        for _,handle in handles:handle.close()
        raise
