#!/usr/bin/env python3
"""Final Tree04 comparison, exclusively from frozen local vectors and original XML."""
from __future__ import annotations
from collections import Counter
from datetime import datetime
from importlib import import_module
from pathlib import Path
import argparse,csv,json,resource,subprocess,sys,time
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[4];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
BASE='experiments.02_research.07_treerag_reproduction.'
D=import_module(BASE+'tree04_t2_direct_v1.adapter');C=D.C
A=import_module(BASE+'tree04_parallel_v1.route_a')
PREVIOUS=C.DEFAULT;DEFAULT=PREVIOUS.parent/'tree04_t2_direct_20261121_03'


def candidate_annotations(queries,notes,groups):
    """Fixed source-first candidate catalog. Never observes any retrieval score or result."""
    result=[]
    for i,q in enumerate(queries):
        n=notes[q['query_id']];hints=set(n['candidate_target_unit_ids'])
        candidates=[]
        for g in groups:
            u=g['representative']
            if u['kind']!='table_recommendation':continue
            candidates.append(dict(unit_id=u['unit_id'],equivalence_id=u['equivalence_id'],alias_unit_ids=g['alias_unit_ids'],
                group_id=g['group_id'],document_id=u['document_id'],parent_chunk_ids=g['parent_chunk_ids'],
                row_number=u['row_number'],original_quote=u['row']['text'],
                necessary_source_context=[dict(context_id=s['context_id'],kind=s['kind'],text=s['text']) for s in u['contexts']],
                source_catalog='direct_units.jsonl',source_span_ref=u['unit_id'],
                explicit_condition_observations=u['condition_observations'],
                condition_wording_relation=D.lexical_relation(u['condition_observations'],n.get('condition_candidates',{})),
                condition_difference_is_error=None,query_needs_contrast_evidence=None,
                registered_source_hint=bool(hints & set(g['alias_unit_ids'])),necessary_evidence=None,
                context_incomplete=u['context_incomplete'],unresolved_reasons=u['unresolved_reasons'],warnings=u['warnings'],
                human_review_status='pending',reviewer=None,review_notes=''))
        result.append(dict(query_id=q['query_id'],query=q['query'],kind=q['kind'],
            review_priority='first_probe' if q['kind']=='authored_condition_probe' else 'representative_PICO' if i in (0,3,6,9) else 'additional_PICO',
            source_hints_are_gold=False,human_verified=False,gold_complete=False,reviewer=None,
            required_evidence_groups=[],candidates=candidates,
            caution='All clinical groups are shown in original source order, independent of results; hints are not required medical evidence.'))
    return result


def summarize(record,direct,groups,notes,by_unit,counter):
    is_direct=record['method']=='T2-Direct'
    flow=D.delivery(direct,group_ids=record['selected_group_ids'],groups=groups) if is_direct else D.delivery(direct,chunk_ids=set(record['chunk_ids']))
    rows={x['equivalence_id'] for x in flow if x['row_present']}
    full={x['equivalence_id'] for x in flow if x['required_source_context_present']}
    blocked={x['equivalence_id'] for x in flow if x['required_source_context_present'] and x['context_incomplete']}
    note=notes[record['query_id']];targets={by_unit[uid]['equivalence_id'] for uid in note['candidate_target_unit_ids']}
    observed=[]
    for eq in rows:
        u=next(u for u in direct if u['equivalence_id']==eq)
        observed.append(D.lexical_relation(u['condition_observations'],note.get('condition_candidates',{})))
    if is_direct:
        chosen=[g for gid in record['selected_group_ids'] for g in groups if g['group_id']==gid]
        repeated=D.render(chosen,share_context=False)[0]
        duplicate_tokens=None
        shared_saving=counter(repeated)-record['tokens']
        nav=record['navigation_count'];count=record['final_unit_count'];chunk_count=len({c for g in chosen for c in g['parent_chunk_ids']})
    else:
        texts=[h['text'] for h in record['hits']];unique=list(dict.fromkeys(texts))
        duplicate_tokens=record['tokens']-counter('\n\n'.join(unique));shared_saving=None
        nav=sum(h['structure_refs'].get('kind')!='table' for h in record['hits']);count=chunk_count=len(record['chunk_ids'])
    found=targets & full
    complete_ids=[x['unit_id'] for x in flow if x['required_source_context_present'] and not x['context_incomplete']]
    return dict(query_id=record['query_id'],kind=record['kind'],method=record['method'],tokens=record['tokens'],
        returned_items=count,mapped_original_chunks=chunk_count,complete_source_rows=len(full),visible_rows=len(rows),
        rows_missing_required_context=len(rows-full),known_context_incomplete_rows=len(blocked),
        source_complete_without_known_unresolved=len(full-blocked),human_confirmed_understandable_rows=None,
        navigation_items=nav,source_hint_covered=len(found),source_hint_total=len(targets),
        source_hint_fraction=len(found)/len(targets),source_hint_all_covered=found==targets,
        covered_hint_equivalence_ids=sorted(found),complete_equivalence_ids=sorted(full),
        condition_wording_matches=observed.count('wording_matches'),
        condition_wording_differences=observed.count('different_explicit_condition'),condition_wording_unknown=observed.count('unknown'),
        clinical_condition_error_rate=None,medical_Recall=D.recall(complete_ids,note,by_unit),
        exact_duplicate_Chunk_text_tokens=duplicate_tokens,shared_context_saving_vs_same_rows_repeated=shared_saving,
        irrelevant_context_tokens=None,non_hint_complete_rows=len(full-targets),
        non_hint_means='not in source hints; may be relevant contrast, not automatically irrelevant',
        flow=flow)


def run(output):
    started=time.monotonic();output.mkdir(exist_ok=False)
    snapshot=output/'code_snapshot';snapshot.mkdir()
    for p in Path(__file__).parent.glob('*.py'):(snapshot/p.name).write_bytes(p.read_bytes())
    for b in ('route_a_t2_only','route_b_t3_lite'):C.validate_branch(PREVIOUS/b)
    shared=json.loads((PREVIOUS/'shared_freeze_manifest.json').read_text())
    protected=list({r['path']:r for r in shared['protected_files']+[C.P.record(f) for f in PREVIOUS.rglob('*') if f.is_file()]}.values())
    C.write_new_json(output/'historical_manifest.json',dict(protected_files=protected))
    candidates,units,_=C.inputs();by_unit={u['unit_id']:u for u in units};reg=C.U.SpanRegistry(candidates)
    direct=D.build_units(candidates,units,reg)
    old=PREVIOUS/'route_a_t2_only';oldrun=old/'gpu_run_01'
    groups=D.build_groups(C.P.read_rows(old/'row_index_inputs.jsonl'),direct)
    queries=C.P.read_rows(old/'queries.jsonl');notes={n['query_id']:n for n in C.P.read_rows(old/'annotation_pending.jsonl')}
    C.P.write_rows(output/'direct_units.jsonl',direct);C.P.write_rows(output/'direct_groups.jsonl',groups)
    # Save candidate audit before loading ranks/vectors; selection cannot favor C results.
    ann=candidate_annotations(queries,notes,groups)
    C.P.write_rows(output/'evidence_gold_candidates.jsonl',ann)
    C.write_new_json(output/'gold_candidate_creation.json',dict(created_before_score_loading=True,
        priority_rule='all 4 probes; original PICO indices 0,3,6,9; all 53 distinct clinical rows per query',
        manual_Gold_count=0,annotations=C.P.record(output/'evidence_gold_candidates.jsonl')))
    from transformers import AutoTokenizer
    import numpy as np
    tok=AutoTokenizer.from_pretrained(C.P.model_path('qwen3_4b_instruct_2507'),local_files_only=True,trust_remote_code=False)
    counter=lambda t:len(tok.encode(t,add_special_tokens=False))
    qv=np.load(oldrun/'query_vectors.npy',allow_pickle=False);rv=np.load(oldrun/'row_vectors.npy',allow_pickle=False)
    from medical_conflict_rag.retrieval import DenseIndex,EncoderSpec
    from medical_conflict_rag.data import CorpusItem
    fm=json.loads((oldrun/'flat_index/manifest.json').read_text())
    # DenseIndex v1 stores a vector fingerprint, not a pathname. Reuse its strict loader.
    fv=DenseIndex.load(oldrun/'flat_index',tuple(CorpusItem(c,c.text) for c in candidates),EncoderSpec(**fm['encoding']))._vectors
    ids=[c.candidate_id for c in candidates]
    if fm['candidate_ids']!=ids or qv.shape!=(16,1024) or rv.shape!=(57,1024):raise ValueError('Vector cache identity mismatch')
    identity=json.loads((oldrun/'row_vector_identity.json').read_text())
    if identity['group_ids']!=[g['group_id'] for g in groups] or identity['encoder']['revision']!='5617a9f61b028005a4858fdac845db406aefb181':
        raise ValueError('Wrong cached embedding model/group order')
    history=C.P.read_rows(oldrun/'retrieval_results.jsonl');records=[];summaries=[];aux=[]
    counts=json.loads((old/'token_counts.json').read_text())['counts'];rank_seconds=0
    for qi,q in enumerate(queries):
        mark=time.monotonic();rowrank=A.rank_vectors(rv,qv[qi],[g['group_id'] for g in groups])
        cached=next(r for r in history if r['query_id']==q['query_id'] and r['method']=='t2_rows' and r['token_budget']==4096)
        assert [x['id'] for x in rowrank]==[x['id'] for x in cached['row_rank_groups']]
        assert all(abs(a['score']-b['score'])<1e-6 for a,b in zip(rowrank,cached['row_rank_groups']))
        flat=A.rank_vectors(fv,qv[qi],ids)
        ranks=dict(Flat_BGE=[dict(candidate_id=h['id'],score=h['score']) for h in flat],T2_Chunk=A.project_groups(rowrank,groups,ids))
        rank_seconds+=time.monotonic()-mark
        for method,rank in ranks.items():
            result=A.final_context(rank,candidates,counts,budget=4096,token_counter=counter)
            hist=next(r for r in history if r['query_id']==q['query_id'] and r['method']=={'Flat_BGE':'flat_bge','T2_Chunk':'t2_rows'}[method] and r['token_budget']==4096)
            assert result['chunk_ids']==hist['chunk_ids'] and result['tokens']==hist['tokens']
            rec=dict(query_id=q['query_id'],kind=q['kind'],method=method.replace('_','-'),**result,
                text='\n\n'.join(h['text'] for h in result['hits']),ranked_candidates=rank)
            records.append(rec);summaries.append(summarize(rec,direct,groups,notes,by_unit,counter))
        packed=D.pack(rowrank,groups,counter,budget=4096)
        rec=dict(query_id=q['query_id'],kind=q['kind'],method='T2-Direct',**packed,row_rank=rowrank)
        records.append(rec);summaries.append(summarize(rec,direct,groups,notes,by_unit,counter))
        repeated=D.pack(rowrank,groups,counter,budget=4096,share_context=False)
        rrec=dict(query_id=q['query_id'],kind=q['kind'],method='T2-Direct',**repeated)
        rs=summarize(rrec,direct,groups,notes,by_unit,counter)
        aux.append(dict(query_id=q['query_id'],**repeated,source_hint_covered=rs['source_hint_covered'],
            source_hint_total=rs['source_hint_total'],complete_source_rows=rs['complete_source_rows']))
    C.P.write_rows(output/'retrieval_results.jsonl',records);C.P.write_rows(output/'delivery_metrics.jsonl',summaries)
    C.P.write_rows(output/'repeated_context_diagnostic.jsonl',aux)
    columns=[k for k,v in summaries[0].items() if not isinstance(v,(list,dict))]
    with (output/'t2_direct_comparison.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');writer.writeheader()
        for s in summaries:writer.writerow({k:('NA' if v is None else v) for k,v in s.items() if k in columns})
    registry_check=dict(original_chunks=len(candidates),units=len(direct),clinical_units=sum(u['kind']=='table_recommendation' for u in direct),
        navigation_units=sum(u['kind']=='navigation_caption' for u in direct),exact_groups=len(groups),
        verified_original_Chunk_fragments=reg.checked_fragments,source_context_count=sum(len(u['contexts']) for u in direct),
        unresolved_units=[dict(unit_id=u['unit_id'],reasons=u['unresolved_reasons']) for u in direct if u['context_incomplete']],
        note='source completeness is not independently interpretable medicine; SoR/QoE code meanings require human review')
    C.write_new_json(output/'source_mapping_audit.json',registry_check)
    import_module(BASE+'tree04_t2_direct_v1.review').write(output,queries,records,summaries,ann,groups,aux)
    C.P.verify(protected)
    C.write_new_json(output/'acceptance.json',dict(frozen_files_unchanged=len(protected),record_count=len(records),
        cache_replay_AB_identical_records=32,identical_row_rank_queries=16,query_count=16,manual_Gold_count=0,
        new_BGE_encodings=0,new_Query_encodings=0,GPU_calls=0,Qwen_calls=0,API_calls=0,
        model_revision=identity['encoder']['revision'],tokenizer_revision='cdbee75f17c01a7cc42f958dc650907174af0554',
        elapsed_seconds=time.monotonic()-started,CPU_ranking_seconds=rank_seconds,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),git_SHA=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        code=[C.P.record(p) for p in Path(__file__).parent.glob('*.py')],
        decision='INCONCLUSIVE',reason='No human-confirmed required evidence or complete clinical-context labels; no further automatic experiment'))
    C.write_new_json(output/'artifact_manifest.json',dict(files=[C.P.record(p) for p in output.rglob('*') if p.is_file()],
        automatic_next_stage=False,weights_loaded=False))
    print(output)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,default=DEFAULT)
    args=ap.parse_args();run(args.output.resolve())
