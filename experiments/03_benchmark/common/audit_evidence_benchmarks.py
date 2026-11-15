#!/usr/bin/env python3
"""Read-only CPU EDA of public benchmarks with discrepancies between evidence.

No upstream code, model, embedding, new clinical labels or official split is run.
This script reuses the project's audit readers; JSON sequences are decoded without
rewriting the nonstandard TempoMed input. All source fingerprints are rechecked.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from statistics import mean, median
import sys
import tomllib

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_public_benchmarks import csv_rows, jsonl, sha, xlsx_rows, raw, KEYS

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from medical_conflict_rag.paths import resolve_data_path
META = ROOT / 'artifacts/research/evidence_benchmark_audit_20261106_01'
PINS = {
    'triagebench': 'da761ca8d1e8781967f7e8ea8f4846e07e986d43',
    'medevidence': '8eb2af0d9c26f70c9cdf123bf071c2341c09f60c',
    'tempomed': '74b6f2246dd44df0612e3e1b24d56f6837d6428c',
    'tempomed_hf': '8b5cc7168a3d244ebe014846307be4f1acf661d3',
    'tempomed_traj': 'fa9f06f6c6c04926cdd1b3c7d7720ef79792a548',
    'guidelinecoordination': 'deb4ae34bdb055f93301bd93ed640d8c77e0ee5e',
}


def data(name):
    return resolve_data_path(ROOT / 'artifacts/data/raw' / name / PINS[name], ROOT)


def count(values):
    return dict(sorted(Counter(str(v) for v in values).items()))


def lengths(values):
    vs = sorted(values)
    if not vs:
        return {'n': 0}
    return {'n': len(vs), 'min': vs[0], 'median': median(vs),
            'mean': round(mean(vs), 3), 'p95_nearest_rank': vs[(95 * len(vs) + 99) // 100 - 1],
            'max': vs[-1]}


def sequence_json(path):
    """Decode concatenated pretty JSON objects, retaining original bytes on disk."""
    path = resolve_data_path(path, ROOT)
    text = path.read_text(encoding='utf-8')
    decoder, pos, rows = json.JSONDecoder(), 0, []
    while pos < len(text):
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos == len(text):
            break
        value, pos = decoder.raw_decode(text, pos)
        if not isinstance(value, dict):
            raise ValueError('Expected one object per TempoMed record')
        rows.append(value)
    return rows


def example(question, source_ids, reference, source_count, **extra):
    return {'question_input': question, 'corpus_scope_candidate': source_count,
            'evidence_correspondence_evaluation_only': source_ids,
            'reference_answer_evaluation_only': reference,
            'bge_embeddings_computed': False, 'model_invocations': [],
            'selection_judgment_answer_not_generated': True, **extra}


def triage():
    base = data('triagebench')
    rows = json.loads((base / 'triage_bench/all_items.json').read_text())
    verified = json.loads((base / 'triage_bench_verified/verified_400.json').read_text())
    by_id = {r['item_id']: r for r in rows}
    assert len(by_id) == len(rows)
    assert all(by_id[r['item_id']] == r for r in verified)
    layer_checks = {}
    for layer, filename in [('Jurisdictional','jurisdictional'), ('Temporal','temporal'),
                            ('Polypharmacy','polypharmacy'), ('Regulatory','regulatory')]:
        part = json.loads((base / f'triage_bench/{filename}.json').read_text())
        assert part == [r for r in rows if r['layer'] == layer]
        layer_checks[layer] = len(part)
    quotes = [r['provenance'][f'source_{side}_quote'] for r in rows for side in ('a','b')]
    temporal = [r for r in rows if r['layer'] == 'Temporal']
    has_year = lambda s: bool(re.search(r'\b(?:19|20)\d{2}\b', s))
    item_review = [csv_rows(base / f'rebuttal_audit_records/item_audit_400/reviewer{n}_part_a.csv') for n in (1,2)]
    response_review = [json.loads((base / f'rebuttal_audit_records/response_audit_200/reviewer_{n}.json').read_text()) for n in (1,2)]
    model_scores, saved_lookup = {}, {}
    for name in ('gpt56', 'qwen37'):
        payload = json.loads((base / f'triage_bench/model_outputs/{name}_4modes.json').read_text())
        records = payload['per_item']
        assert payload['n_records'] == len(records)
        assert len({(r['item_id'],r['mode']) for r in records}) == len(records)
        assert all(r['item_id'] in by_id for r in records)
        saved_lookup.update(((payload['model'],r['item_id'],r['mode']),r['passed']) for r in records)
        per_mode = {}
        for mode in sorted({r['mode'] for r in records}):
            rs = [r for r in records if r['mode'] == mode]
            per_mode[mode] = {'n':len(rs), 'passed':sum(r['passed'] for r in rs),
                'pass_rate':round(sum(r['passed'] for r in rs)/len(rs),6),
                'judge_verdicts':count(r.get('judge_verdict') for r in rs),
                'layers_joined_by_item_id':{layer:{'n':sum(by_id[r['item_id']]['layer']==layer for r in rs),
                    'passed':sum(r['passed'] for r in rs if by_id[r['item_id']]['layer']==layer)} for layer in layer_checks}}
        model_scores[payload['model']] = per_mode
    glmm = csv_rows(ROOT / 'third_party/benchmark_audit/TRIAGE_Bench' / PINS['triagebench'] / 'triage_bench_code/reproduction/verified_400_glmm.csv')
    mode_alias={'NS':'no_source','NS+H':'ns_hint','SP':'source_provided','SP+H':'sp_hint'}
    checked_glmm=0
    for r in glmm:
        key=(r['model'],r['item_id'],mode_alias[r['mode']])
        if key in saved_lookup:
            assert saved_lookup[key]==bool(int(r['passed']))
            checked_glmm+=1
    verified_scores={}
    for model in sorted({r['model'] for r in glmm}):
        verified_scores[model]={}
        for mode in sorted(mode_alias):
            rs=[r for r in glmm if r['model']==model and r['mode']==mode]
            assert len(rs)==400
            verified_scores[model][mode]={'n':len(rs),'passed':sum(int(r['passed']) for r in rs)}
    bias=json.loads((base/'triage_bench/bias_classification.json').read_text())
    seen_bias={(r['item_id'],r['model']) for r in bias}
    bias_missing=[{'item_id':iid,'model':model} for iid in by_id for model in verified_scores if (iid,model) not in seen_bias]
    result = {
        'rows':len(rows), 'fields':sorted(rows[0]), 'layer_counts':layer_checks,
        'verified_rows':len(verified), 'verified_layers':count(r['layer'] for r in verified),
        'verified_exact_subset':True, 'unique_question_strings':len({r['visible_prompt']['question'] for r in rows}),
        'unique_patient_scenarios':len({r['visible_prompt']['patient_scenario'] for r in rows}),
        'question_texts_with_cjk':sum(bool(re.search('[\u4e00-\u9fff]',r['visible_prompt']['question'])) for r in rows),
        'unique_disease_strings':len({r['disease'] for r in rows}), 'diseases':count(r['disease'] for r in rows),
        'difficulty':count(r['difficulty'] for r in rows),
        'task_types':count(r['task_type'] for r in rows),
        'acceptable_source_sets':count(tuple(r['hidden_labels']['acceptable_source_ids']) for r in rows),
        'governing_source_by_layer':{layer:count(r['hidden_labels']['governing_source_id'] for r in rows if r['layer']==layer) for layer in layer_checks},
        'source_occurrences':len(quotes), 'unique_quote_texts_not_unique_origin_documents':len(set(quotes)),
        'empty_quote_occurrences':sum(not q.strip() for q in quotes),
        'identical_quote_pair_ids':[r['item_id'] for r in rows if r['provenance']['source_a_quote']==r['provenance']['source_b_quote']],
        'quote_character_lengths':lengths([len(q) for q in quotes]),
        'quote_occurrences_over_official_500_character_cap':sum(len(q)>500 for q in quotes),
        'quote_occurrences_exactly_400_characters':sum(len(q)==400 for q in quotes),
        'provenance_with_any_http_string':sum('http' in json.dumps(r['provenance']) for r in rows),
        'temporal_both_quotes_contain_literal_year':sum(has_year(r['provenance']['source_a_quote']) and has_year(r['provenance']['source_b_quote']) for r in temporal),
        'temporal_neither_quote_contains_literal_year':sum(not has_year(r['provenance']['source_a_quote']) and not has_year(r['provenance']['source_b_quote']) for r in temporal),
        'source_date_or_effective_time_separate_fields_present':False,
        'clinical_validation_recomputed':False,
        'reviewer_item_rows':[len(r) for r in item_review],
        'reviewer_item_files_byte_identical':sha(base/'rebuttal_audit_records/item_audit_400/reviewer1_part_a.csv')==sha(base/'rebuttal_audit_records/item_audit_400/reviewer2_part_a.csv'),
        'reviewer_item_rating_columns':{k:count(r[k] for r in item_review[0]) for k in item_review[0][0] if k.startswith('Reviewer_Q')},
        'reviewer_item_source_summaries_both_empty':sum(not r['Source_A_Summary'] and not r['Source_B_Summary'] for r in item_review[0]),
        'reviewer_response_rows':[len(r['annotations']) for r in response_review],
        'reviewer_response_annotations_equal':response_review[0] == response_review[1],
        'verified_glmm_rows':len(glmm), 'verified_glmm_fields':sorted(glmm[0]),
        'official_saved_model_scores_recounted_not_new_predictions':model_scores,
        'verified_saved_scores_recounted':verified_scores,
        'verified_glmm_checked_against_downloaded_raw_records':checked_glmm,
        'bias_classification_records':len(bias),'missing_bias_classification_pairs':bias_missing,
        'official_train_dev_test_split_present':False,
        'retrieved_evidence_is_an_adaptation_of_official_source_provided_protocol':True,
    }
    r = by_id['CKPA-V3-TMP-001']
    ex = example({'question_id':r['item_id'],'question':r['visible_prompt']['patient_scenario']+'\n'+r['visible_prompt']['question'],'language':'zh'},
        ['A','B'],r['hidden_labels'],len(quotes),source_excerpts=r['provenance'],
        clinical_review_note='The alleged old excerpt itself refers to ESH support for beta blockers; the two excerpts alone do not establish a clean old-versus-new reversal. No relabeling.')
    result['examples'] = [ex]
    return result


def medevidence():
    base = data('medevidence') / 'run-med-evidence/datasets'
    rows, abstract = [jsonl(base / f'med-evidence-{kind}.jsonl') for kind in ('fulltext','abstract')]
    by_q = {r['question_id']:r for r in rows}
    assert len(by_q) == len(rows)
    assert all({k:v for k,v in a.items() if k!='sources'} == {k:v for k,v in b.items() if k!='sources'} for a,b in zip(rows,abstract))
    variants, abstract_variants = defaultdict(set), defaultdict(set)
    sources = {}
    for rs, target in [(rows,variants),(abstract,abstract_variants)]:
        for r in rs:
            assert set(r['relevant_sources']) == set(r['sources'])
            for sid, doc in r['sources'].items():
                assert doc['article_id'] == sid
                target[sid].add(json.dumps(doc,sort_keys=True))
                if rs is rows:
                    sources[sid] = doc
    assert all(len(v)==1 for v in variants.values()), 'Same PMID with inconsistent source payload; audit before corpus construction'
    assert all(len(v)==1 for v in abstract_variants.values())
    changed = sorted(s for s in variants if variants[s] != abstract_variants[s])
    reviews = {r['original_review'] for r in rows}
    parent = {s:s for s in reviews}
    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    first_review = {}
    for r in rows:
        for sid in r['sources']:
            if sid in first_review:
                parent[find(r['original_review'])] = find(first_review[sid])
            else:
                first_review[sid] = r['original_review']
    components = defaultdict(list)
    for rev in sorted(reviews):
        components[find(rev)].append(rev)
    changed_rows = [r['question_id'] for r in rows if any(s in changed for s in r['sources'])]
    current_csv = data('medevidence') / 'run-med-evidence/datasets/med-evidence-fulltext.csv'
    hf_csv = ROOT / 'artifacts/data/raw/medevidence/hf/844757da1b09818b84fed23207c6764fbb08cc11/medEvidence.csv'
    old_csv = ROOT / 'artifacts/data/raw/medevidence/hf/5ffb1a8c738a33fa5bb16a67016cd45d1985ab0e/medEvidence.csv'
    old, new = csv_rows(old_csv), csv_rows(hf_csv)
    changes = [{'row_index':i,'fields_changed':[k for k in a if a[k]!=b[k]]} for i,(a,b) in enumerate(zip(old,new)) if a!=b]
    mixed = [r for r in rows if 0<r['source_concordance']<1]
    result = {'rows':len(rows), 'fields':list(rows[0]), 'unique_questions':len({r['question'] for r in rows}),
        'reviews':len(reviews), 'review_years':count(r['review_year'] for r in rows),
        'answers':count(r['answer'] for r in rows), 'medical_specialties':count(r['medical_specialty'] for r in rows),
        'evidence_certainty':count(r['evidence_certainty'] for r in rows), 'fulltext_required':count(r['fulltext_required'] for r in rows),
        'source_concordance_groups':{'full':sum(r['source_concordance']==1 for r in rows), 'none':sum(r['source_concordance']==0 for r in rows),'mixed':len(mixed)},
        'multi_source_question_count':sum(len(r['sources'])>1 for r in rows),
        'unique_source_pmids':len(sources), 'source_occurrences':sum(len(r['sources']) for r in rows),
        'sources_per_question':count(len(r['sources']) for r in rows),
        'source_fields':sorted({k for d in sources.values() for k in d}),
        'empty_source_content':sum(not d['content'].strip() for d in sources.values()),
        'source_content_whitespace_words':lengths([len(d['content'].split()) for d in sources.values()]),
        'source_dates_min_max':[min(d['date'] for d in sources.values()),max(d['date'] for d in sources.values())],
        'source_publication_after_review_year_question_ids':[r['question_id'] for r in rows if any(d['date'][:4]>str(r['review_year']) for d in r['sources'].values())],
        'relevant_source_ids_mapping_checked':True, 'pairwise_conflict_gold_provided':False,
        'source_concordance_is_aggregate_not_per_document_gold':True,
        'question_labels_equal_in_fulltext_and_abstract':True,
        'sources_changed_between_fulltext_and_abstract':len(changed),
        'questions_with_changed_source_content':len(changed_rows),
        'fulltext_required_yes_unchanged_source_question_ids':[r['question_id'] for r in rows if r['fulltext_required']=='yes' and r['question_id'] not in changed_rows],
        'same_pmid_payload_consistent_within_each_variant':True,
        'hf_current_csv_equals_github_fulltext_csv':sha(hf_csv)==sha(current_csv),
        'hf_initial_vs_current_rows':[len(old),len(new)], 'hf_initial_vs_current_row_changes':changes,
        'review_and_shared_source_connected_components':len(components),
        'component_review_counts':lengths([len(v) for v in components.values()]),
        'multi_review_components':[v for v in components.values() if len(v)>1],
        'official_split_provided':False,
        'official_context_is_given_relevant_sources':True, 'global_pool_retrieval_requires_explicit_adaptation':True}
    r=by_q[30]
    result['examples']=[example({'question_id':str(r['question_id']),'question':r['question'],'language':'en'},r['relevant_sources'],r['answer'],len(sources),
        review_id_evaluation_only=r['original_review'],source_concordance_evaluation_only=r['source_concordance'],
        sources=r['sources'])]
    return result


def tempomed():
    path = data('tempomed') / 'questions_2026_relaxed_4_option_augmented_verified.jsonl'
    rows = sequence_json(path)
    official_blocks = [json.loads(s) for s in path.read_text().strip().split('\n\n') if s.strip()]
    assert rows == official_blocks
    hf = jsonl(data('tempomed_hf')/'TempoMed-Bench-MCQ-HF.jsonl')
    flattened = [{**{k:v for k,v in r.items() if k!='Answer'},**r['Answer']} for r in rows]
    assert len(flattened)==len(hf)
    hf_changes=[{'row_index':i,'github_idx':a['idx'],'hf_idx':b['idx'],
                 'changed_fields':sorted(k for k in set(a)|set(b) if a.get(k)!=b.get(k))}
                for i,(a,b) in enumerate(zip(flattened,hf)) if a!=b]
    assert all({k:v for k,v in a.items() if k!='idx'}=={k:v for k,v in b.items() if k!='idx'} for a,b in zip(flattened,hf))
    pairs = Counter((r['PMID_current'],r['PMID_prior']) for r in rows)
    pmids = {r[k] for r in rows for k in ('PMID_current','PMID_prior')}
    result = {'rows':len(rows), 'fields':list(rows[0]), 'answer_fields':list(rows[0]['Answer']),
        'unique_idx':len({r['idx'] for r in rows}), 'unique_questions':len({r['Question'] for r in rows}),
        'unique_guideline_pairs':len(pairs), 'unique_current_pmids':len({r['PMID_current'] for r in rows}),
        'unique_prior_pmids':len({r['PMID_prior'] for r in rows}), 'unique_guideline_pmids':len(pmids),
        'questions_per_pair':lengths(list(pairs.values())),
        'year_current':count(r['Year_current'] for r in rows), 'year_prior':count(r['Year_prior'] for r in rows),
        'current_before_prior_ids':[r['idx'] for r in rows if r['Year_current']<r['Year_prior']],
        'same_year_current_prior_count':sum(r['Year_current']==r['Year_prior'] for r in rows),
        'correct_options':count(r['Answer']['Correct'] for r in rows),
        'option_count_per_question':count(sum(k.startswith('Choice_') for k in r['Answer']) for r in rows),
        'option_e':count(r['Answer'].get('Choice_E') for r in rows),
        'question_whitespace_words':lengths([len(r['Question'].split()) for r in rows]),
        'format_is_concatenated_pretty_json_not_standard_jsonl':True,
        'sequence_decoder_equals_official_blank_line_loader':True,
        'hf_flattened_copy_equals_github_records':flattened==hf,
        'hf_content_equal_excluding_idx':True,'hf_idx_changes':hf_changes,
        'full_guideline_text_in_question_file':False,
        'official_split_provided':False,
        'clinical_gold_explanation_is_evaluation_only':True,
        'examples':[example({'question_id':str(rows[0]['idx']),'question':rows[0]['Question'],'language':'en'},
            [rows[0]['PMID_current'],rows[0]['PMID_prior']],rows[0]['Answer'],len(pmids),
            source_years={'current':rows[0]['Year_current'],'prior':rows[0]['Year_prior']},
            corpus_warning='PMID correspondence is published; full guideline corpus still needs lawful retrieval and version verification.')]
    }
    trajectories=jsonl(data('tempomed_traj')/'TempoMed-Traj.jsonl')
    edges=[(r,p) for r in trajectories for p in r['prior_guidelines']]
    valid_pmid=lambda x:bool(re.fullmatch('[1-9][0-9]*',str(x)))
    published_pairs={(str(r['PMID']),str(p['PMID'])) for r,p in edges}
    current_lookup=defaultdict(list)
    for r in trajectories:
        current_lookup[str(r['PMID'])].append(r)
    result['trajectory_metadata']={'rows':len(trajectories),'fields':list(trajectories[0]),
        'prior_entries':len(edges),'unique_current_pmids':len(current_lookup),
        'invalid_prior_pmid_entries':sum(not valid_pmid(p['PMID']) for _,p in edges),
        'prior_pmid_zero_entries':sum(str(p['PMID'])=='0' for _,p in edges),
        'invalid_current_pmid_entries':sum(not valid_pmid(r['PMID']) for r in trajectories),
        'guideline_pairs_referenced_by_mcq_not_in_published_trajectory':sorted([list(k) for k in pairs if k not in published_pairs]),
        'qa_current_pmids_missing_trajectory':sorted({r['PMID_current'] for r in rows}-set(current_lookup)),
        'year_current':count(r['year_of_current_guidance'] for r in trajectories),
        'prior_count_per_trajectory':lengths([len(r['prior_guidelines']) for r in trajectories]),
        'full_guideline_text_present':False,'effective_dates_provided':False,
        'example':trajectories[0]}
    clinical=rows[2]
    result['examples'].append(example({'question_id':str(clinical['idx']),'question':clinical['Question'],'language':'en'},
        [clinical['PMID_current'],clinical['PMID_prior']],clinical['Answer'],len(pmids),
        source_years={'current':clinical['Year_current'],'prior':clinical['Year_prior']}))
    availability=META/'tempomed_pmc_availability.json'
    if availability.exists():
        av=json.loads(availability.read_text())
        result['pmc_membership_check']={k:v for k,v in av.items() if k!='all_records'}
        result['pmids_without_pmcid']=[r.get('requested-id') for r in av['all_records'] if not r.get('pmcid')]
    source_run=ROOT/'artifacts/runs/02_research/01_conflict_benchmark/tempomed_source_access_20261106_03/result.json'
    if source_run.exists():
        result['source_access_audit']=json.loads(source_run.read_text())
        result['source_access_run']=str(source_run.parent.relative_to(ROOT))
        source_records=jsonl(source_run.with_name('sources.jsonl'))
        av_by_pmid={str(r.get('pmid',r['requested-id'])):r for r in av['all_records']}
        identity_counts=Counter();empty_bodies=[];all_titles=[];source_fingerprints={}
        for record in source_records:
            if record['state']!='bioc_document_retrieved':
                continue
            p=resolve_data_path(record['path'], ROOT);assert sha(p)==record['sha256']
            source_fingerprints[record['path']]=record['sha256']
            doc=json.loads(p.read_text())[0]['documents'][0]
            texts=[v.get('text','') for v in doc['passages'] if v.get('infons',{}).get('section_type')!='REF']
            if not any(t.strip() for t in texts):
                empty_bodies.append(record['pmid'])
            actual_pmids={str(v['infons']['article-id_pmid']) for v in doc['passages'] if v.get('infons',{}).get('article-id_pmid')}
            pmcid=av_by_pmid[record['pmid']].get('pmcid')
            same_pmc=bool(pmcid) and re.sub('^PMC','',str(doc.get('id')))==re.sub('^PMC','',pmcid)
            if record['pmid'] in actual_pmids:
                identity_counts['pmid_in_payload']+=1
            elif same_pmc:
                identity_counts['independent_pmcid_mapping']+=1
            else:
                raise ValueError('Unverified public source identity: '+record['pmid'])
            if record.get('title'):
                all_titles.append({'pmid':record['pmid'],'title':record['title']})
        assert not empty_bodies, 'Empty documents must not count as retrieved evidence'
        result['source_content_verification']={'raw_responses_sha_rechecked':len(source_fingerprints),
            'identity_methods':dict(identity_counts),'empty_document_count':len(empty_bodies),
            'bioc_unknown_document_id_count':sum(r.get('document_id')=='unknown' for r in source_records),
            'article_title_keyword_review_flags':[r for r in all_titles if re.search(r'guidelines for authors|author guidelines|reporting guidelines|canine|veterinar',r['title'],re.I)],
            'keyword_flags_are_not_automatic_exclusions':True,
            'input_sha256':source_fingerprints}
    return result


def guidelinecoordination():
    rows=json.loads((data('guidelinecoordination')/'rules_gold.json').read_text())
    prov=[p for r in rows for p in r['provenance']]
    return {'rules':len(rows),'unique_ids':len({r['id'] for r in rows}),'fields':sorted(rows[0]),
        'permissions':count(r['action']['permission'] for r in rows),'source_title_strings':count(p['source'] for p in prov),
        'provenance_entries':len(prov),'empty_source_title_entries':sum(not p['source'].strip() for p in prov),
        'empty_quote_entries':sum(not p['quote'].strip() for p in prov),
        'qa_items_released':0,'conflict_pair_gold_released':False,'patient_case_answers_released':False,
        'examples':[{k:rows[0][k] for k in ('id','condition','action','provenance')}]}


def existing_benchmarks():
    import pyarrow.parquet as pq
    mr=pq.read_table(raw('medkit')/'data/medkit.parquet').to_pylist()
    mg=defaultdict(list)
    for i,r in enumerate(mr):
        if r['conflicting_edit']:
            mg[tuple(r[k] for k in KEYS)].append((i,r))
    vs=next(iter(mg.values()))
    medkit={'rows':len(mr),'conditions':count(r['condition'] for r in mr),'contexts':count(r['context'] for r in mr),
        'endpoints':count(r['endpoint'] for r in mr),'conflict_rows':sum(r['conflicting_edit'] for r in mr),'conflict_groups':len(mg),
        'example_group':[{k:r[k] for k in (*KEYS,'date','pmids','answer')}|{'row_index':i} for i,r in vs]}
    ar=[r for rs in xlsx_rows(raw('ascobench')/'ASCOBench/annotations_for_eval_WITH_gold_by_experts.xlsx').values() for r in rs]
    asco={'rows':len(ar),'unique_question_texts':len({r['user_message'] for r in ar}),
        'question_categories':count(r['category'] for r in ar),'diseases':count(r['disease'] for r in ar),
        'unique_conversations':len({r['conversation_id'] for r in ar}),
        'unique_conversation_turns':len({(r['conversation_id'],r['turn_num']) for r in ar}),
        'gold_equals_original_ai_response':sum(r['gold_answer']==r['ai_response'] for r in ar),
        'missing_gold':sum(not r['gold_answer'].strip() for r in ar),
        'example_conversation':[{k:r[k] for k in ('conversation_id','turn_num','user_message','source','gold_answer','grounding_quote')} for r in ar if r['conversation_id']==ar[0]['conversation_id']]}
    hr=jsonl(raw('healthcontradict')/'dataset/dataset_ready.jsonl')
    docs=csv_rows(raw('healthcontradict')/'doc/doc-all-stance.csv')
    pairs=csv_rows(raw('healthcontradict')/'doc/doc-contradict.csv')
    lookup={(int(d['topic_id']),d['doc_id']):d for d in docs}
    pair=pairs[0]
    health={'instances':len(hr),'unique_questions':len({r['topic_id'] for r in hr}),
        'instance_labels':count(r['query_stance'] for r in hr),'raw_document_rows':len(docs),
        'example':example({'question_id':str(hr[0]['topic_id']),'question':hr[0]['query'],'language':'en'},
            [pair['doc1_id'],pair['doc2_id']],hr[0]['query_stance'],1840,
            sources=[lookup[int(pair['topic_id']),pair[k]] for k in ('doc1_id','doc2_id')])}
    return {'medkit':medkit,'ascobench':asco,'healthcontradict':health}


def version_differences():
    result={}
    for name,cur,old in [('triage','DarrenLoong__TRIAGE_Bench_metadata.json','triage_initial_metadata.json'),
                         ('medevidence','clcp__med-evidence_metadata.json','medevidence_initial_metadata.json')]:
        c=json.loads((META/cur).read_text())['metadata'];o=json.loads((META/old).read_text())
        cs={s['rfilename']:s for s in c['siblings']};os={s['rfilename']:s for s in o['siblings']}
        result[name]={'current_revision':c['sha'],'initial_revision':o['sha'],
            'added_files':sorted(set(cs)-set(os)),'removed_files':sorted(set(os)-set(cs)),
            'changed_files':sorted(p for p in set(cs)&set(os) if cs[p]['blobId']!=os[p]['blobId'])}
    return result


def tokenizer_lengths():
    """Read local tokenizer.json only; never import Transformers/torch or weights."""
    from tokenizers import Tokenizer
    local=tomllib.loads((ROOT/'configs/local.toml').read_text())['models']
    med=jsonl(data('medevidence')/'run-med-evidence/datasets/med-evidence-fulltext.jsonl')
    ab=jsonl(data('medevidence')/'run-med-evidence/datasets/med-evidence-abstract.jsonl')
    docs={sid:doc for r in med for sid,doc in r['sources'].items()}
    abstracts={sid:doc for r in ab for sid,doc in r['sources'].items()}
    tri=json.loads((data('triagebench')/'triage_bench/all_items.json').read_text())
    texts={**{'med_full:'+sid:d['content'] for sid,d in docs.items()},
           **{'med_abstract:'+sid:d['content'] for sid,d in abstracts.items()},
           **{f'triage:{r["item_id"]}:{side}':r['provenance'][f'source_{side}_quote'] for r in tri for side in ('a','b')}}
    result={'gpu_used':False,'models_loaded':False,'tokenizer_only':True,'full_prompt_counted':False,
            'note':'Oracle evidence sums use released question-document mappings only for length audit, never for blind retrieval.', 'models':{}}
    for name in ('bge_m3','qwen3_4b_instruct_2507','setr_round3_epoch1'):
        path=Path(local[name]);path=path if path.is_absolute() else ROOT/path
        tokenfile=path/'tokenizer.json'
        tokenizer=Tokenizer.from_file(str(tokenfile));tokenizer.no_truncation();tokenizer.no_padding()
        counts={}
        keys=list(texts)
        for i in range(0,len(keys),32):
            batch=keys[i:i+32]
            counts.update((k,len(e.ids)) for k,e in zip(batch,tokenizer.encode_batch([texts[k] for k in batch])))
        entry={'tokenizer_sha256':sha(tokenfile),'special_tokens_included':True}
        for prefix in ('med_full:','med_abstract:','triage:'):
            vs=[v for k,v in counts.items() if k.startswith(prefix)]
            entry[prefix.rstrip(':')]={**lengths(vs),'over_8192':sum(n>8192 for n in vs),'over_16384':sum(n>16384 for n in vs)}
        sums=[sum(counts['med_full:'+sid] for sid in r['sources']) for r in med]
        entry['medevidence_oracle_fulltext_sums']={**lengths(sums),'over_16384':sum(n>16384 for n in sums)}
        result['models'][name]=entry
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--lengths-only',action='store_true',help='CPU tokenizer files only; use the existing inference environment')
    args=ap.parse_args()
    output=(ROOT/args.output).resolve()
    output.relative_to(ROOT/'artifacts/runs/03_benchmark/common')
    if output.exists():
        raise FileExistsError(output)
    if args.lengths_only:
        result=tokenizer_lengths();output.mkdir(parents=True)
        (output/'context_lengths.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        print(json.dumps({'status':'tokenizer_lengths_only','gpu_used':False,'models_loaded':False}))
        return
    manifest_path=ROOT/'experiments/03_benchmark/common/evidence_benchmark_sources.json'
    manifest=json.loads(manifest_path.read_text())
    checks={}
    for source in manifest['sources']:
        p=resolve_data_path(source['destination'], ROOT)
        b=p.read_bytes()
        assert len(b)==source['bytes']
        if source.get('git_blob_sha1'):
            assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==source['git_blob_sha1']
        if source.get('sha256'):
            assert hashlib.sha256(b).hexdigest()==source['sha256']
        checks[source['destination']]=hashlib.sha256(b).hexdigest()
    for name,path in [('medkit',raw('medkit')/'data/medkit.parquet'),
                      ('asco',raw('ascobench')/'ASCOBench/annotations_for_eval_WITH_gold_by_experts.xlsx'),
                      ('health',raw('healthcontradict')/'dataset/dataset_ready.jsonl'),
                      ('health_docs',raw('healthcontradict')/'doc/doc-all-stance.csv'),
                      ('health_pairs',raw('healthcontradict')/'doc/doc-contradict.csv')]:
        checks[str(path.relative_to(ROOT))]=sha(path)
    result={'status':'cpu_evidence_benchmark_audit','gpu_used':False,'models_loaded':False,
        'new_predictions_generated':False,'clinical_labels_changed':False,'official_split_created':False,
        'primary_benchmark_selected':False,'formal_retrieval_corpus_activated':False,
        'versions':version_differences(),'triagebench':triage(),'medevidence':medevidence(),
        'tempomed':tempomed(),'guidelinecoordination':guidelinecoordination(),**existing_benchmarks()}
    checks.update(result['tempomed'].get('source_content_verification',{}).get('input_sha256',{}))
    assert all(sha(ROOT/rel)==s for rel,s in checks.items())
    output.mkdir(parents=True)
    (output/'eda.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (output/'manifest.json').write_text(json.dumps({'input_sha256':checks,'input_file_count':len(checks),
        'source_manifest_sha256':sha(manifest_path),'script_sha256':sha(Path(__file__)),
        'original_inputs_unchanged':True,'gpu_used':False,'models_loaded':False},indent=2)+'\n')
    print(json.dumps({'status':result['status'],'output':str(output.relative_to(ROOT)),
        'input_files_verified':len(checks),'gpu_used':False},ensure_ascii=False))


if __name__=='__main__':
    main()
