"""Small artificial XML/ID regression fixtures; no model or medical Gold labels."""
from importlib import import_module
from dataclasses import replace
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
PREFIX='experiments.02_research.07_treerag_reproduction.tree04_semantic_audit_v1.'
A=import_module(PREFIX+'audit');U=import_module(PREFIX+'units');G=import_module(PREFIX+'grouping')
M=import_module(PREFIX+'metrics')
from medical_conflict_rag.contracts import Candidate,SourceRef,IdentityError,RawOutput


def fixture(*,split=False,duplicate=False,caption=False,pico=False):
    """All statements are test fixtures, never exported as research observations."""
    doc='pubmed:fixture';sha='0'*64;pid=f'{doc}:sha:{sha}:p:0'
    if pico:
        xml=('<table><thead><tr><th>A</th><th>PICO question</th><th>Recommendation</th><th>Strength</th><th>Certainty</th><th>References</th></tr></thead><tbody>'
            '<tr><td colspan="6">Rapid antigen testing</td></tr>'
            '<tr><td>1</td><td>In asymptomatic children &lt;12 y without risk factors, use other respiratory samples other than nasopharyngeal sample and saliva?</td><td>Test fixture recommendation</td><td>Weak against</td><td>Low</td><td>1</td></tr>'
            '<tr><td>2</td><td>In patients with signs and symptoms of more than 7-day onset, test nasopharyngeal samples?</td><td>Test fixture recommendation</td><td>Weak against</td><td>Low</td><td>2</td></tr></tbody></table>')
    else:
        xml=('<table><thead><tr><th>Population</th><th>Intention</th><th>Intervention</th><th>SoR</th><th>QoE</th><th>References</th></tr></thead><tbody>'
            '<tr><td colspan="6">Antiviral or immunomodulatory treatment; Anticoagulation</td></tr>'
            '<tr><td rowspan="2">Hospitalised cancer patients, no oxygen therapy (WHO 3)</td><td rowspan="2">To improve outcome</td><td>Drug A</td><td>A</td><td>III</td><td>1</td></tr>'
            '<tr><td>Drug B</td><td>B</td><td>II</td><td>2</td></tr>'
            '<tr><td>Hospitalised cancer patients, oxygen therapy (WHO 4–7)</td><td>To improve outcome</td><td>Drug C</td><td>C</td><td>II</td><td>3</td></tr>'
            '<tr><td>Ambulatory cancer patients</td><td>To improve outcome</td><td>Drug D</td><td>D</td><td>II</td><td>4</td></tr>'
            '<tr><td>Any patient</td><td>To improve outcome</td><td>Drug E</td><td>E</td><td>II</td><td>5</td></tr></tbody></table>')
    passage=dict(text='',infons=dict(xml=xml,file='fixture.xml',id='fixture'),offset=0)
    passages=[passage,copy.deepcopy(passage)] if duplicate else [passage]
    reader=U.A.OriginalSources();reader.passages=lambda _:((doc,sha),passages)
    candidates=[]
    for p in range(len(passages)):
        actual_pid=f'{doc}:sha:{sha}:p:{p}'
        grid=U.CH.table_grid(dict(passage_id=actual_pid,infons_as_released=passage['infons']))
        body=list(range(2,len(grid['rows'])))
        blocks=[]
        if split:
            row=grid['rows'][2];text=U.CH.rendered(row);cut=len(text)//2
            blocks=[[[U.CH.fmt('Row 3: '),*U.CH.slice_render(row,0,cut)]],
                    [[U.CH.fmt('Row 3: '),*U.CH.slice_render(row,cut,len(text))]]]
        else:blocks=[[[U.CH.fmt(f'Row {r+1}: '),*grid['rows'][r]]] for r in body]
        for i,block in enumerate(blocks):
            pieces=U.CH.join_pieces([[U.CH.fmt('Header row 1: '),*grid['rows'][0]],
                [U.CH.fmt('Row 2: '),*grid['rows'][1]],*block])
            text,maps=U.CH.render_maps(pieces)
            candidates.append(Candidate(f'fixture:chunk:{p}:{i}',text,SourceRef(doc,version='fixture_v1',dataset='test'),
                dict(kind='table',source_path='fixture_only_not_real_file',source_sha256=sha,
                    primary_passage_ids=[actual_pid],source_map=maps)))
    return tuple(candidates),reader


class TreeSemanticMappingTest(unittest.TestCase):
    def binding(self):
        cs,_=fixture();tree=A.P.T.TreeIndex.native(cs);parent=tree.nodes[tree.leaf_by_chunk[cs[0].candidate_id]]['parent_id']
        job=dict(job='fixture',request=tree.grouping_request(parent));g=dict(title='fixture_title',positions=[1])
        node='tree:generated:'+A.P.T.digest([A.P.T.digest(job['request']),g])[:24]
        return cs,A.make_binding(job,g['title'],[cs[0].candidate_id],node)

    def test_binding_uses_ids_when_registry_order_changes(self):
        cs,b=self.binding()
        self.assertTrue(A.validate_binding(b,{c.candidate_id:c for c in reversed(cs)}))

    def test_list_position_or_title_change_is_not_silently_accepted(self):
        cs,b=self.binding()
        for key,value in [('original_positions',[2]),('generated_title','another_title'),('member_chunk_ids',[cs[1].candidate_id])]:
            changed=copy.deepcopy(b);changed[key]=value
            with self.assertRaises(IdentityError):A.validate_binding(changed,{c.candidate_id:c for c in cs})

    def test_merged_members_cannot_reuse_old_node_even_after_rehash(self):
        cs,b=self.binding();b['member_chunk_ids'].append(cs[1].candidate_id);b['original_positions'].append(2)
        b['binding_sha256']=A.P.T.digest({k:v for k,v in b.items() if k!='binding_sha256'})
        with self.assertRaises(IdentityError):A.validate_binding(b,{c.candidate_id:c for c in cs})

    def test_duplicate_canonical_id_is_rejected(self):
        cs,reader=fixture()
        with self.assertRaises(IdentityError):U.SpanRegistry((cs[0],cs[0]),reader=reader)


class RowUnitTest(unittest.TestCase):
    def test_rowspan_inherits_exact_population_without_guessing(self):
        cs,reader=fixture();us,excluded,s,reg=U.recover(cs,reader=reader)
        row=next(u for u in us if u['row_number']==4)
        self.assertTrue(row['columns'][0]['inherited_via_rowspan'])
        self.assertEqual(row['columns'][0]['source_row_number'],3)
        self.assertIn('no oxygen therapy',row['population']['value'])
        self.assertEqual(s['supported_units'],5)

    def test_duplicate_text_different_passages_remains_two_identities(self):
        cs,reader=fixture(duplicate=True);us,_,s,_=U.recover(cs,reader=reader)
        self.assertEqual(len(us),10);self.assertEqual(len({u['unit_id'] for u in us}),10)
        self.assertEqual(len({u['equivalence_id'] for u in us}),5)
        self.assertEqual(len({c.candidate_id for c in cs}),10)

    def test_cross_chunk_row_requires_union_not_one_parent(self):
        cs,reader=fixture(split=True);us,_,s,_=U.recover(cs,reader=reader);self.assertEqual(len(us),1)
        self.assertEqual(len(us[0]['parent_chunk_ids']),2)
        self.assertFalse(U.is_unit_covered(us[0],{cs[0].candidate_id}))
        self.assertTrue(U.is_unit_covered(us[0],{c.candidate_id for c in cs}))

    def test_shared_population_cell_does_not_make_every_row_a_parent(self):
        cs,reader=fixture();us,_,_,_=U.recover(cs,reader=reader)
        first=next(u for u in us if u['row_number']==3)
        self.assertEqual(first['parent_chunk_ids'],[cs[0].candidate_id])
        self.assertGreater(len(first['source_span_backlink_chunk_ids']),1)

    def test_headers_are_context_not_recommendations(self):
        cs,reader=fixture();us,excluded,_,_=U.recover(cs,reader=reader)
        self.assertNotIn(2,[u['row_number'] for u in us]);self.assertTrue(excluded)
        self.assertTrue(all(c['kind'] in {'topic_heading','column_header'} for u in us for c in u['context']))

    def test_source_text_change_fails_before_structuring(self):
        cs,reader=fixture();bad=replace(cs[0],text=cs[0].text.replace('Drug A','Drug X'))
        with self.assertRaises(IdentityError):U.recover((bad,*cs[1:]),reader=reader)

    def test_unavailable_partial_row_is_unresolved_not_filled_from_xml(self):
        cs,reader=fixture(split=True);us,_,s,_=U.recover(cs[:1],reader=reader)
        self.assertEqual(us[0]['extraction_status'],'unresolved');self.assertIsNone(us[0]['evidence_quote'])
        self.assertIsNone(U.is_unit_covered(us[0],{cs[0].candidate_id}))


class TopicConditionTest(unittest.TestCase):
    def prepared(self,**kwargs):
        cs,reader=fixture(**kwargs);us,_,_,_=U.recover(cs,reader=reader)
        fs=[G.grounded_literal_facets(u) for u in us]
        return cs,us,fs

    def test_hospitalized_no_oxygen_and_oxygen_groups_stay_distinct(self):
        cs,us,fs=self.prepared();by={u['row_number']:f for u,f in zip(us,fs)}
        self.assertEqual(by[3]['conditions']['oxygen_status']['value'],'no_oxygen_therapy')
        self.assertEqual(by[5]['conditions']['oxygen_status']['value'],'oxygen_therapy')
        overlay=G.build_overlay(us,fs,{c.candidate_id:c for c in cs})
        self.assertFalse(any({us[0]['unit_id'],us[2]['unit_id']}<=set(g['member_unit_ids']) for g in overlay['groups']))

    def test_ambulatory_and_hospitalized_not_equated(self):
        _,us,fs=self.prepared();self.assertEqual(fs[3]['conditions']['setting']['value'],'ambulatory')
        self.assertEqual(fs[0]['conditions']['setting']['value'],'hospitalized')

    def test_asymptomatic_and_excluded_samples_do_not_match_positive_substrings(self):
        cs,us,fs=self.prepared(pico=True);c=fs[0]['conditions']
        self.assertEqual(c['symptom_status']['value'],'asymptomatic')
        self.assertEqual(c['sample_type']['value'],'other_respiratory_excluding_nasopharyngeal_saliva')
        self.assertEqual(c['risk_status']['value'],'without_risk')
        self.assertEqual(fs[1]['conditions']['symptom_status']['value'],'symptomatic')
        self.assertEqual(fs[1]['conditions']['sample_type']['value'],'nasopharyngeal')

    def test_age_and_duration_from_different_rows_are_not_conjoined(self):
        _,us,fs=self.prepared(pico=True)
        self.assertIn('age',fs[0]['conditions']);self.assertNotIn('symptom_duration',fs[0]['conditions'])
        self.assertIn('symptom_duration',fs[1]['conditions']);self.assertNotIn('age',fs[1]['conditions'])

    def test_unknown_is_not_inferred_from_topic_or_intervention(self):
        _,_,fs=self.prepared();self.assertIn('oxygen_status',fs[-1]['unknown_conditions'])
        self.assertNotIn('oxygen_status',fs[-1]['conditions'])

    def test_multiple_supported_topics_and_final_original_id_dedup(self):
        cs,us,fs=self.prepared();self.assertEqual(len(fs[0]['topics']),2)
        o=G.build_overlay(us,fs,{c.candidate_id:c for c in cs});expanded=G.expand_overlay(o,[cs[0].candidate_id])
        self.assertEqual(len(expanded),len(set(expanded)));self.assertIn(cs[1].candidate_id,expanded)
        with self.assertRaises(IdentityError):G.expand_overlay(o,[cs[0].candidate_id],max_expanded=1)

    def test_ungrounded_topic_or_wrong_patient_scope_rejected(self):
        _,us,fs=self.prepared();bad=copy.deepcopy(fs[0]);bad['topics'][0]['label']='rapid_antigen_testing'
        with self.assertRaises(IdentityError):G.validate_source_links(bad,us[0])
        bad=copy.deepcopy(fs[0]);bad['conditions']['setting']['span_ids']=[G.input_spans(us[0])[-1]['span_id']]
        with self.assertRaises(IdentityError):G.validate_source_links(bad,us[0])

    def test_model_missing_unit_is_logged_and_valid_other_units_survive(self):
        _,us,fs=self.prepared();f=fs[0]
        payload=dict(units=[dict(unit_id=f['unit_id'],topics=[dict(label=t['label'],span_ids=t['span_ids']) for t in f['topics']],
            conditions=[dict(dimension=k,value=v['value'],span_ids=v['span_ids']) for k,v in f['conditions'].items()])])
        accepted,diagnostics=G.parse_facets(RawOutput(json.dumps(payload)),us[:2])
        self.assertEqual(len(accepted),1);self.assertEqual(diagnostics[-1]['status'],'missing_model_output')

    def test_cross_unit_reference_rejected_individually(self):
        _,us,fs=self.prepared();f=fs[0]
        payload=dict(units=[dict(unit_id=f['unit_id'],topics=[dict(label='anticoagulation',span_ids=[G.input_spans(us[1])[-1]['span_id']])],conditions=[])])
        accepted,diagnostics=G.parse_facets(RawOutput(json.dumps(payload)),us[:1])
        self.assertFalse(accepted);self.assertEqual(diagnostics[0]['status'],'rejected')

    def test_one_bad_schema_does_not_discard_another_valid_unit(self):
        _,us,fs=self.prepared();f=fs[0]
        good=dict(unit_id=f['unit_id'],topics=[dict(label=t['label'],span_ids=t['span_ids']) for t in f['topics']],conditions=[])
        bad=dict(unit_id=us[1]['unit_id'],topics='wrong_type',conditions=[])
        accepted,diagnostics=G.parse_facets(RawOutput(json.dumps(dict(units=[good,bad]))),us[:2])
        self.assertEqual(len(accepted),1);self.assertEqual(diagnostics[-1]['status'],'rejected')


class EvidenceMetricTest(unittest.TestCase):
    def test_no_human_gold_returns_na(self):
        result=M.recall_at_k([],[],dict(human_verified=False,gold_complete=False),20)
        self.assertIsNone(result['value']);self.assertEqual(result['status'],'NA')

    def test_manual_recall_counts_alternatives_once(self):
        cs,reader=fixture(duplicate=True);us,_,_,_=U.recover(cs,reader=reader)
        aliases=[u['unit_id'] for u in us if u['row_number']==3]
        second=[u['unit_id'] for u in us if u['row_number']==4]
        annotation=dict(human_verified=True,gold_complete=True,required_evidence_groups=[
            dict(alternative_unit_ids=aliases),dict(alternative_unit_ids=aliases),dict(alternative_unit_ids=second)])
        first=M.recall_at_k([cs[0].candidate_id,cs[1].candidate_id],us,annotation,1)
        both=M.recall_at_k([cs[0].candidate_id,cs[1].candidate_id],us,annotation,2)
        self.assertEqual(first['value'],.5);self.assertEqual(both['value'],1.)
        self.assertEqual(first['total_requirements'],2)

    def test_condition_unknown_is_not_a_positive_match(self):
        self.assertEqual(M.condition_status(dict(conditions={}),dict(setting='ambulatory')),'unknown')
        f=dict(conditions=dict(setting=dict(value='hospitalized')))
        self.assertEqual(M.condition_status(f,dict(setting='ambulatory')),'incompatible')

    def test_same_context_budget_stops_without_skipping_or_truncating(self):
        result=M.budgeted_prefix(['a','b','c'],dict(a=4,b=7,c=1),10)
        self.assertEqual(result['chunk_ids'],['a']);self.assertEqual(result['tokens'],4)


if __name__=='__main__':unittest.main()
