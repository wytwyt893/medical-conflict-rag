import copy,json,unittest
from protocol import *
from inputs import tasks,messages
from build import build
from preflight import wire
from score import evaluate
from run_oracle import checked_scope
B,G=build()
def inputs(ix):
    b,g=B[ix],G[ix]
    cs={c['claim_id']:c for e in b['evidence'] for c in e['claims']}
    return b,g,cs
def raw(r):return {'raw_text':json.dumps({'relations':[wire(r)]}),'seconds':1,'input_tokens':2,'output_tokens':3,'finish_reason':'stop','peak_GiB':4,'peak_reserved_GiB':5}
def mock(g):return {r['relation_id']:raw(r) for r in g['relations']}
def edge(t,idx):return G[t-1]['relations'][idx]
class Checks(unittest.TestCase):
    def test_rebuild(self):
        self.assertEqual((B,G),(lines(ROOT/'data/oracle_blind.jsonl'),lines(ROOT/'data/gold_relations.jsonl')))
    def test_groups(self):
        self.assertEqual(len(B),24);self.assertEqual(sum(len(b['evidence']) for b in B),72)
    def test_original(self):
        for b,o in zip(B,lines(SOURCE)):self.assertEqual(b['evidence'][0]['claims'],o['claims'])
    def test_cartesian(self):
        for ix in range(24):
            b,g,cs=inputs(ix)
            self.assertEqual(len(candidates(cs)),sum(len(e['claims'])*len(f['claims']) for e,f in combinations(b['evidence'],2)))
            self.assertEqual(set(candidates(cs)),{cmpkey(r['claim_a_id'],r['claim_b_id'])for r in g['relations']})
    def test_gold_distribution(self):
        edges=[r for g in G for r in g['relations']]
        self.assertEqual(set(COMP),{r['comparability']for r in edges})
        self.assertEqual(set(LABEL),{s for r in edges for s in r['conclusion_relations']})
        self.assertEqual(set(STATUS),{d['comparison_status']for r in edges for d in r['differences']})
    def test_positive_matrix(self):
        for g in G:self.assertEqual(set(g['positive_ids']),{r['relation_id'] for r in g['relations'] if conflict(r)})
    def test_g14(self):
        ab=G[13]['relations'][:9];self.assertEqual(sum(map(conflict,ab)),3)
        self.assertEqual([r['conclusion_relations'] for r in ab if conflict(r)],[['opposition'],['opposition'],['null_difference']])
    def test_g17(self):
        a,b=G[16]['relations'][:2];self.assertTrue(conflict(a));self.assertEqual(b['comparability'],'conditional');self.assertFalse(conflict(b))
    def test_g21(self):
        a,b=G[20]['relations'][:2];self.assertFalse(conflict(a));self.assertIn('statistical_status',[d['field'] for d in a['differences']]);self.assertIn('null_difference',b['conclusion_relations'])
    def test_unit_and_dose(self):
        rs=G[17]['relations'];self.assertFalse(rs[-1]['differences']);self.assertFalse(conflict(rs[0]));self.assertTrue(rs[0]['differences'])
    def test_uncertain(self):
        r=G[18]['relations'][1];self.assertEqual(r['comparability'],'uncertain');self.assertTrue(conflict(r))
    def test_multi_labels(self):
        self.assertTrue(any({'opposition','degree_difference','modality_difference'}<=set(r['conclusion_relations']) for g in G for r in g['relations']))
    def test_same_evidence(self):
        _,_,cs=inputs(13);r=wire(edge(14,0));r.update(claim_a_id='G14_C01',claim_b_id='G14_C02')
        self.assertIn('same_evidence',validate_rel(r,cs,set(candidates(cs))))
    def test_same_doc(self):
        _,_,cs=inputs(0);r=wire(edge(1,0));self.assertEqual(cs[r['claim_a_id']]['document_id'],cs[r['claim_b_id']]['document_id']);self.assertFalse(validate_rel(r,cs,set(candidates(cs))))
    def test_contradictory(self):
        _,_,cs=inputs(0);r=wire(edge(1,0));r['conclusion_relations']=['agreement','opposition'];self.assertIn('contradictory_direction',validate_rel(r,cs,set(candidates(cs))))
    def test_invalid_basis(self):
        _,_,cs=inputs(0);r=copy.deepcopy(wire(edge(1,0)));r['relation_basis'][0]['claim_id']='bogus';self.assertIn('foreign_basis',validate_rel(r,cs,set(candidates(cs))))
    def test_no_extra(self):
        r=wire(edge(1,0));r['relation_role']='conflict';self.assertTrue(schema_errors(r,REL))
    def test_duplicates(self):
        _,_,cs=inputs(0);r=wire(edge(1,0));rev=dict(r,claim_a_id=r['claim_b_id'],claim_b_id=r['claim_a_id'])
        z=finalize(cs,[r,rev],set(candidates(cs)));self.assertEqual(len(z['relations']),1);self.assertEqual(z['errors'][0]['errors'],['duplicate_pair'])
    def test_context_priority(self):
        _,g,cs=inputs(13);roles_,ctx=roles(cs,g['relations']);self.assertEqual(roles_['G14_C01']['relation_role'],'conflict');self.assertTrue(roles_['G14_C01']['context_relation_ids'])
        _,g,cs=inputs(14);roles_,_=roles(cs,g['relations'])
        self.assertEqual({r['relation_role'] for r in roles_.values()},{'conflict','same_evidence_context','other'})
    def test_source(self):
        _,_,cs=inputs(0);r=wire(edge(1,0));z=finalize(cs,[r],set(candidates(cs)));self.assertTrue(z['basis_lookup']);self.assertEqual(z['claims'],cs)
        for d in z['relations'][0]['differences']:self.assertEqual(d['claim_a_value'],cs[r['claim_a_id']]['fields'][d['field']])
    def test_wire(self):
        for g in G:
            for r in g['relations']:self.assertFalse(schema_errors({'relations':[wire(r)]},SCHEMA))
    def test_blind_inputs(self):
        keys={'comparability','relation_role','comparison_status','difference_detail','conclusion_relations','gold_status','positive_ids','group'}
        def visit(v):
            if isinstance(v,dict):
                self.assertFalse(keys&set(v));[visit(x) for x in v.values()]
            elif isinstance(v,list):[visit(x) for x in v]
        for _,_,p in tasks(B):visit(json.loads(messages(p)[1]['content']))
    def test_perfect_oracle(self):
        receipts={k:r for g in G for k,r in mock(g).items()}
        z,pending=evaluate(B,G,receipts)
        self.assertTrue(all(v is True or v is None for v in z['gates'].values()))
        self.assertIsNone(z['gates']['field_micro']);self.assertTrue(pending)
        self.assertEqual(z['L3']['Strict Relation']['reference_proxy']['f1']['value'],1)
        self.assertEqual(len(pending),len({p['key']for p in pending}))
        votes={r['key']:r['predicted']==r['reference'] for r in pending}
        z,_=evaluate(B,G,receipts,votes)
        self.assertTrue(all(z['gates'].values()));self.assertEqual(z['L3']['Strict Relation']['confirmed']['f1']['value'],1)
        self.assertEqual(z['E']['input_tokens'],2*len(receipts))
    def test_empty_missing_and_malformed(self):
        b,g,_=inputs(0);rs=mock(g);r=list(rs.values());r[0]['raw_text']='{"relations":[]}';r[1]['raw_text']='broken';del rs[next(reversed(rs))]
        z,_=evaluate([b],[g],rs)
        self.assertEqual(z['L1']['JSON Parse Rate']['value'],.5);self.assertEqual(z['L1']['Input Coverage']['n'],2);self.assertEqual(z['L2']['Identity']['recall']['n'],0)
    def test_manual_paraphrase(self):
        b,g,_=inputs(0);rs=mock(g);k=g['positive_ids'][0];h=json.loads(rs[k]['raw_text']);h['relations'][0]['differences'][0]['difference_detail']='Equivalent paraphrase to be adjudicated'
        rs[k]['raw_text']=json.dumps(h);z,pend=evaluate([b],[g],rs)
        self.assertIsNone(z['L3']['Field Micro']['confirmed'])
        votes={r['key']:(r['predicted']==r['reference'] if '/basis/' in r['key'] else True) for r in pend}
        z,_=evaluate([b],[g],rs,votes);self.assertEqual(z['L3']['Field Micro']['confirmed']['f1']['value'],1)
    def test_bad_references_do_not_score(self):
        b,g,_=inputs(0);rs=mock(g);k=next(iter(rs));z=json.loads(rs[k]['raw_text'])
        z['relations'][0]['relation_basis'][0]['fields']=['made_up'];rs[k]['raw_text']=json.dumps(z)
        m,_=evaluate([b],[g],rs);self.assertLess(m['L1']['Reference Validity']['value'],1);self.assertLess(m['L3']['Conclusion Relations']['recall']['value'],1)
        self.assertEqual(m['L2']['All Annotated Pair Identity']['recall']['value'],1)
    def test_deferred_candidates(self):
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

    def test_positive_only_metrics(self):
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

    def test_gpu_guard(self):
        with self.assertRaises(PermissionError):checked_scope('27B',1)
if __name__=='__main__':unittest.main(verbosity=2)
