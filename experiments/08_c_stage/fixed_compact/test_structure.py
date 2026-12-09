import json
import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'src'))
from medical_conflict_rag.contracts import RawOutput
from structure import EvidenceDelivery, assemble, check_pair, REL, spans


class SourceDeliveryTests(unittest.TestCase):
    evidence={'evidence_id':'E1','text':'The difference was 1.25 points.'}

    def test_literal_and_failed_fields(self):
        fields={'outcome':{'state':'observed','value':'points','span':'S1'},
                'quantitative_result':{'state':'observed','value':'1.25','span':'S1'},
                'population':{'state':'observed','value':'adults','span':'S1'},
                'condition':{'state':'uncertain'}}
        row=assemble(self.evidence,RawOutput(json.dumps({'claims':[{'source_span':'S1','fields':fields}]})))
        self.assertEqual(row['status'],'partial')
        claim=row['claims'][0]
        self.assertEqual(claim['states']['population'],'extraction_failed')
        self.assertEqual(claim['states']['condition'],'uncertain')
        self.assertEqual(claim['states']['intervention'],'undeclared')
        p=claim['fields']['quantitative_result']
        self.assertEqual(self.evidence['text'][p['start']:p['end']],'1.25')

    def test_empty_and_failed_delivery(self):
        for raw,status in [('{}','extraction_failed'),('{"claims":[]}','no_claim_reported')]:
            ledger=[]
            d=EvidenceDelivery(lambda *args:RawOutput(raw), lambda _,r:ledger.append(r))
            for _ in range(2):
                claims,pairs=d.annotate('question',[self.evidence])
                self.assertEqual(claims[0]['status'],status)
                self.assertEqual(pairs,[])
            self.assertEqual(len(ledger),1)
            self.assertEqual(ledger[0]['evidence'],self.evidence)

    def test_significance_alone_does_not_make_conflict(self):
        r={k:opts.split()[0] for k,opts in REL.items()}
        r.update(evidence_refs=['E1#C1','E2#C1'],conflict_type='direct_conflict',statistical_relation='different')
        self.assertIsNone(check_pair(RawOutput(json.dumps(r)),r['evidence_refs'])[0])

if __name__=='__main__': unittest.main()
