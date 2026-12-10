import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from evaluation import *
from pipeline import repair,process

def claim(s="Arm R",p="reduced",o="pain",pol=2):
    vals=dict(subject=s,predicate=p,object=o,polarity=pol,statement_type="result",effect_direction="lower")
    return {"fields":{f:{"state":"observed" if f in vals else "not_reported","value":vals.get(f)} for f in FIELDS},
            "source_span":{k:[v] for k,v in {"subject":s,"predicate":p,"object":o}.items()}}
class Tests(unittest.TestCase):
    def test_repair(self):
        c=claim(pol=8);original=copy.deepcopy(c)
        r,ev=repair(c,"Arm R reduced pain.","t",0)
        self.assertEqual(value(r,"polarity"),2);self.assertEqual(original,c)
        self.assertEqual(repair(r,"Arm R reduced pain.","t",0)[0],r)
        self.assertTrue(all("supporting_span" in x for x in ev))
    def test_unbound(self):
        for text in ("Arm R might have reduced pain.","Arm R did not reduce pain.","Arm R slightly reduced pain.",
                     "Arm R completely reduced pain.","It is unclear whether Arm R reduced pain.",
                     "Arm R reduced fatigue; Arm Q reduced pain."):
            self.assertEqual(value(repair(claim(pol=8),text,"x",0)[0],"polarity"),8)
    def test_dose(self):
        c=claim(pol=8);c['fields']['restriction']={"state":"observed","value":"20 mg"}
        self.assertEqual(value(repair(c,"At 5 mg Arm R reduced pain. At 20 mg Arm Q increased pain.","x",0)[0],"polarity"),8)
    def test_missing_unknown(self):
        c=claim();c["fields"]["polarity"]={"state":"uncertain","value":None}
        self.assertIsNone(value(repair(c,"Arm R reduced pain.","x",0)[0],"polarity"))
    def test_direction(self):
        g=claim();p=claim(p="increased",pol=8)
        self.assertTrue(align([g],[p],.4)[0])
        self.assertFalse(semantic(g,p)[1]);self.assertNotEqual(sign(4),sign(5))
    def test_modifiers(self):
        self.assertFalse(equal("predicate","reduced","did not reduce"))
        self.assertTrue(equal("subject","the trial","trial"));self.assertTrue(equal("predicate","did recommend","recommend"))
        for a,b in [("5 mg","50 mg"),("5 mg","5 g"),("adults","children"),("may reduce","reduced"),("at 2 weeks","at 3 weeks")]:
            self.assertFalse(equal("restriction",a,b))
    def test_boundary(self):
        g=claim(p="reduced total",o="pain");p=claim(p="reduced",o="total pain")
        self.assertTrue(semantic(g,p)[1]);self.assertFalse(semantic(g,p)[0]["predicate"])
    def test_degree(self):
        g=claim(p="slightly reduced",pol=4);p=claim(pol=4)
        self.assertTrue(semantic(g,p)[1]);self.assertFalse(semantic(g,claim(pol=2))[1])
    def test_ambiguous(self):
        g=claim()
        self.assertEqual(align([g],[g,g],.5),([],1))
        self.assertEqual(align([g,g],[g,g],.5),([],2))
    def test_unsupported(self):
        c=claim();c['source_span']['object']=["Arm R"]
        r=process(dict(parse_ok=True,claims=[c]),dict(evidence_id="x",evidence="Arm R reduced pain."),False)
        self.assertEqual(r["audited"][0]["audit"]["object"]["semantic_support"],"not_verified")
        self.assertFalse(set(quotes(c,"object"))&set(quotes(claim(),"object")))
    def test_mask(self):
        c=claim();del c['source_span']['object']
        row=dict(evidence_id="x",evidence="Arm R reduced pain.")
        a=process(dict(parse_ok=True,claims=[c,None,{"fields":7}]),row,False)["audited"]
        self.assertEqual(len(a),3);self.assertTrue(a[0]['retained']);self.assertIsNone(value(a[0],"object"))
        self.assertFalse(a[-1]['retained'])
        self.assertEqual(process(dict(parse_ok=False,claims=[]),row,True)["audited"],[])
    def test_crosssentence(self):
        c=claim();c["fields"]["population"]={"state":"observed","value":"children"}
        self.assertFalse(any(e["deterministic_status"]=="changed" for e in repair(c,"Children were excluded. Arm R reduced pain in adults.","x",0)[1]))
    def test_shape(self):
        for c in ([],None,{},{"fields":"x"},{"fields":{},"source_span":2}):
            self.assertEqual(repair(c,"x","x",0)[0],c)
if __name__=="__main__":unittest.main()

