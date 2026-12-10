"""Independent pre-inference checks for controlled English / frozen synthetic references."""
import re
from pipeline import A, FIELDS, value
def check(rows):
    for row in rows:
        text=row["evidence"]
        sentences=re.split(r"(?<=\.)\s+(?=[A-Z])",text)
        cs=row["claims"]
        if len(sentences)!=len(cs):
            raise ValueError(("unbound extra/missing proposition",row["evidence_id"]))
        for i,(s,c) in enumerate(zip(sentences,cs)):
            sv,pv,ov=(value(c,f) for f in ("subject","predicate","object"))
            assert s.count(f"{sv} {pv} {ov}")==1
            assert all(v['state'] in A.STATES for v in c['fields'].values())
            assert all(A.B.source_ok(c,f,text) for f in FIELDS if value(c,f) is not None)
            cond=value(c,"restriction");pop=value(c,"population")
            if "this cohort at that follow-up" in s:
                assert i==1 and pop in sentences[0] and cond in sentences[0]
            else:
                assert all(v is None or v in s for v in (cond,pop))
            # Explicit numerical magnitudes, units, statistical modifiers, and comparator bind to this result.
            mag=value(c,"quantitative_result")
            if mag:
                amount,prob=mag.split("; ")
                assert f"by {amount} compared with {value(c,'comparator')}" in s
                assert f", {prob})" in s
                assert ("not statistically significant" in s)==(value(c,"statistical_status")=="nonsignificant")
            if pv=="might reduce":assert c["fields"]["polarity"]=={"state":"uncertain","value":None}
            if pv=="did not change":assert value(c,"polarity")==5
            if pv=="does not recommend":assert value(c,"polarity")==2
            assert set(c["fields"])==set(FIELDS)

