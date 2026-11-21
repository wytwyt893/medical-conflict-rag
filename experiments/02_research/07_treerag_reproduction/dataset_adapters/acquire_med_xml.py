"""Fetch only the pre-registered <=20 PMC records; metadata gates full-text access."""
import json,time,xml.etree.ElementTree as ET
from pathlib import Path
from download import fetch,fingerprint

ROOT=Path('artifacts/data/raw/medevidence/pmc_structure_pilot_20261121_01')
def local(n):return n.tag.rsplit('}',1)[-1]
def nodes(r,tag):return [n for n in r.iter() if local(n)==tag]
def text(n):return ''.join(n.itertext()).strip()
def main():
    selection=json.loads((ROOT/'selection_manifest.json').read_text())['pmids']
    assert len(selection)==20 and len(set(selection))==20
    ids={str(r['pmid']):r for r in json.loads((ROOT/'id_conversion.json').read_text())['records']}
    out=[]
    for pmid in selection:
        r=dict(pmid=pmid,pmcid=ids[pmid]['pmcid'],status='metadata_pending')
        base='https://pmc.ncbi.nlm.nih.gov/api/oai/v1/mh/?verb=GetRecord&identifier=oai:pubmedcentral.nih.gov:'+r['pmcid'][3:]
        try:
            time.sleep(.5)
            p=ROOT/'metadata'/f'{pmid}.xml';fetch(base+'&metadataPrefix=pmc_fm',p,max_bytes=5*1024*1024,timeout=40)
            root=ET.parse(p).getroot();r['metadata_path']=str(p);r['metadata_file']=fingerprint(p)
            if nodes(root,'error'):raise ValueError('OAI metadata error: '+text(nodes(root,'error')[0]))
            article=nodes(root,'article')[0]
            aids={n.get('pub-id-type'):text(n) for n in nodes(article,'article-id')}
            if aids.get('pmid')!=pmid or aids.get('pmc',aids.get('pmcid','')).removeprefix('PMC')!=r['pmcid'][3:]:
                raise ValueError('PMC/PMID identity mismatch')
            r['licenses']=[dict(text=text(n),attributes=n.attrib) for n in nodes(article,'license')]
            r['sets']=[text(n) for n in nodes(root,'setSpec')]
            # The official pmc-open OAI set authorizes reuse-eligible full-text delivery;
            # retain article terms; this does not authorize third-party upload.
            if 'pmc-open' not in r['sets']:
                r['status']='not_in_pmc_open_no_fulltext_request';out.append(r);continue
            time.sleep(.5)
            p=ROOT/'xml'/f'{pmid}.xml';fetch(base+'&metadataPrefix=pmc',p,max_bytes=15*1024*1024,timeout=40)
            x=ET.parse(p).getroot()
            if nodes(x,'error'):raise ValueError('OAI fulltext error: '+text(nodes(x,'error')[0]))
            a=nodes(x,'article')[0];ai={n.get('pub-id-type'):text(n) for n in nodes(a,'article-id')}
            if ai.get('pmid')!=pmid:raise ValueError('Fulltext PMID mismatch')
            if not nodes(a,'body'):raise ValueError('Fulltext body missing')
            r.update(status='xml_acquired_identity_verified',xml_path=str(p),xml_file=fingerprint(p),third_party_upload_authorized=False)
        except Exception as e:r.update(status='unresolved',error=type(e).__name__+': '+str(e))
        out.append(r);print(pmid,r['status'],flush=True)
    p=ROOT/'acquisition_manifest.json'
    with p.open('x') as f:json.dump(dict(selection_fixed=True,requests_sequential=True,max_documents=20,records=out),f,ensure_ascii=False,indent=2)
if __name__=='__main__':main()
