#!/usr/bin/env python3
"""TempoMed许可检查：原文只读；仅补查PMC前置元数据，不下载正文或上传语料。"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'src'))
from medical_conflict_rag.paths import resolve_data_path

DEFAULT_OUTPUT = 'artifacts/data/derived/tempomed/license_audit_20261109_01'
CATALOG = 'artifacts/data/derived/tempomed/preparation_v2/sources/documents.jsonl'
OLD_REVIEW = 'artifacts/data/exports/partner_rag/tempomed/v2/linux_only/upload_review.csv'
API = 'https://pmc.ncbi.nlm.nih.gov/api/oai/v1/mh/'
POLICY_URL = 'https://pmc.ncbi.nlm.nih.gov/tools/oai/'
CC_URL = re.compile(r'https?://(?:www\.)?creativecommons\.org/(?:licenses/([a-z-]+)/(\d+(?:\.\d+)*)(?:/([a-z]{2})(?=/|$))?|publicdomain/(zero|mark)/(\d+(?:\.\d+)*))/?', re.I)
CC_CODES = {'by':'CC BY', 'by-sa':'CC BY-SA', 'by-nc':'CC BY-NC', 'by-nd':'CC BY-ND',
            'by-nc-nd':'CC BY-NC-ND', 'by-nc-sa':'CC BY-NC-SA'}
NAMES = {'prepare_under_terms':'可按明确许可条件准备', 'batch_use_scope_review':'统一确认合作用途和许可条件',
         'article_review':'需逐篇确认', 'additional_basis_or_permission':'需确认其他依据或补充授权'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def rows(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def compact(value):
    return re.sub(r'\s+', ' ', value or '').strip()


def pmcid(value):
    match=re.fullmatch(r'(?:PMC)?(\d+)',str(value or ''),re.I)
    return 'PMC'+match[1] if match else ''


def local_pmcid(document):
    values={pmcid(document.get('id'))}
    for passage in document.get('passages',[]):
        info=passage.get('infons',{})
        if info.get('type')!='front':continue
        for key in ['article-id_pmc','article-id_pmcid','article-id_pmcaid']:
            values.add(pmcid(info.get(key)))
    values.discard('')
    if len(values)!=1:raise ValueError('本地PMCID缺失或不同字段冲突，不能猜ID')
    return next(iter(values))


def collect_local(root=ROOT):
    catalog=rows(root/CATALOG)
    with (root/OLD_REVIEW).open(encoding='utf-8-sig',newline='') as f:
        old=list(csv.DictReader(f))
    old_by_id={r['pmid']:r for r in old}
    if len(catalog)!=557 or len(old_by_id)!=557:
        raise ValueError('固定557篇清单数量变化')
    result=[]
    credit_pattern=re.compile(r'(?:reproduced|reprinted|adapted).{0,100}(?:with permission|by permission)|(?:figure|table)\s*\d+.{0,70}copyright',re.I)
    for item in catalog:
        pid=str(item['pmid']); source=resolve_data_path(item['source_path'],root)
        source.relative_to(root/'artifacts/data/raw/tempomed')
        if sha(source)!=item['source_sha256']:
            raise ValueError('原文SHA变化：'+pid)
        data=json.loads(source.read_text(encoding='utf-8'))
        docs=[d for c in data for d in c.get('documents',[])]
        if len(docs)!=1: raise ValueError('BioC原文不是单篇：'+pid)
        doc=docs[0]; front=[(i,p) for i,p in enumerate(doc.get('passages',[]))
                           if p.get('infons',{}).get('type')=='front']
        ids={str(p['infons'].get('article-id_pmid')) for _,p in front if p['infons'].get('article-id_pmid')}
        if ids and ids!={pid}: raise ValueError('原文PMID不匹配：'+pid)
        statements=[]; dois=[]; journals=[]; credits=[]
        for i,p in front:
            info=p['infons']
            if info.get('license'): statements.append({'text':compact(info['license']),
                'source':str(source.relative_to(root))+f'#documents[0].passages[{i}].infons.license'})
            if info.get('article-id_doi'):dois.append(info['article-id_doi'])
            if info.get('journal-title'):journals.append(info['journal-title'])
        for i,p in enumerate(doc.get('passages',[])):
            if p.get('infons',{}).get('section_type')=='REF':continue
            text=compact(p.get('text',''))
            match=credit_pattern.search(text)
            if match:credits.append(f'passage {i}: '+text[max(0,match.start()-70):match.end()+100])
        original=old_by_id[pid]
        if original['license_as_released']!=item['license_as_released']:
            raise ValueError('旧许可清单与来源目录不一致：'+pid)
        result.append({'pmid':pid,'pmcid':local_pmcid(doc),'title':item['title'],
            'doi':next(iter(dict.fromkeys(dois)),''),'journal':next(iter(dict.fromkeys(journals)),''),
            'source_path':str(source.relative_to(root)),'source_sha256':item['source_sha256'],
            'old_license':original['license_as_released'],'bioc_label':doc.get('infons',{}).get('license',''),
            'statements':statements,'third_party_credits':credits})
    if set(old_by_id)!={r['pmid'] for r in result}:raise ValueError('旧清单文章集合不一致')
    return result


def local_name(tag):
    return tag.rsplit('}',1)[-1]


def parse_front_matter(xml, expected_pmid, expected_pmcid):
    root=ET.fromstring(xml)
    if any(local_name(e.tag)=='body' for e in root.iter()):
        raise ValueError('前置元数据接口返回正文，停止，不使用或保存全文')
    error=next((compact(''.join(e.itertext())) for e in root.iter() if local_name(e.tag)=='error'),None)
    if error:raise ValueError('OAI错误：'+error)
    ids={}
    for e in root.iter():
        if local_name(e.tag)=='article-id':ids.setdefault(e.get('pub-id-type'),[]).append(compact(''.join(e.itertext())))
    found_pmcs={pmcid(s) for k in ['pmcid','pmc','pmcaid'] for s in ids.get(k,[]) if pmcid(s)}
    if found_pmcs!={expected_pmcid} or (ids.get('pmid') and set(ids['pmid'])!={expected_pmid}):
        raise ValueError('官方元数据文章身份不一致')
    get=lambda tag:list(dict.fromkeys(compact(''.join(e.itertext())) for e in root.iter() if local_name(e.tag)==tag))
    statements=[];links=[]
    for e in root.iter():
        if local_name(e.tag)=='license':
            statements.append(compact(' '.join(e.itertext())))
            for child in e.iter():
                for k,v in child.attrib.items():
                    if local_name(k)=='href':links.append(v)
                if local_name(child.tag)=='license_ref' and child.text:links.append(child.text.strip())
    return {'pmid':expected_pmid,'pmcid':expected_pmcid,'doi':next(iter(ids.get('doi',[])),''),
        'title':next(iter(get('article-title')),''),'publisher':' | '.join(get('publisher-name')),
        'journal':' | '.join(get('journal-title')),'copyright_statement':' | '.join(get('copyright-statement')),
        'copyright_holder':' | '.join(get('copyright-holder')),'statements':list(dict.fromkeys(statements)),
        'license_urls':list(dict.fromkeys(links))}


def metadata_url(pmc):
    return API+'?'+urllib.parse.urlencode({'verb':'GetRecord','identifier':'oai:pubmedcentral.nih.gov:'+pmc[3:],
                                          'metadataPrefix':'pmc_fm'})


def fetch_metadata(articles, output, interval=1.25):
    if interval<1:raise ValueError('请求间隔至少1秒，不并发')
    cache=output/'official_metadata.jsonl'
    previous={r['pmid']:r for r in rows(cache)} if cache.exists() else {}
    if set(previous)-{a['pmid'] for a in articles}:raise ValueError('缓存含其他文章')
    pending=[a for a in articles if a['pmid'] not in previous]
    eastern=datetime.now(ZoneInfo('America/New_York'))
    if len(pending)>100 and eastern.weekday()<5 and 5<=eastern.hour<21:
        raise ValueError('PMC要求100次以上请求避开美东工作日05—21点；本次不启动')
    consecutive_errors=0;last=0.0
    with cache.open('a' if cache.exists() else 'x',encoding='utf-8') as f:
        for i,article in enumerate(pending,1):
            pmc=article['pmcid'];url=metadata_url(pmc)
            record={'pmid':article['pmid'],'pmcid':pmc,'url':url,
                    'retrieved_at':datetime.now(timezone.utc).isoformat(),'metadata_only':True}
            if not pmc:raise ValueError('原文缺少PMCID，不能猜ID')
            time.sleep(max(0,last+interval-time.monotonic()));last=time.monotonic()
            try:
                request=urllib.request.Request(url,headers={'User-Agent':'medical_conflict_rag-license-metadata/1',
                    'Accept-Encoding':'gzip, deflate','Accept':'application/xml'})
                with urllib.request.urlopen(request,timeout=30) as response:
                    body=response.read(2*1024*1024+1);encoding=response.headers.get('Content-Encoding','')
                    record['http_status']=response.status
                if encoding=='gzip':body=gzip.decompress(body)
                elif encoding=='deflate':
                    import zlib
                    body=zlib.decompress(body)
                if len(body)>2*1024*1024:raise ValueError('元数据响应超过2MiB，停止')
                xml=body.decode('utf-8')
                record['metadata']=parse_front_matter(xml,article['pmid'],pmc)
                record.update(status='ok',response_sha256=hashlib.sha256(body).hexdigest(),response_xml=xml)
                consecutive_errors=0
            except (urllib.error.URLError,TimeoutError) as exc:
                record.update(status='network_error',error=type(exc).__name__)
                if isinstance(exc,urllib.error.HTTPError):record['http_status']=exc.code
                consecutive_errors+=1
            f.write(json.dumps(record,ensure_ascii=False)+'\n');f.flush()
            if i%25==0 or record['status']!='ok':print(f'[metadata] {len(previous)+i}/{len(articles)} {record["status"]}',flush=True)
            if consecutive_errors>=3 or record.get('http_status') in {401,403,429}:
                print('[metadata] 连续网络错误/访问限制，停止补查，不自动重试',flush=True);break
    return {r['pmid']:r for r in rows(cache)}


def detect_licenses(texts, urls=()):
    found=set();versions=set();links=set(urls)
    for text in texts:
        links.update(re.findall(r'https?://[^\s<>"\)]+',text))
    for link in links:
        match=CC_URL.search(link)
        if not match:continue
        if match[1] and match[1].lower() in CC_CODES:found.add(CC_CODES[match[1].lower()]);versions.add(match[2])
        elif match[4]=='zero':found.add('CC0');versions.add(match[5])
    for text in texts:
        # 仅检查文章自身许可段落/标签，不在正文参考文献或网站页脚猜许可。
        if re.search(r'\bCC\s*0\b|Creative Commons Zero',text,re.I):found.add('CC0')
        for match in re.finditer(r'\bCC\s+BY(?:[-\s]+(?:NC|ND|SA)){0,2}\b',text,re.I):
            parts=re.findall(r'BY|NC|ND|SA',match[0].upper());code='-'.join(parts).lower()
            if code in CC_CODES:found.add(CC_CODES[code])
        for match in re.finditer(r'Creative Commons\s+Attribution([^.;\n]{0,110})',text,re.I):
            tail=match[1].lower();code='by'
            if re.search(r'non[-\s]?commercial',tail):code+='-nc'
            if re.search(r'no[-\s]?(?:derivatives|derivs|derivative)',tail):code+='-nd'
            elif re.search(r'share[-\s]?alike',tail):code+='-sa'
            # 有明确CC BY-NC等简称时，不把后面的泛称Attribution再误报为独立BY许可。
            specific_abbrev=re.search(r'\bCC\s+BY[-\s]+(?:NC|ND|SA)\b',text,re.I)
            if code!='by' or not specific_abbrev:found.add(CC_CODES[code])
    clean_links=sorted(set((match[0] if (match:=CC_URL.search(link)) else link).rstrip('.,;') for link in links))
    return found,sorted(versions),clean_links


def assess(article, fetched):
    remote=fetched.get('metadata',{}) if fetched and fetched.get('status')=='ok' else {}
    statements=[s['text'] for s in article['statements']]+remote.get('statements',[])
    urls=remote.get('license_urls',[])
    strong,versions,links=detect_licenses(statements,urls)
    data_cc0=any(re.search(r'Creative Commons Public Domain Dedication.*?applies to the data',s,re.I) for s in statements)
    if data_cc0 and 'CC0' in strong and strong-{'CC0'}:
        strong.remove('CC0')
        # 正文BY与附属数据CC0属于不同对象，不能合并成许可冲突或把正文当成CC0。
        versions=sorted({m[2] for link in links if (m:=CC_URL.search(link)) and m[1]})
    weak,_,_=detect_licenses([article['bioc_label']])
    reasons=[];all_types=strong|weak
    if len(all_types)>1:reasons.append('本地标签与许可声明/官方元数据出现不同许可，需要确认适用范围或版本')
    if len(all_types)>1:license_type='CONFLICT'
    elif strong:license_type=' | '.join(sorted(strong))
    elif weak:license_type=' | '.join(sorted(weak))
    elif statements:license_type='CUSTOM'
    elif article['bioc_label'].upper() in {'NO-CC CODE','NO-CC'}:license_type='NO-CC'
    else:license_type='UNKNOWN'
    exact=bool(strong) and len(all_types)==1
    cc_links=[u for u in links if CC_URL.search(u) and not (data_cc0 and '/publicdomain/' in u)]
    if article['third_party_credits']:reasons.append('原文出现第三方图表/转载署名，需确认导出文段是否覆盖其额外权利')
    if license_type in {'CUSTOM','NO-CC','UNKNOWN'}:
        reasons.append('自定义许可需确认合作方处理适用范围/时效' if license_type=='CUSTOM' else '未找到覆盖合作方传输/处理的明确再利用许可；NO-CC不等于禁止使用')
    if license_type in {'CC BY','CC0'} and (not exact or not cc_links):
        reasons.append('只有许可家族或机器标签，尚缺可定位的具体许可条款/版本链接')
    disposition='article_review' if reasons else (
        'prepare_under_terms' if license_type in {'CC BY','CC0'} else 'batch_use_scope_review')
    if license_type in {'NO-CC','UNKNOWN'} and len(all_types)<=1:
        disposition='additional_basis_or_permission'
    nc=any('NC' in s for s in all_types);nd=any('ND' in s for s in all_types);sa=any('SA' in s for s in all_types)
    scope=nc or nd or sa or license_type=='CUSTOM'
    if disposition=='prepare_under_terms':
        action='可准备；保留作者/题名/文章链接/原许可及版本，标明切块处理；不等于已批准实际上传'
        reason='原始许可段落及具体许可链接明确；仅限许可证覆盖的材料'
        group=license_type
    elif disposition=='batch_use_scope_review':
        rules=[]
        if nc:rules.append('确认本次合作方处理属于允许的非商业用途')
        if nd:rules.append('确认切块、编码及传递是否满足该版本ND条款')
        if sa:rules.append('确认适用的相同方式共享义务')
        action='未放行上传；先统一'+ '；'.join(rules)+'；条件不满足时另申请授权'
        reason='许可证类型已明确，待项目用途确认，不需逐篇重找许可证'
        group=license_type+'-project-scope'
    else:
        reason='；'.join(reasons)
        action=('暂不准备上传；确认其他适用依据，必要时向权利人申请授权；不能仅凭可下载作许可判断'
                if disposition=='additional_basis_or_permission' else '暂不准备上传；按证据链接检查许可范围、时效或第三方材料')
        group=('CUSTOM-COVID-research-terms' if license_type=='CUSTOM' and any('covid' in s.lower() or 'resource centre' in s.lower() for s in statements)
               else license_type+'-article-check')
    pmc_url='https://pmc.ncbi.nlm.nih.gov/articles/'+article['pmcid']+'/'
    doi=remote.get('doi') or article['doi'];doi_url='https://doi.org/'+doi if doi else ''
    ev_sources=[s['source'] for s in article['statements']]
    if remote:ev_sources.append('PMC OAI-PMH pmc_fm: article-meta/permissions')
    return {'pmid':article['pmid'],'pmcid':article['pmcid'],'doi':doi,'title':article['title'],
        'publisher':remote.get('publisher',''),'journal':remote.get('journal') or article['journal'],
        'license':license_type,'license_candidates':' | '.join(sorted(all_types)),
        'license_versions':' | '.join(versions),'license_urls':' | '.join(links),
        'data_license':'CC0' if data_cc0 else '',
        'original_license_as_released':article['old_license'],
        'original_license_statement':' | '.join(dict.fromkeys(statements)),
        'copyright_statement':remote.get('copyright_statement',''),'copyright_holder':remote.get('copyright_holder',''),
        'pmc_url':pmc_url,'publisher_article_url':doi_url,
        'evidence_links':' | '.join([pmc_url]+([fetched['url']] if remote else [])),
        'evidence_sources':' | '.join(ev_sources) or article['source_path']+'#documents[0].infons.license',
        'verification_status':('conflicting_evidence' if len(all_types)>1 else 'explicit_statement_and_url' if exact and cc_links else
            'custom_terms_found' if license_type=='CUSTOM' else 'no_explicit_reuse_grant' if license_type=='NO-CC' else 'family_only_or_unknown'),
        'official_metadata_status':fetched.get('status','not_queried') if fetched else 'not_queried',
        'disposition':disposition,'disposition_zh':NAMES[disposition],
        'needs_manual_article_review':str(disposition in {'article_review','additional_basis_or_permission'}).lower(),
        'needs_project_use_confirmation':str(scope).lower(), 'review_group':group,
        'uncertainty_reason':reason,'suggested_action':action,
        'third_party_credit_examples':' | '.join(article['third_party_credits'][:3]),
        'source_path':article['source_path'],'source_sha256':article['source_sha256']}


def write_csv(path, records, fields):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(records)


def run(output, online=False, interval=1.25):
    output=(ROOT/output).resolve();output.relative_to(ROOT/'artifacts/data/derived/tempomed')
    if any((output/name).exists() for name in ['license_audit.csv','manual_review.csv','manifest.json']):
        raise FileExistsError('不覆盖已有许可结果，请指定新版本目录')
    old_sha=sha(ROOT/OLD_REVIEW);catalog_sha=sha(ROOT/CATALOG)
    articles=collect_local();output.mkdir(parents=True,exist_ok=True)
    print('[local] 557篇原始SHA与旧清单匹配；补查只用PMC pmc_fm元数据，不取正文',flush=True)
    fetched=fetch_metadata(articles,output,interval) if online else (
        {r['pmid']:r for r in rows(output/'official_metadata.jsonl')} if (output/'official_metadata.jsonl').exists() else {})
    for record in fetched.values():
        if record.get('status')=='ok':
            record['metadata']=parse_front_matter(record['response_xml'],record['pmid'],record['pmcid'])
    result=[assess(a,fetched.get(a['pmid'])) for a in articles]
    groups=Counter(r['review_group'] for r in result)
    for r in result:r['review_group_size']=groups[r['review_group']]
    manual=[r for r in result if r['needs_manual_article_review']=='true']
    result.sort(key=lambda r:int(r['pmid']));manual.sort(key=lambda r:(r['review_group'],int(r['pmid'])))
    if sha(ROOT/OLD_REVIEW)!=old_sha or sha(ROOT/CATALOG)!=catalog_sha:raise ValueError('原清单/来源目录变化')
    for a in articles:
        if sha(ROOT/a['source_path'])!=a['source_sha256']:raise ValueError('运行期间原文变化')
    write_csv(output/'license_audit.csv',result,list(result[0]))
    write_csv(output/'manual_review.csv',manual,list(result[0]))
    manifest={'schema':'tempomed_license_audit_v1','created_at':datetime.now(timezone.utc).isoformat(),
        'inputs':{OLD_REVIEW:old_sha,CATALOG:catalog_sha},'script_sha256':sha(Path(__file__)),
        'metadata_api':API,'metadata_prefix':'pmc_fm','policy_reference':POLICY_URL,
        'request_interval_seconds':interval,'concurrent_requests':False,'fulltext_downloaded':False,
        'uploaded':False,'corpus_modified':False,'benchmark_filtered':False,
        'counts':{'articles':len(result),'licenses':dict(Counter(r['license'] for r in result)),
            'dispositions':dict(Counter(r['disposition'] for r in result)),
            'manual_article_review':len(manual),'project_scope_review':sum(r['needs_project_use_confirmation']=='true' for r in result),
            'official_metadata':dict(Counter(r.get('status') for r in fetched.values()))},
        'outputs':{p.name:sha(p) for p in output.iterdir() if p.is_file()}}
    with (output/'manifest.json').open('x',encoding='utf-8') as f:json.dump(manifest,f,ensure_ascii=False,indent=2);f.write('\n')
    print('[licenses]',manifest['counts']['licenses'],flush=True)
    print('[metadata]',manifest['counts']['official_metadata'],'publisher_known=',sum(bool(r['publisher']) for r in result),flush=True)
    print('[actions]',manifest['counts']['dispositions'],'manual_articles=',len(manual),'project_scope=',manifest['counts']['project_scope_review'],flush=True)
    print('[complete]',output.relative_to(ROOT),'旧清单/557原文SHA未变；无上传/删减/模型/GPU',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default=DEFAULT_OUTPUT)
    parser.add_argument('--online',action='store_true',help='只读补查PMC官方前置元数据；单线程，不抓取文章网页')
    parser.add_argument('--interval',type=float,default=1.25)
    args=parser.parse_args();run(args.output,args.online,args.interval)
