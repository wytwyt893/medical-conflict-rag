"""Public dataset-only downloader: resumable parts, length/hash receipts, no model API."""
from __future__ import annotations
import hashlib,json,time,urllib.request,urllib.error
from datetime import datetime,timezone
from pathlib import Path


def fingerprint(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
    return dict(bytes=Path(path).stat().st_size,sha256=h.hexdigest())


def fetch(url,path,*,max_bytes=600*1024*1024,timeout=60):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    receipt=path.with_name(path.name+'.download.json');part=path.with_name(path.name+'.part')
    if path.exists():
        if not receipt.exists():raise ValueError('Existing download lacks receipt; do not overwrite '+str(path))
        r=json.loads(receipt.read_text())
        if r['url']!=url or r['file']!=fingerprint(path):raise ValueError('Cached download identity mismatch')
        return r
    start=time.monotonic();offset=part.stat().st_size if part.exists() else 0
    headers={'User-Agent':'MCR-public-dataset-audit/1.0','Accept-Encoding':'identity'}
    if offset:headers['Range']=f'bytes={offset}-'
    attempt=dict(url=url,requested_at=datetime.now(timezone.utc).isoformat(),resume_offset=offset)
    try:
        with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=timeout) as response:
            status=response.status
            if offset and status!=206:raise ValueError('Server ignored resume Range; preserve part and stop')
            if status==206 and not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                raise ValueError('Unexpected resume range; refuse mixed file')
            declared=response.headers.get('Content-Length');expected=int(declared) if declared is not None else None
            if expected is not None and offset+expected>max_bytes:raise ValueError('Response exceeds explicit dataset size cap')
            n=0
            with part.open('ab' if offset else 'wb') as f:
                while data:=response.read(1024*1024):
                    n+=len(data)
                    if offset+n>max_bytes:raise ValueError('Dataset file exceeds size cap')
                    f.write(data)
            if expected is not None and n!=expected:raise ValueError('Content-Length mismatch; retain resumable part')
            r=dict(**attempt,status=status,received_bytes=n,final_url=response.url,
                etag=response.headers.get('ETag'),last_modified=response.headers.get('Last-Modified'),
                elapsed_seconds=time.monotonic()-start,file=fingerprint(part))
        part.rename(path);receipt.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
        return r
    except Exception as exc:
        attempt.update(error_type=type(exc).__name__,error=str(exc),elapsed_seconds=time.monotonic()-start)
        with path.with_name(path.name+'.failures.jsonl').open('a') as f:f.write(json.dumps(attempt,ensure_ascii=False)+'\n')
        raise


def json_get(url,path):
    fetch(url,path,max_bytes=20*1024*1024,timeout=30)
    return json.loads(Path(path).read_text())
