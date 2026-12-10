"""Blind input builder. Contains no relation annotations or reference importer."""
from protocol import *
def tasks(groups):
    for group in groups:
        cs={c['claim_id']:c for e in group['evidence'] for c in e['claims']}
        ev={e['evidence_id']:e['evidence'] for e in group['evidence']}
        for a,b in candidates(cs):
            yield group['topic'],rid((a,b)),dict(claims=[cs[a],cs[b]],evidence={cs[k]['evidence_id']:ev[cs[k]['evidence_id']] for k in (a,b)})
def messages(payload):
    s=(ROOT/'prompts/extraction_v1.txt').read_text()+'\nWire schema:\n'+json.dumps(SCHEMA,separators=(',',':'))
    return [dict(role='system',content=s),dict(role='user',content=json.dumps(payload,ensure_ascii=False,separators=(',',':')))]
def tokenize(tk,payload):
    return tk.apply_chat_template(messages(payload),tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False)
def filename(key):return key.replace('/','__')+'.json'
