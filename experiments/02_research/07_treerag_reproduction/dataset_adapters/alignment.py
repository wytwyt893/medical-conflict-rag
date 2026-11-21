"""Conservative character alignment; no changes to released annotations."""
import re
def squash(text):
    # Whitespace only: no case, punctuation, numbers, Greek letters or semantics rewritten.
    out=[];positions=[]
    for i,c in enumerate(text):
        if not c.isspace():out.append(c);positions.append(i)
    return ''.join(out),positions

def occurrences(text,quote,limit=3):
    result=[];i=0
    if not quote:return result
    while len(result)<limit:
        i=text.find(quote,i)
        if i<0:break
        result.append((i,i+len(quote)));i+=max(1,len(quote))
    return result

def locate(text,quote,*,normalized=None):
    hits=occurrences(text,quote)
    if len(hits)==1:return dict(status='unique_exact',start=hits[0][0],end=hits[0][1])
    if len(hits)>1:return dict(status='alignment_unresolved',reason='ambiguous_exact_match')
    q,_=squash(quote)
    if len(q)<8:return dict(status='alignment_unresolved',reason='too_short_for_normalized_recovery')
    s,idx=normalized if normalized is not None else squash(text);hits=occurrences(s,q)
    if len(hits)==1:
        a,z=hits[0];return dict(status='unique_whitespace_normalized',start=idx[a],end=idx[z-1]+1)
    return dict(status='alignment_unresolved',reason='ambiguous_normalized_match' if hits else 'no_exact_or_whitespace_match')

def official_offset(text,quote,start,end):
    out=dict(original_start=start,original_end=end,original_end_convention='release_documentation_inclusive',
        coordinate_system='official_v2_plaintext_unicode_codepoints')
    if 0<=start<=end<len(text) and text[start:end+1]==quote:
        return dict(**out,status='exact_inclusive',start=start,end=end+1)
    if 0<=start<=end<=len(text) and text[start:end]==quote:
        return dict(**out,status='exact_exclusive_observed',start=start,end=end)
    # A bounded local whitespace audit is distinct from recovered global location.
    if 0<=start<end<=len(text):
        a,z=max(0,start-4),min(len(text),end+5)
        local=locate(text[a:z],quote)
        if local['status']!='alignment_unresolved':return dict(**out,status='local_recovered_'+local['status'],start=a+local['start'],end=a+local['end'])
    return dict(**out,**locate(text,quote))
