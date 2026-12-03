"""Small ASCII JSON grammar for the existing MCQ answer/citation protocol.

No Gold, prompt edits, external decoder, or model-generated IDs. Both key orders
are allowed; answer A/B/C/D/E and empty citations remain model choices.
"""
from functools import lru_cache

class CitationGrammar:
    def __init__(self, evidence_ids):
        assert len(evidence_ids)==len(set(evidence_ids))
        assert all(x and x.isascii() and not any(c in x for c in '"\\\n\r\t') for x in evidence_ids)
        self.ids=frozenset(evidence_ids)
        # phase, seen fields, used evidence IDs, current field, string prefix
        self.initial=('start',frozenset(),frozenset(),'','')

    @lru_cache(maxsize=20000)
    def step(self,s,c):
        phase,keys,used,field,buf=s
        def make(p,f=field,b='',k=keys,u=used):return (p,k,u,f,b)
        if c in ' \r\n\t' and phase not in ('key','answer_letter','answer_close','citation'):
            return s if phase!='done' else None
        if phase=='start':return make('key_start') if c=='{' else None
        if phase=='key_start':return make('key',b='') if c=='"' else None
        if phase=='key':
            choices={'answer','citation_ids'}-keys
            if c=='"':return make('colon',f=buf) if buf in choices else None
            v=buf+c
            return make('key',b=v) if any(x.startswith(v) for x in choices) else None
        if phase=='colon':
            return make('answer_open' if field=='answer' else 'array_open') if c==':' else None
        if phase=='answer_open':return make('answer_letter') if c=='"' else None
        if phase=='answer_letter':return make('answer_close') if c in 'ABCDE' else None
        if phase=='answer_close':return make('object_after',k=keys|{field}) if c=='"' else None
        if phase=='array_open':return make('citation_or_end') if c=='[' else None
        if phase in ('citation_or_end','citation_required'):
            if c==']' and phase=='citation_or_end':return make('object_after',k=keys|{field})
            return make('citation') if c=='"' and self.ids-used else None
        if phase=='citation':
            choices=self.ids-used
            if c=='"':return make('array_after',u=used|{buf}) if buf in choices else None
            v=buf+c
            return make('citation',b=v) if any(x.startswith(v) for x in choices) else None
        if phase=='array_after':
            if c==']':return make('object_after',k=keys|{field})
            return make('citation_required') if c==',' and self.ids-used else None
        if phase=='object_after':
            if c=='}' and keys=={'answer','citation_ids'}:return make('done')
            return make('key_start',f='') if c==',' and len(keys)==1 else None
        return None

    def consume(self,state,text):
        for c in text:
            state=self.step(state,c)
            if state is None:return None
        return state

class TokenConstraint:
    def __init__(self,tokenizer,evidence_ids,prompt_length,eos_ids,token_trie=None):
        self.g=CitationGrammar(evidence_ids)
        self.prompt_length=prompt_length
        self.eos=set(eos_ids)
        self.trie=token_trie if token_trie is not None else self.build_trie(tokenizer)
        self.prefix_states={():self.g.initial}
        self.transitions={}
        self.calls=0

    @staticmethod
    def build_trie(tokenizer):
        root={};special=set(tokenizer.all_special_ids)
        for token in range(len(tokenizer)):
            if token in special:continue
            text=tokenizer.decode([token],skip_special_tokens=False,clean_up_tokenization_spaces=False)
            if not text or not text.isascii() or any(ord(c)<32 and c not in '\r\n\t' for c in text):continue
            node=root
            for char in text:node=node.setdefault(char,{})
            node.setdefault(None,[]).append(token)
        return root

    def options(self,state):
        if state in self.transitions:return self.transitions[state]
        result={}
        if state[0]=='done':result={x:state for x in self.eos}
        else:
            def walk(node,s):
                for char,child in node.items():
                    if char is None:
                        for token in child:result[token]=s
                    else:
                        t=self.g.step(s,char)
                        if t is not None:walk(child,t)
            walk(self.trie,state)
        assert result, 'No legal next token: refuse rather than relax constraint'
        self.transitions[state]=result
        return result

    def __call__(self,batch_id,input_ids):
        assert batch_id==0
        seq=tuple(input_ids[self.prompt_length:].tolist())
        if seq not in self.prefix_states:
            parent=seq[:-1]
            assert parent in self.prefix_states, 'Unexpected nonsequential generation'
            options=self.options(self.prefix_states[parent])
            assert seq[-1] in options, 'Decoder emitted disallowed token'
            self.prefix_states[seq]=options[seq[-1]]
        self.calls+=1
        return list(self.options(self.prefix_states[seq]))
