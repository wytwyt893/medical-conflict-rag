// Offline functional check of the generated report UI; no browser/network dependencies.
const fs=require('fs'),vm=require('vm'),assert=require('assert').strict;
const html=fs.readFileSync(process.argv[2],'utf8');
const raw=html.match(/<script id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const data=JSON.parse(raw),elements={};
class Element{
  constructor(tag){this.tag=tag;this.children=[];this.textContent='';this._value=undefined;}
  append(x){this.children.push(x);x.parent=this;}
  replaceChildren(){this.children=[];}
  get value(){return this._value!==undefined?this._value:(this.tag==='select'&&this.children.length?this.children[0].value:'');}
  set value(v){this._value=v;}
  click(){}
}
for(const id of ['data','query','question','kind','panels','candidates','reviewer','download'])elements[id]=new Element(id==='query'?'select':'div');
elements.data.textContent=raw;let storage={},blob;
class TestBlob{constructor(parts){this.parts=parts;}text(){return Promise.resolve(this.parts.join(''));}}
const context=vm.createContext({document:{getElementById:id=>elements[id],createElement:tag=>new Element(tag)},
  localStorage:{getItem:k=>storage[k]||null,setItem:(k,v)=>storage[k]=v},Blob:TestBlob,
  URL:{createObjectURL:b=>{blob=b;return 'blob:local-test'},revokeObjectURL:()=>{}},setTimeout:fn=>fn()});
vm.runInContext(script,context);
assert.equal(elements.query.children.length,16);
for(const q of data.queries){elements.query.value=q.query_id;elements.query.onchange();
  assert.equal(elements.panels.children.length,3);assert.equal(elements.candidates.children.length,57);
  assert.equal(elements.question.textContent,q.query);}
const clinical=elements.candidates.children.find(c=>c.children.some(x=>x.tag==='select'));
assert(clinical.children.some(c=>c.tag==='p'&&['Flat-BGE','T2-Chunk','T2-Direct'].every(m=>c.textContent.includes(m))));
const choices=clinical.children.filter(x=>x.tag==='select'),note=clinical.children.find(x=>x.tag==='textarea');
choices[0].value='necessary';choices[1].value='incomplete';note.value='synthetic UI test only';choices[0].onchange();
assert.equal(Object.values(JSON.parse(Object.values(storage)[0]))[0].status,'necessary');
elements.reviewer.value='synthetic UI test only';elements.download.onclick();
blob.text().then(text=>{const rows=text.trim().split('\n').map(JSON.parse);assert.equal(rows.length,16);
  assert(rows.every(r=>r.human_verified===false&&r.gold_complete===false&&r.required_evidence_groups.length===0));
  assert(rows.some(r=>r.review_draft.some(d=>d.status==='necessary'&&d.context==='incomplete')));
  console.log('PASS: 16 query views, 3 methods, 57 source groups, editable draft and no automatic Gold promotion');
}).catch(e=>{console.error(e);process.exitCode=1;});
