// 实际HTML的DOM交互检查；不启动浏览器服务/网络，不产生真实人工标注。
const fs=require('fs'),assert=require('assert'),{JSDOM,VirtualConsole}=require('jsdom');
(async()=>{
 const errors=[],vc=new VirtualConsole();vc.on('jsdomError',e=>errors.push(e.message));let blob;
 const dom=new JSDOM(fs.readFileSync(process.argv[2],'utf8'),{url:'https://local-review.invalid/',runScripts:'dangerously',virtualConsole:vc,
  beforeParse(w){w.structuredClone=x=>JSON.parse(JSON.stringify(x));w.Blob=class{constructor(parts){this.parts=parts}async text(){return this.parts.join('')}};w.URL.createObjectURL=b=>{blob=b;return 'blob:test'};w.URL.revokeObjectURL=()=>{};w.HTMLAnchorElement.prototype.click=function(){}}});
 const w=dom.window,d=w.document,find=(selector,text)=>[...d.querySelectorAll(selector)].find(x=>x.textContent.includes(text));
 assert.equal(errors.length,0,errors.join('\n'));assert.equal(d.querySelector('#questionPicker').options.length,15);
 assert(!d.querySelector('#page').textContent.includes('publisher_explanation'),'reference must start hidden');
 d.querySelector('#annotator').value='synthetic_dom_test';
 const relevance=find('label','相关性').querySelector('select');relevance.value='partial';relevance.onchange();
 const note=find('label','审核意见；').querySelector('textarea');note.value='Synthetic DOM test only; no clinical opinion.';note.onchange();
 const reviewed=find('label','我已检查本条证据').querySelector('input');reviewed.checked=true;reviewed.onchange();
 const reveal=find('button','显示参考答案');assert(reveal.disabled);const initial=find('label','我已完成第一轮原文审核').querySelector('input');initial.checked=true;initial.onchange();assert(!reveal.disabled);reveal.onclick();
 assert(d.querySelector('#page').textContent.includes('publisher_explanation'),'reference should reveal only after the action');
 const status=find('label','本题审核状态').querySelector('select');status.value='submitted';status.onchange();
 d.querySelector('#export').onclick();assert(blob,'download must create a persistent export');let text=await blob.text(),rows=text.trim().split('\n').map(x=>JSON.parse(x));
 assert.equal(rows.length,15);assert(rows.every(r=>r.human_verified===false));assert.equal(rows[0].annotator,'synthetic_dom_test');
 assert.equal(rows[0].status,'submitted');assert(rows[0].initial_review_completed_at);assert(rows[0].reference_revealed_at);
 assert(Object.values(rows[0].evidence_reviews).some(r=>r.review_status==='reviewed'&&r.relevance==='partial'));
 await d.querySelector('#import').onchange({target:{files:[{text:async()=>text}]}});assert.equal(errors.length,0,errors.join('\n'));
 d.querySelector('#export').onclick();const again=await blob.text();assert.deepStrictEqual(again.trim().split('\n').map(x=>JSON.parse(x)),rows);
 fs.writeFileSync(process.argv[3],again);dom.window.close();console.log('PASS: hidden reference, edit, explicit review, JSONL export and import round trip');
})().catch(e=>{console.error(e);process.exit(1)});
