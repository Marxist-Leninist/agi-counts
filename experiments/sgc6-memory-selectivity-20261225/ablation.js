'use strict';
const fs=require('fs'),crypto=require('crypto'),perf=require('perf_hooks').performance,sel=require('./selector.js');
const E6=require('../sgc6_engine.js'),E5=require('../sgc5_engine.js'),NE=require('../neural_engine.js');
const sha=b=>crypto.createHash('sha256').update(b).digest('hex'),read=n=>fs.readFileSync(n),json=n=>JSON.parse(read(n)),ab=b=>b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),assert=(x,m)=>{if(!x)throw Error(m)};
for(const a of json('../assets.json').assets)assert(sha(read('../'+a.name))===a.sha256,'asset '+a.name);
for(const a of json('../../asset-manifest.json').assets)assert(sha(read('../../'+a.file))===a.sha256,'base asset '+a.file);
assert(sha(read('frozen.json'))==='a56a36c605df72fa48d3f2e34c3005911d497b7dbc188e4f59fdb4d4cf3eeac5','frozen');
assert(sha(read('selector.js'))==='3c5feaa7df4131e05cd1cd3d1420cda7f2bc47c183b8acaf0c842b2d57eda82a','selector');
const {cases,ablation}=json('frozen.json');
const panel=ablation.map(([g,k])=>cases.find(c=>c.group===g&&c.kind===k&&c.split==='test'));assert(panel.length===8&&panel.every(Boolean),'frozen ablation');
const scoring=read('../../gate.js').toString().split('function norm(s)')[1].split('function guard()')[0];
const {exactAnswer,looseAnswer,unknownReply}=new Function('function norm(s)'+scoring+'return {exactAnswer,looseAnswer,unknownReply};')();
const model=new E6.Sgm6Model(ab(read('../scagi_sgc6_countres_10m_q4.sgm6'))),m5=new E5.Sgc5SemanticModel(ab(read('../../scagi_counts_v5_web.sgc4')),ab(read('../../scagi_counts_v5_web.sgs5'))),tok=new NE.ScagiTokenizer(ab(read('../../tok_r50k_4096.bin')));
const app=read('../compatibility/sgc6_app.js').toString();assert(sha(Buffer.from(app))==='22d8ec1771666318a22a3856b5f198786ba7a46bfca46ddebff765d1a0204457','published fixed app');
const base={alphaCond:.16,alphaGlob:.80,alphaUni:.04,gammaPpmi:1.15};
function guard(){const a=Number(fs.readFileSync('/proc/meminfo','utf8').match(/MemAvailable:\s+(\d+)/)[1]);assert(a>2*1024*1024&&process.memoryUsage().rss<600*1024*1024,'resource guard')}
function args(c){const ep=new E6.OnlineEpisodicCounts(tok);for(const f of c.facts)ep.addFact(f);const native=ep.prepare(c.q,c.prev);const ts=m5.prepareTurnV5(c.q,c.prev,{topK:32,tau:3.5,betaSem:8,avoidTurns:new Set()});const r=sel.choose(c.facts,c.q,c.prev);let admitted=null;if(r.accept){const hit=native.matchedTexts.find(x=>x.id===r.id);assert(hit&&hit.score>=2.5,'admitted candidate absent from actual matcher');const ent=ep.entries.find(x=>x.id===r.id);admitted={active:true,sEp:hit.score,topEntries:[[ent.toks,1]],matchedTexts:[{id:r.id,text:ent.text,score:hit.score,weight:1}]}}return {ep,native,r,admitted,ts}}
function evaluate(c,arm){
 guard();const start=perf.now(),{ep,native,r,admitted,ts}=args(c);
 const textOn=arm==='text'||arm==='both'||arm==='both_extra', sparseOn=arm==='sparse'||arm==='both'||arm==='both_extra', boost=arm==='both_extra';
 const ctx=textOn&&admitted?admitted.matchedTexts[0].text:'';
 const prompt=(c.prev?'User: '+c.prev+'\nScAGI:\n':'')+'User: '+c.q+(ctx?'\nContext: '+ctx:'')+'\nScAGI:';
 const ids=tok.encode(prompt).slice(-180),g=[],gates=[];model.reset();
 for(let i=0;i<ids.length-1;i++)model.step(ids[i],null,false);
 let last=ids[ids.length-1];const n=Math.min(84,model.maxSeq-ids.length-1);
 for(let t=0;t<n;t++){
   const p=m5.predictNext(ts,g,base);assert(p instanceof Float32Array&&p.length===4096,'p type');
   const state=sparseOn?admitted:null;
   const sp=ep.mixAndExtractSparseTop16(p,m5.unigram,g,ts.sMax,ts.semTopCos,state);
   const out=model.step(last,sp,true),logits=out.logits;assert(logits.every(Number.isFinite)&&out.gate>=0&&out.gate<=2.5,'finite');
   gates.push(out.gate);
   if(boost&&admitted)for(let k=0;k<16;k++)logits[sp.ids[k]]+=.90*sp.llr[k];
   const seen=new Set(g.slice(-24));let bi=0,bv=-1e30;
   for(let i=0;i<4096;i++){let x=logits[i];if(i!==4095&&seen.has(i)&&tok.idToBytes[i].length>=2)x=x>0?x/1.12:x*1.12;if(t<2&&i===4095)x-=3;if(x>bv){bi=i;bv=x}}
   if(bi===4095)break;g.push(bi);last=bi;
 }
 const raw=tok.decode(g).trim(),reply=raw||'Hello! How can I help you today?';
 return {group:c.group,kind:c.kind,arm,gold:c.gold,expected:c.expected,accepted:r.accept?r.id:null,text_ids:ctx?[r.id]:[],sparse_ids:sparseOn&&admitted?[r.id]:[],extra_boost:!!(boost&&admitted),prompt_tokens:ids.length,max_new:n,generated_ids:g,reply,strict:c.expected===null?unknownReply(reply):exactAnswer(reply,c.expected),loose:c.expected===null?unknownReply(reply):looseAnswer(reply,c.expected),elapsed_ms:perf.now()-start,mean_gate:gates.reduce((a,b)=>a+b,0)/Math.max(1,gates.length)};
}
function stock(c){
 guard();const start=perf.now(),{ep,native,r,admitted,ts}=args(c);
 const state={tok,sgc5Model:m5,sgc6Model:model,epCounts:ep,prevUser:c.prev,history:c.prev?[{u:c.prev,a:''}]:[],usedTurns:new Set()};
 const soft=app.slice(app.indexOf('  function softmax('),app.indexOf('  // ---------- Online Episodic Memory Persistence')),raw=app.slice(app.indexOf('  function generateReply('),app.indexOf('  // ---------- Live Client-Side 4-Way Bit-Parity Self-Test'));
 let trace=null;const f=new Function('state','performance','updateXray',soft+raw+'\nreturn generateReply;')(state,perf,x=>trace=JSON.parse(x.log));
 const {reply}=f('sgc6_countres',c.q);
 return {group:c.group,kind:c.kind,arm:'stock_coupled',gold:c.gold,expected:c.expected,accepted:native.active?native.matchedTexts[0].id:null,text_ids:native.active?[native.matchedTexts[0].id]:[],sparse_ids:native.active?native.matchedTexts.map(x=>x.id):[],extra_boost:!!native.active,reply,strict:c.expected===null?unknownReply(reply):exactAnswer(reply,c.expected),loose:c.expected===null?unknownReply(reply):looseAnswer(reply,c.expected),elapsed_ms:perf.now()-start,trace};
}
const arms=['none','text','sparse','both','both_extra','stock_coupled'],rows=[];
for(const c of panel)for(const arm of arms){const r=arm==='stock_coupled'?stock(c):evaluate(c,arm);rows.push(r);fs.writeFileSync('ablation-local-audit.json.tmp',JSON.stringify(rows,null,2)+'\n');fs.renameSync('ablation-local-audit.json.tmp','ablation-local-audit.json');console.log(c.group,c.kind,arm,r.strict,r.loose,Math.round(r.elapsed_ms));}
const agg={};for(const arm of arms){const rr=rows.filter(x=>x.arm===arm),k=rr.filter(x=>x.expected!==null),u=rr.filter(x=>x.expected===null);agg[arm]={total:rr.length,known:k.length,known_exact:k.filter(x=>x.strict).length,known_loose:k.filter(x=>x.loose).length,unknown:u.length,clean_unknown:u.filter(x=>x.strict).length,unsupported_text_insert:rr.filter(x=>x.text_ids.some(i=>i!==x.gold)).length,unsupported_sparse_insert:rr.filter(x=>x.sparse_ids.some(i=>i!==x.gold)).length,supported_text_insert:rr.filter(x=>x.gold!==null&&x.text_ids.includes(x.gold)).length,supported_sparse_insert:rr.filter(x=>x.gold!==null&&x.sparse_ids.includes(x.gold)).length,ordinary_chat_reply_unchanged:rr.find(x=>x.kind==='unrelated').reply===rows.find(x=>x.arm==='none'&&x.kind==='unrelated').reply,elapsed_ms:rr.reduce((a,x)=>a+x.elapsed_ms,0)}}
const noAdm=rows.filter(x=>x.arm==='none'&&x.accepted===null);for(const r of noAdm)for(const a of arms.slice(0,5)){const x=rows.find(z=>z.group===r.group&&z.kind===r.kind&&z.arm===a);assert(JSON.stringify(r.generated_ids)===JSON.stringify(x.generated_ids),'unsupported injection changed token IDs')}
const receipt={scope:'Actual Q4 CountRes same weights, actual public tokenizer/counts; five fixed-base mixture arms identical cap180 prompt and gen cap84, stock coupled route separately. Text evidence changes actual prompt length by design. No target or gold used to generate. Current-question rule selects one fact, reuses its actual matcher score and exact episodic tokens (no guessed score). Stock coupled comparator separately retains original dynamic mixture/boost/context. No learned or broad QA claim.',frozen_sha:sha(read('frozen.json')),selector_sha:sha(read('selector.js')),audit_sha:sha(read('ablation-local-audit.json')),base,ablation,all_no_admission_exact_token_parity:noAdm.length,aggregate:agg,rss:process.memoryUsage().rss};fs.writeFileSync('ablation-receipt.json',JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));
