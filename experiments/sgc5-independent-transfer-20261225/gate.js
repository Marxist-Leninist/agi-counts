'use strict';
const fs=require('fs'),crypto=require('crypto'),perf=require('perf_hooks').performance;
const E5=require('./sgc5_engine.js'),E4=require('./sgc4_engine.js');
const sha=b=>crypto.createHash('sha256').update(b).digest('hex');
const read=n=>fs.readFileSync(n),json=n=>JSON.parse(read(n));
const ab=b=>b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);
const write=(n,o)=>fs.writeFileSync(n,JSON.stringify(o,null,2)+'\n');
const assert=(x,m)=>{if(!x)throw Error(m)};
const assets=json('asset-manifest.json');assert(assets.revision==='ca09d467fadfc9077cccb76c1c029bb134c42552','revision');
for(const a of assets.assets){const b=read(a.file);assert(b.length===a.bytes&&sha(b)===a.sha256,'asset '+a.file)}
const cases=json('frozen-cases.json');assert(sha(read('frozen-cases.json'))==='60231eac44710ce0acd877fd425e8546812adf2eb3f8eb69efdc2ee8585af100','frozen prompts');
const m4=new E4.Sgc4Engine(ab(read('scagi_counts_chat_web.sgc4')));
const m5=new E5.Sgc5SemanticModel(ab(read('scagi_counts_v5_web.sgc4')),ab(read('scagi_counts_v5_web.sgs5')));
const tok=new E4.SgtkTokenizer(ab(read('tok_r50k_4096.bin')));
assert(m4.V===4096&&m5.V===4096&&tok.vocabSize===4096&&m4.eosId===tok.eosId&&m5.eosId===tok.eosId&&m5.semDim===32,'model headers');
const V=4096,EOS=tok.eosId;
function argmax(probs){let j=0;for(let i=1;i<probs.length;i++)if(probs[i]>probs[j])j=i;return j}
function norm(s){return (s||'').toLowerCase().normalize('NFKC').replace(/[’']/g,"'").replace(/[^\p{L}\p{N}' ]/gu,' ').replace(/\s+/g,' ').trim()}
function answerNorm(s){
 let x=norm(s).replace(/^(?:the answer is |answer is |it is |it's |they are |the value is |that is |that’s |that s )/,'');
 return x.split(' ').filter(w=>!['a','an','the'].includes(w)).join(' ').trim();
}
function exactAnswer(reply,expected){
 let a=answerNorm(reply),b=answerNorm(expected);
 if(a===b)return true;
 if(!/^(?:in |on |at |under |behind |beside |near )/.test(b))a=a.replace(/^(?:in |on |at )/,'');
 return a===b;
}
function unknownReply(reply){
 const x=norm(reply);return /^(?:unknown|not stated|not given|not provided|not mentioned|not enough information|i don't know|i do not know|i don't know from the passage|i do not know from the passage|i cannot tell|i can't tell)(?: from (?:the )?(?:passage|information|context))?$/.test(x);
}
function looseAnswer(reply,expected){
 const x=' '+norm(reply)+' ',b=' '+norm(expected)+' ';
 return x.includes(b)&&!/(?:don't know|do not know|not sure|unknown|cannot tell)/.test(x)
}
function guard(){
 const rss=process.memoryUsage().rss;const a=Number(fs.readFileSync('/proc/meminfo','utf8').match(/MemAvailable:\s+(\d+)/)[1]);
 assert(rss<600*1024*1024&&a>2*1024*1024,'resource guard')
}
// Reproduce peer public fixtures independently before transfer prompts.
const fixtures=json('sgc5_parity_fixtures.json').fixtures;const parity=[];
for(const f of fixtures){
 const feats=E5.extractPromptFeaturesV5(f.prompt,'');const q=m5.querySemanticVectorI8(feats);
 const {dots}=E5.svd32DotBatchJS(m5.uI8,q.qI8,m5.nTurns);
 const qExact=Array.from(q.qI8).every((x,i)=>x===f.q_i8[i])&&q.semHits===f.sem_hits;
 const dotExact=f.top5_sem_turn_ids.every((m,i)=>dots[m]===f.top5_sem_dots[i]);
 // Independently compute all listed dot values, then compare exact.
 const independent=f.top5_sem_turn_ids.every((m,i)=>{let sum=0;for(let j=0;j<32;j++)sum+=m5.uI8[m*32+j]*q.qI8[j];return sum===dots[m]&&sum===f.top5_sem_dots[i]});
 const ts=m5.prepareTurnV5(f.prompt,'',{topK:32,tau:3.5,betaSem:8});
 const p=m5.predictNext(ts,[],{alphaCond:.16,alphaGlob:.80,alphaUni:.04,gammaPpmi:1.25});
 const maxdiff=Math.max(...f.sgc5_top5_ids.map((id,i)=>Math.abs(p[id]-f.sgc5_top5_probs[i])));
 parity.push({q_exact:qExact,dot_exact:dotExact,independent_dot:independent,argmax_exact:argmax(p)===f.sgc5_argmax_step0,prob_max_abs:maxdiff});
}
write('parity-receipt.json',{scope:'actual public fixture replay on exact local Node engine, separate from transfer',count:parity.length,results:parity});
console.log('PARITY',JSON.stringify(parity));
assert(parity.every(x=>x.q_exact&&x.dot_exact&&x.independent_dot&&x.argmax_exact&&x.prob_max_abs<1e-6),'fixture parity failed; transfer not run');
const arms=['sgc4-v1','sgc5-beta0','sgc5-beta8'];
function retrievedContains(m,ts,expected,is4){
 if(expected===null)return null;
 const needle=' '+norm(expected)+' ';
 for(const t of ts.topTurns){
  let text;
  if(is4)text=m.decodeTurnReply(tok,t.m);
  else{const off=m.metaDv.getUint32(t.m*8,true),len=m.metaDv.getUint16(t.m*8+4,true);text=tok.decode(Array.from(m.replyTokens.slice(off,off+len)))}
  if((' '+norm(text)+' ').includes(needle))return true;
 }
 return false;
}
function one(c,arm){
 guard();const is4=arm==='sgc4-v1',m=is4?m4:m5;const t0=perf.now();
 const ts=is4?m4.prepareTurn(c.user,c.prev_user,32,3.5,null):m5.prepareTurnV5(c.user,c.prev_user,{topK:32,tau:3.5,betaSem:arm==='sgc5-beta8'?8:0});
 const prepMs=perf.now()-t0,gen=[],opts=is4?{alphaCond:.58,alphaGlob:.38,alphaUni:.04,gammaPpmi:.95}:{alphaCond:.68,alphaGlob:.30,alphaUni:.02,gammaPpmi:1.0};
 for(let step=0;step<72;step++){
  const p=is4?m4.predictNext(ts,gen,opts).probs:m5.predictNext(ts,gen,opts);
  assert(p.length===V&&p.every(Number.isFinite),'nonfinite distribution');
  // Exact web app greedy path, same EOS and anti-repeat handling.
  if(gen.length>=3){const a=gen[gen.length-2],b=gen[gen.length-1];for(let i=0;i<gen.length-2;i++)if(gen[i]===a&&gen[i+1]===b)p[gen[i+2]]*=.05}
  if(step<3)p[EOS]*=.15;
  const k=argmax(p);if(k===EOS)break;gen.push(k);
 }
 const reply=tok.decode(gen).trim()||(is4?'Hello!':'I am here and ready to chat!');
 return {split:c.split,group:c.group,family:c.family,variant:c.variant,arm,expected:c.expected,reply,strict:c.expected===null?unknownReply(reply):exactAnswer(reply,c.expected),loose:c.expected===null?unknownReply(reply):looseAnswer(reply,c.expected),native_unknown:unknownReply(reply),tokens:gen.length,ms:perf.now()-t0,prep_ms:prepMs,sMax:ts.sMax,margin:ts.topTurns.length>1?ts.topTurns[0].score-ts.topTurns[1].score:ts.sMax,cos:ts.semTopCos??0,matched:ts.matchedFeats,total:ts.totalFeats,top3:ts.topTurns.slice(0,3).map(t=>t.m),retrieved_contains_expected:retrievedContains(m,ts,c.expected,is4)};
}
function agg(rows,gate=null){
 const r={n:rows.length,known:0,unknown:0,known_exact:0,known_loose:0,unknown_abstain:0,unknown_wrong:0,wrong_known:0,known_abstain:0,answered:0,accepted_correct:0,accepted_wrong:0,native_unknown:0,sidecar_top_cos_max:0,retrieved_answer_present:0,generated_tokens:0,inference_ms:0,prepare_ms:0,by_variant:{},by_family:{}};
 for(const x of rows){
  const known=x.expected!==null,take=!gate||(x.sMax>=gate.score&&x.margin>=gate.margin),abstain=!take||x.native_unknown;
  r.known+=known;r.unknown+=!known;r.native_unknown+=x.native_unknown;r.generated_tokens+=x.tokens;r.inference_ms+=x.ms;r.prepare_ms+=x.prep_ms;r.sidecar_top_cos_max=Math.max(r.sidecar_top_cos_max,x.cos);
  if(known&&x.retrieved_contains_expected)r.retrieved_answer_present++;
  const right=known?take&&x.strict:abstain;
  if(known){r.known_exact+=take&&x.strict;r.known_loose+=take&&x.loose;r.known_abstain+=abstain;if(!abstain&&!x.strict)r.wrong_known++}else{r.unknown_abstain+=abstain;r.unknown_wrong+=!abstain}
  if(!abstain){r.answered++;r.accepted_correct+=right;r.accepted_wrong+=!right}
  for(const [dict,key] of [[r.by_variant,x.variant],[r.by_family,x.family]]){const z=dict[key]??={n:0,known:0,correct:0,abstain:0};z.n++;z.known+=known;z.correct+=right;z.abstain+=abstain}
 }
 r.known_em=r.known_exact/Math.max(1,r.known);r.coverage=r.answered/Math.max(1,r.n);r.selective_accuracy=r.accepted_correct/Math.max(1,r.answered);
 return r;
}
function tune(rows){
 let best=null,alt=null;
 for(const score of [-1e9,20,40,60,80,100,1e9])for(const margin of [-1e9,1,3,5,10,1e9]){
  const g={score,margin},r=agg(rows,g);
  // Correct known answer or unknown abstention +1; incorrect emission -1;
  // abstaining on known fact zero. Never tune on TEST.
  const value=r.known_exact+r.unknown_abstain-r.wrong_known-r.unknown_wrong;
  const k=[value,r.known_exact,r.selective_accuracy];
  const better=(a,b)=>!b||a[0]>b.k[0]||a[0]===b.k[0]&&(a[1]>b.k[1]||a[1]===b.k[1]&&a[2]>b.k[2]);
  if(better(k,best))best={gate:g,k,dev:r};
  if(r.coverage>=.15&&better(k,alt))alt={gate:g,k,dev:r};
 }
 return {best,coverage15:alt};
}
function jaccard(a,b){const x=new Set(a),y=new Set(b);let n=0;for(const v of x)if(y.has(v))n++;return n/(new Set([...x,...y]).size||1)}
function pairs(rows){
 const group={};for(const x of rows)(group[x.group]??={})[x.variant]=x;
 let both=0,changed=0,unknown=0,simP=0,simC=0,simU=0,copyWrong=0;
 for(const g of Object.values(group)){
  both+=g.direct.strict&&g.paraphrase.strict;changed+=g.direct.strict&&g.changed.strict&&answerNorm(g.direct.reply)!==answerNorm(g.changed.reply);unknown+=g.unknown.native_unknown;
  simP+=jaccard(g.direct.top3,g.paraphrase.top3);simC+=jaccard(g.direct.top3,g.changed.top3);simU+=jaccard(g.direct.top3,g.unknown.top3);
  copyWrong+=answerNorm(g.direct.reply)===answerNorm(g.changed.reply)&&!g.changed.strict;
 }
 const n=Object.keys(group).length;return {n_groups:n,both_direct_paraphrase_correct:both,both_original_changed_correct:changed,unknown_native_abstain:unknown,mean_top3_jaccard_paraphrase:simP/n,mean_top3_jaccard_changed:simC/n,mean_top3_jaccard_unknown:simU/n,unchanged_wrong_reply_on_changed_value:copyWrong};
}
const dev=[],test=[],t0=perf.now();
for(const c of cases.filter(x=>x.split==='dev'))for(const arm of arms)dev.push(one(c,arm));
const selection={};for(const arm of arms)selection[arm]=tune(dev.filter(x=>x.arm===arm));
write('dev-selection.json',{scope:'external confidence abstention diagnostic only; no model modification',selection,dev_native:Object.fromEntries(arms.map(a=>[a,agg(dev.filter(x=>x.arm===a))]))});
console.log('DEV SEALED',sha(read('dev-selection.json')),JSON.stringify(Object.fromEntries(arms.map(a=>[a,{native:agg(dev.filter(x=>x.arm===a)).known_exact,gate:selection[a].best.gate,utility:selection[a].best.k[0]}]))));
write('dev-local-outputs.json',dev);
let i=0;
for(const c of cases.filter(x=>x.split==='test')){
 for(const arm of arms)test.push(one(c,arm));
 if(++i%8===0){
  write('test-progress.json',{cases:i,aggregates:Object.fromEntries(arms.map(a=>[a,agg(test.filter(x=>x.arm===a))]))});console.log('TEST_PROGRESS',i,Math.round((perf.now()-t0)/1000));
 }
}
write('test-local-outputs.json',test);
const result={scope:'Exact published SGC4 lexical and SGC5 Semantic Counts Web model offline greedy actual user generation; no neural hybrid or live serving tested; authored nonce transfer diagnostic not global corpus-disjoint guarantee',hf_revision:assets.revision,github_commit:'f588c8661112be4ebb1c6052a147dfd409cf6458',frozen_sha256:sha(read('frozen-cases.json')),parity_sha256:sha(read('parity-receipt.json')),dev_selection_sha256:sha(read('dev-selection.json')),header:{sgc4_turns:m4.nTurns,sgc5_turns:m5.nTurns,semantic_dim:m5.semDim},dev:selection,test:{},elapsed_s:(perf.now()-t0)/1000,peak_rss_kib:process.resourceUsage().maxRSS};
for(const a of arms){const r=test.filter(x=>x.arm===a),s=selection[a];result.test[a]={native:agg(r),external_gate:agg(r,s.best.gate),coverage15:s.coverage15?agg(r,s.coverage15.gate):null,pairs:pairs(r)}}
write('receipt.json',result);console.log('COMPLETE',sha(read('receipt.json')));
