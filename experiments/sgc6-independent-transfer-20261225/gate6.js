'use strict';
const fs=require('fs'),crypto=require('crypto'),perf=require('perf_hooks').performance;
const E6=require('./sgc6_engine.js'),E5=require('./sgc5_engine.js'),NE=require('./neural_engine.js');
const sha=b=>crypto.createHash('sha256').update(b).digest('hex');
const read=n=>fs.readFileSync(n),json=n=>JSON.parse(read(n)), ab=b=>b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);
const assert=(x,m)=>{if(!x)throw Error(m)};
const write=(n,o)=>{fs.writeFileSync(n+'.tmp',JSON.stringify(o,null,2)+'\n');fs.renameSync(n+'.tmp',n)};
function guard(){const a=Number(fs.readFileSync('/proc/meminfo','utf8').match(/MemAvailable:\s+(\d+)/)[1]);assert(a>2*1024*1024&&process.memoryUsage().rss<600*1024*1024,'resource guard')}
for(const a of json('assets.json').assets)assert(sha(read(a.name))===a.sha256,'asset '+a.name);
assert(crypto.createHash('sha1').update('blob '+read('neural_engine.js').length+'\0').update(read('neural_engine.js')).digest('hex')==='d628fcd93704dabb0a3832e174f77bcb29199809','tokenizer source');
for(const a of json('../asset-manifest.json').assets)assert(sha(read('../'+a.file))===a.sha256,'base asset '+a.file);
assert(sha(read('../frozen-cases.json'))==='60231eac44710ce0acd877fd425e8546812adf2eb3f8eb69efdc2ee8585af100','unchanged test');
const cases=json('../frozen-cases.json').filter(c=>c.split==='test');assert(cases.length===56,'cases');
const scoring=read('../gate.js').toString().split('function norm(s)')[1].split('function guard()')[0];
const {exactAnswer,looseAnswer,unknownReply}=new Function('function norm(s)'+scoring+'return {exactAnswer,looseAnswer,unknownReply};')();
const model6=new E6.Sgm6Model(ab(read('scagi_sgc6_countres_10m_q4.sgm6'))),modelN=new E6.Sgm6Model(ab(read('scagi_chat_10m_neural_q4.sgm6'))),m5=new E5.Sgc5SemanticModel(ab(read('../scagi_counts_v5_web.sgc4')),ab(read('../scagi_counts_v5_web.sgs5'))),tok=new NE.ScagiTokenizer(ab(read('../tok_r50k_4096.bin')));
assert(model6.hasGate&&!modelN.hasGate&&model6.V===modelN.V&&model6.L===modelN.L&&model6.D===modelN.D&&model6.maxSeq===modelN.maxSeq,'matched headers');
const source=read('sgc6_app.js').toString();
const soft=source.slice(source.indexOf('  function softmax('),source.indexOf('  // ---------- Online Episodic Memory Persistence'));
const raw=source.slice(source.indexOf('  function generateReply('),source.indexOf('  // ---------- Live Client-Side 4-Way Bit-Parity Self-Test'));
const patched=raw.replace('state.sgc5Model.prepareTurnV5(userText, state.prevUser, 32, 3.5, 8.0, state.usedTurns)','state.sgc5Model.prepareTurnV5(userText, state.prevUser, {topK:32,tau:3.5,betaSem:8,avoidTurns:state.usedTurns})').replace('mixAndExtractSparseTop16(res5.probs,','mixAndExtractSparseTop16(res5,');
assert(raw!==patched,'expected two compatibility adjustments');
const compile=(src,state,xray)=>new Function('state','performance','updateXray',soft+src+'\nreturn generateReply;')(state,perf,xray);
function one(c,arm,stock=false){
 guard();const ep=new E6.OnlineEpisodicCounts(tok);
 if(arm==='episode'){assert(c.prev_user,'episode only prior turn');ep.addFact(c.prev_user)}
 const state={tok,sgc5Model:m5,sgc6Model:model6,neuralOnlyModel:modelN,epCounts:ep,prevUser:c.prev_user,history:c.prev_user?[{u:c.prev_user,a:''}]:[],usedTurns:new Set()};
 let trace=null;const f=compile(stock?raw:patched,state,x=>trace=JSON.parse(x.log));
 const start=perf.now();const {reply,meta}=f(arm==='neural'?'sgc6_neural_only':'sgc6_countres',c.user);
 const strict=c.expected===null?unknownReply(reply):exactAnswer(reply,c.expected),loose=c.expected===null?unknownReply(reply):looseAnswer(reply,c.expected);
 return {group:c.group,variant:c.variant,family:c.family,arm,expected:c.expected,reply,strict,loose,unknown:unknownReply(reply),ms:perf.now()-start,trace};
}
const probe=cases[0],ts=m5.prepareTurnV5(probe.user,probe.prev_user,{topK:32,tau:3.5,betaSem:8}),p=m5.predictNext(ts,[],{alphaCond:.16,alphaGlob:.8,alphaUni:.04,gammaPpmi:1.15});
let failure=null;try{one(probe,'hybrid',true)}catch(e){failure={message:String(e),stack:e.stack.split('\n').slice(0,4)}}
assert(failure&&p instanceof Float32Array&&p.length===4096&&p.probs===undefined,'stock mismatch not reproduced');
write('stock-boundary.json',{source_sha:sha(read('sgc6_app.js')),stock_error:failure,return_type:p.constructor.name,return_size:p.length,probs_undefined:p.probs===undefined,scope:'Actual stock browser generator source extracted with in-memory state/no DOM, no symbolic routing called for this probe; two explicit local-only adapter corrections diagnostic, not released browser route.'});
const modes=[['neural',cases],['hybrid',cases],['episode',cases.filter(c=>c.prev_user)]];
const rows=[];
for(const [arm,cs] of modes){for(const c of cs){const r=one(c,arm,arm==='neural');rows.push(r);write('rows-local.json',rows);console.log(arm,c.group,c.variant,r.strict,r.trace.tokens_generated,Math.round(r.ms))}}
const ag={};for(const [arm,cs] of modes){const rr=rows.filter(x=>x.arm===arm),k=rr.filter(x=>x.expected!==null),u=rr.filter(x=>x.expected===null);ag[arm]={n:rr.length,known:k.length,known_exact:k.filter(x=>x.strict).length,known_loose:k.filter(x=>x.loose).length,unknown:u.length,unknown_abstain:u.filter(x=>x.strict).length,unknown_wrong:u.filter(x=>!x.strict).length,emitted_tokens:rr.reduce((a,x)=>a+x.trace.tokens_generated,0),elapsed_ms:rr.reduce((a,x)=>a+x.ms,0),variants:Object.fromEntries(['direct','paraphrase','changed','unknown'].map(v=>[v,{n:rr.filter(x=>x.variant===v).length,strict:rr.filter(x=>x.variant===v&&x.strict).length}])),paraphrase_pair_ok:0,changed_pair_ok:0};for(const g of new Set(rr.map(x=>x.group))){let a=rr.find(x=>x.group===g&&x.variant==='direct');ag[arm].paraphrase_pair_ok+=Number(a.strict&&rr.find(x=>x.group===g&&x.variant==='paraphrase').strict);ag[arm].changed_pair_ok+=Number(a.strict&&rr.find(x=>x.group===g&&x.variant==='changed').strict)}}
write('receipt.json',{scope:'Frozen independent synthetic panel; real SGC6 stock neural path and local compatibility-corrected hybrid (not stock browser), prior-only memory arm adds exact prior statement, no gold answers provided; prior assistant text absent in frozen data, represented blank in both arms. No symbolic route, no fitting.',frozen_sha:sha(read('../frozen-cases.json')),assets:json('assets.json'),model_headers:[modelN,model6].map(m=>({V:m.V,L:m.L,D:m.D,H:m.H,R:m.R,FF:m.FF,maxSeq:m.maxSeq,hasGate:m.hasGate})),stock_boundary:json('stock-boundary.json'),aggregate:ag,private_rows_sha:sha(read('rows-local.json')),rss:process.memoryUsage().rss});console.log(JSON.stringify(ag));
