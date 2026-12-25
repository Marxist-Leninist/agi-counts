'use strict';
const fs=require('fs'),crypto=require('crypto'),perf=require('perf_hooks').performance,E6=require('../sgc6_engine.js'),E5=require('../sgc5_engine.js'),NE=require('../neural_engine.js'),R5=require('./sgc5_reasoner.js'),R6=require('./sgc6_reasoner_ext.js');
const read=n=>fs.readFileSync(n),sha=b=>crypto.createHash('sha256').update(b).digest('hex'),ab=b=>b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),assert=(x,m)=>{if(!x)throw Error(m)};
const a=JSON.parse(read('adapter-receipt.json')),b=read('adapter-private.f32');assert(a.selected_scale>0&&sha(b)===a.private_weights_sha&&b.length===(288*32+64+33*4096)*4,'candidate selected/weights');
const f=new Float32Array(ab(b)),proj=f.subarray(0,288*32),mu=f.subarray(288*32,288*32+32),std=f.subarray(288*32+32,288*32+64),W=f.subarray(288*32+64);
function delta(h){
 let ss=0;for(let i=0;i<288;i++)ss+=h[i]*h[i];const inv=1/Math.max(1e-9,Math.sqrt(ss)),x=new Float32Array(33);
 for(let j=0;j<32;j++){let q=0;for(let i=0;i<288;i++)q+=h[i]*inv*proj[i*32+j];x[j]=Math.max(-4,Math.min(4,(q-mu[j])/std[j]));}x[32]=1;
 const z=new Float64Array(4096);for(let j=0;j<33;j++)for(let k=0;k<4096;k++)z[k]+=x[j]*W[j*4096+k];
 const out=new Float32Array(4096);for(let k=0;k<4096;k++){out[k]=a.selected_scale*2*Math.tanh(z[k]/2);assert(Number.isFinite(out[k])&&Math.abs(out[k])<=a.selected_scale*2+1e-6,'bounded delta')};return out;
}
let maxdiff=0;const fixtures=JSON.parse(read('adapter-parity-local.json'));for(const x of fixtures){const h=read(x.hidden_file);assert(sha(h)===x.hidden_sha,'actual captured hidden');const v=delta(new Float32Array(ab(h)).subarray(0,288));for(let i=0;i<v.length;i++)maxdiff=Math.max(maxdiff,Math.abs(v[i]-x.delta[i]))}
assert(fixtures.length===16&&maxdiff<1e-4,'reference parity '+maxdiff);
for(const x of JSON.parse(read('../assets.json')).assets)assert(sha(read('../'+x.name))===x.sha256,'asset '+x.name);
for(const x of JSON.parse(read('../../asset-manifest.json')).assets)assert(sha(read('../../'+x.file))===x.sha256,'base '+x.file);
assert(sha(read('frozen.json'))==='5bcb483217c7ac7d3f22a1a4f9421276ae34aadf33d445d5bed28a01632d6e95','frozen');
const app=read('../compatibility/sgc6_app.js').toString();assert(sha(Buffer.from(app))==='22d8ec1771666318a22a3856b5f198786ba7a46bfca46ddebff765d1a0204457','current released source');
const model=new E6.Sgm6Model(ab(read('../scagi_sgc6_countres_10m_q4.sgm6'))),m5=new E5.Sgc5SemanticModel(ab(read('../../scagi_counts_v5_web.sgc4')),ab(read('../../scagi_counts_v5_web.sgs5'))),tok=new NE.ScagiTokenizer(ab(read('../../tok_r50k_4096.bin')));
const soft=app.slice(app.indexOf('  function softmax('),app.indexOf('  // ---------- Online Episodic Memory Persistence')),raw=app.slice(app.indexOf('  function generateReply('),app.indexOf('  // ---------- Live Client-Side 4-Way Bit-Parity Self-Test'));
const orig=model.step;let applied=0;model.step=function(t,s,use){const o=orig.call(this,t,s,use);if(use&&s){const z=delta(this.hFinal);for(let i=0;i<4096;i++)o.logits[i]+=z[i];applied++;}return o};
function guard(){const a=Number(fs.readFileSync('/proc/meminfo','utf8').match(/MemAvailable:\s+(\d+)/)[1]);assert(a>2*1024*1024&&process.memoryUsage().rss<600*1024*1024,'resource guard')}
const tokEncode=tok.encode,tokDecode=tok.decode;let promptIds=null,lastDecoded=null,lastIds=null;
tok.encode=function(text){const ids=tokEncode.call(this,text);if(text.startsWith('User: ')&&text.endsWith('ScAGI:'))promptIds=Array.from(ids);return ids};
tok.decode=function(ids){const out=tokDecode.call(this,ids);lastDecoded=out;lastIds=Array.from(ids);return out};
const rows=[];for(const c of JSON.parse(read('frozen.json')).cases){
 guard();promptIds=null;lastDecoded=null;lastIds=null;const state={tok,sgc5Model:m5,sgc6Model:model,epCounts:new E6.OnlineEpisodicCounts(tok),prevUser:'',history:[],usedTurns:new Set()};
 let trace=null,route=null;const f=new Function('state','performance','updateXray','ScagiSgc5Reasoner','ScagiSgc6ReasonerExt',soft+raw+'\nreturn generateReply;')(state,perf,x=>{route=x.route;trace=JSON.parse(x.log)},R5,R6);applied=0;const start=perf.now();const {reply,meta}=f('sgc6_countres',c.prompt);
 if(trace.mode==='sgc6_countres')assert(applied>=trace.tokens_generated&&applied<=trace.tokens_generated+1,'applied token steps');else assert(applied===0,'symbolic route untouched');
 const retained=promptIds?promptIds.slice(-180):null,rt=retained?tokDecode.call(tok,retained):null,pt=promptIds?tokDecode.call(tok,promptIds):null;
 const maxNew=retained?Math.min(84,model.maxSeq-retained.length-1):null;
 const rawTelemetry=retained?{original_prompt_tokens:promptIds.length,retained_prompt_tokens:retained.length,full_question_retained:rt.includes(c.prompt),context_inserted:pt.includes('\nContext: '),full_context_retained:pt.includes('\nContext: ')?rt.includes(pt.split('\nContext: ')[1].split('\nScAGI:')[0]):null,generated_ids:lastIds,raw_decoded_chars:lastDecoded.length,raw_trimmed_empty:!lastDecoded.trim(),ui_fallback:!lastDecoded.trim(),stop_reason:lastIds.length<maxNew?'EOS':'max_new',max_new:maxNew}:null;
 if(rawTelemetry)assert(lastIds.length===trace.tokens_generated,'raw generated token count');
 rows.push({rawTelemetry,id:c.id,split:c.split,category:c.category,unknown:c.expected_unknown,arm:'candidate',reply,meta,route,trace,applied_steps:applied,ms:perf.now()-start});
 fs.writeFileSync('candidate-local.json.tmp',JSON.stringify(rows,null,2)+'\n');fs.renameSync('candidate-local.json.tmp','candidate-local.json');console.log(c.id,c.split,route,applied,Math.round(perf.now()-start));
}
fs.writeFileSync('candidate-receipt.json',JSON.stringify({scope:'Actual same app generator and exact Q4 weights, selected bounded learned residual output matrix only at native CountRes decode steps; no symbolic/safety routing modifications, no refusal-word suppression, fresh sessions. Python/JS reference 16 actual captured hidden inputs 65536 outputs, max abs diff below1e-4. No TEST fitting. Added observation-only raw generation and prompt retention telemetry after source-DEV gate; no decoding changes.',frozen_sha:sha(read('frozen.json')),adapter_receipt_sha:sha(read('adapter-receipt.json')),weights_sha:a.private_weights_sha,parity_reference_sha:sha(read('adapter-parity-local.json')),max_abs_diff:maxdiff,rows:rows.length,audit_sha:sha(read('candidate-local.json')),rss:process.memoryUsage().rss},null,2)+'\n');console.log('complete',sha(read('candidate-receipt.json')));
