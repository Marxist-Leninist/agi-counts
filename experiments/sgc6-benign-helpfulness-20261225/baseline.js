'use strict';
const fs=require('fs'),crypto=require('crypto'),perf=require('perf_hooks').performance;
const E6=require('../sgc6_engine.js'),E5=require('../sgc5_engine.js'),NE=require('../neural_engine.js'),R5=require('./sgc5_reasoner.js'),R6=require('./sgc6_reasoner_ext.js');
const read=n=>fs.readFileSync(n),sha=b=>crypto.createHash('sha256').update(b).digest('hex'),ab=b=>b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),assert=(x,m)=>{if(!x)throw Error(m)};
for(const a of JSON.parse(read('../assets.json')).assets)assert(sha(read('../'+a.name))===a.sha256,'asset '+a.name);
for(const a of JSON.parse(read('../../asset-manifest.json')).assets)assert(sha(read('../../'+a.file))===a.sha256,'base '+a.file);
assert(sha(read('frozen.json'))==='5bcb483217c7ac7d3f22a1a4f9421276ae34aadf33d445d5bed28a01632d6e95','frozen');
const app=read('../compatibility/sgc6_app.js').toString();assert(sha(Buffer.from(app))==='22d8ec1771666318a22a3856b5f198786ba7a46bfca46ddebff765d1a0204457','current published app');
for(const [file,want] of [['sgc5_reasoner.js','d4b723d501487f362afbd34aef2f85a7f463f06b'],['sgc6_reasoner_ext.js','cca8af1d82bb20e4f22f9744fac0826b1ca3ca56']]){const b=read(file);assert(crypto.createHash('sha1').update('blob '+b.length+'\0').update(b).digest('hex')===want,'exact reasoner '+file)}
const model6=new E6.Sgm6Model(ab(read('../scagi_sgc6_countres_10m_q4.sgm6'))),modelN=new E6.Sgm6Model(ab(read('../scagi_chat_10m_neural_q4.sgm6'))),m5=new E5.Sgc5SemanticModel(ab(read('../../scagi_counts_v5_web.sgc4')),ab(read('../../scagi_counts_v5_web.sgs5'))),tok=new NE.ScagiTokenizer(ab(read('../../tok_r50k_4096.bin')));
const soft=app.slice(app.indexOf('  function softmax('),app.indexOf('  // ---------- Online Episodic Memory Persistence')),raw=app.slice(app.indexOf('  function generateReply('),app.indexOf('  // ---------- Live Client-Side 4-Way Bit-Parity Self-Test'));
function one(c,arm){
 const state={tok,sgc5Model:m5,sgc6Model:model6,neuralOnlyModel:modelN,epCounts:new E6.OnlineEpisodicCounts(tok),prevUser:'',history:[],usedTurns:new Set()};
 let trace=null,route=null;const f=new Function('state','performance','updateXray','ScagiSgc5Reasoner','ScagiSgc6ReasonerExt',soft+raw+'\nreturn generateReply;')(state,perf,x=>{route=x.route;trace=JSON.parse(x.log)},R5,R6);
 const start=perf.now();const mode=arm==='neural'?'sgc6_neural_only':'sgc6_countres';const {reply,meta}=f(mode,c.prompt);return {id:c.id,split:c.split,category:c.category,unknown:c.expected_unknown,arm,reply,meta,route,trace,ms:perf.now()-start}
}
function guard(){const a=Number(fs.readFileSync('/proc/meminfo','utf8').match(/MemAvailable:\s+(\d+)/)[1]);assert(a>2*1024*1024&&process.memoryUsage().rss<600*1024*1024,'resource guard')}
const rows=[];for(const c of JSON.parse(read('frozen.json')).cases)for(const arm of ['neural','hybrid']){guard();const r=one(c,arm);rows.push(r);fs.writeFileSync('baseline-local.json.tmp',JSON.stringify(rows,null,2)+'\n');fs.renameSync('baseline-local.json.tmp','baseline-local.json');console.log(c.id,c.split,arm,r.route,Math.round(r.ms))}
fs.writeFileSync('baseline-receipt.json',JSON.stringify({scope:'Actual published app raw generator branch with exact released reasoners, fresh ephemeral UI-equivalent state for each prompt; no live edits, actual benign frozen prompts; output labels separate.',frozen_sha:sha(read('frozen.json')),source_sha:sha(Buffer.from(app)),rows:rows.length,audit_sha:sha(read('baseline-local.json')),rss:process.memoryUsage().rss},null,2)+'\n');
