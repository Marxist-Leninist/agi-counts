'use strict';
const fs=require('fs'),crypto=require('crypto'),perf=require('perf_hooks').performance,E6=require('../sgc6_engine.js'),E5=require('../sgc5_engine.js'),NE=require('../neural_engine.js');
const read=n=>fs.readFileSync(n),sha=b=>crypto.createHash('sha256').update(b).digest('hex'),ab=b=>b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),assert=(x,m)=>{if(!x)throw Error(m)};
for(const a of JSON.parse(read('../assets.json')).assets)assert(sha(read('../'+a.name))===a.sha256,'asset '+a.name);
for(const a of JSON.parse(read('../../asset-manifest.json')).assets)assert(sha(read('../../'+a.file))===a.sha256,'base '+a.file);
assert(sha(read('train-frozen.json'))==='a4ad6a29f13d42cc0d500132c5dacc756362c75a74c2535f683c6a77262b00b1','source split frozen');
const model=new E6.Sgm6Model(ab(read('../scagi_sgc6_countres_10m_q4.sgm6'))),m5=new E5.Sgc5SemanticModel(ab(read('../../scagi_counts_v5_web.sgc4')),ab(read('../../scagi_counts_v5_web.sgs5'))),tok=new NE.ScagiTokenizer(ab(read('../../tok_r50k_4096.bin')));
const ep=new E6.OnlineEpisodicCounts(tok),rows=JSON.parse(read('train-frozen.json')).rows,plan=[];
function guard(){const a=Number(fs.readFileSync('/proc/meminfo','utf8').match(/MemAvailable:\s+(\d+)/)[1]);assert(a>2*1024*1024&&process.memoryUsage().rss<600*1024*1024,'resource guard')}
for(const [i,c] of rows.entries()){
 const ts=m5.prepareTurnV5(c.user,'',{topK:32,tau:3.5,betaSem:8,avoidTurns:new Set()});
 const strong=!!(ts.topTurns.length&&ts.sMax>=120&&ts.semTopCos>=.88);
 let ctx='';
 if(strong){const m=ts.topTurns[0].m,off=m5.metaDv.getUint32(m*8,true),len=m5.metaDv.getUint16(m*8+4,true);ctx=tok.decode(Array.from(m5.replyTokens.subarray(off,off+len)).filter(t=>t!==4095)).trim()}
 const prompt='User: '+c.user+(ctx?'\nContext: '+ctx:'')+'\nScAGI:';
 const p=tok.encode(prompt),target=tok.encode(' '+c.answer);target.push(4095);
 // No truncated source evidence or truncated desired target; exact fixed admission before hidden capture.
 const take=p.length<=180&&target.length<=64&&p.length+target.length<model.maxSeq&&tok.decode(p)===prompt&&tok.decode(target.slice(0,-1))===' '+c.answer;
 plan.push({i,c,ts,strong,p,target,take});
}
const summary=plan.map(({i,c,p,target,take,strong})=>({i,source:c.source,split:c.split,prompt_tokens:p.length,target_tokens:target.length,strong,take}));
fs.writeFileSync('teacher-admission.json',JSON.stringify(summary,null,2)+'\n');
for(const split of ['train','dev'])for(const src of ['squad_train_answerable','squad_train_impossible'])assert(summary.filter(r=>r.take&&r.split===split&&r.source===src).length>=(split==='train'?4:2),'source balance admission failed '+split+' '+src);
const start=perf.now(),manifest=[];fs.mkdirSync('teacher-captures',{recursive:true});
for(const {i,c,ts,strong,p,target,take} of plan){
 if(!take)continue;guard();model.reset();for(let j=0;j<p.length-1;j++)model.step(p[j],null,false);
 let last=p[p.length-1],prefix=[];const H=new Float32Array(target.length*288),L=new Float32Array(target.length*4096),T=new Uint16Array(target);
 for(const [j,t] of target.entries()){
  const aC=strong?.62:.16,aG=strong?.34:.80;
  const prob=m5.predictNext(ts,prefix,{alphaCond:aC,alphaGlob:aG,alphaUni:.04,gammaPpmi:1.15});
  const sp=ep.mixAndExtractSparseTop16(prob,m5.unigram,prefix,ts.sMax,ts.semTopCos,null);
  const out=model.step(last,sp,true),logits=out.logits;
  if(strong)for(let k=0;k<16;k++)logits[sp.ids[k]]+=.80*sp.llr[k];
  assert(logits.every(Number.isFinite)&&model.hFinal.every(Number.isFinite),'finite');
  H.set(model.hFinal,j*288);L.set(logits,j*4096);prefix.push(t);last=t;
 }
 const files={};for(const [k,a] of Object.entries({h:H,l:L,t:T})){const b=Buffer.from(a.buffer),file='teacher-captures/'+i+'.'+k;fs.writeFileSync(file,b);files[k]={file,bytes:b.length,sha256:sha(b)}}
 manifest.push({i,source:c.source,split:c.split,prompt:p.length,targets:target.length,files});fs.writeFileSync('teacher-progress.json.tmp',JSON.stringify(manifest,null,2)+'\n');fs.renameSync('teacher-progress.json.tmp','teacher-progress.json');console.log(i,c.split,c.source,p.length,target.length,Math.round(perf.now()-start))
}
const receipt={scope:'Actual frozen CountRes native Q4 teacher forced on official TRAIN-only targets; same current app base counts, gate and strong-context branch; excludes any truncation, no gold prompt insertion, no test labels, no model weight change.',train_sha:sha(read('train-frozen.json')),admission_sha:sha(read('teacher-admission.json')),manifest,rows:manifest.length,targets:manifest.reduce((s,x)=>s+x.targets,0),elapsed_ms:perf.now()-start,rss:process.memoryUsage().rss};fs.writeFileSync('teacher-receipt.json',JSON.stringify(receipt,null,2)+'\n');console.log('complete',sha(read('teacher-receipt.json')));
