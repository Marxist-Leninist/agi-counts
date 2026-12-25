'use strict';
const fs=require('fs'),crypto=require('crypto'),perf=require('perf_hooks').performance,E6=require('../sgc6_engine.js'),NE=require('../neural_engine.js');
const read=n=>fs.readFileSync(n),sha=b=>crypto.createHash('sha256').update(b).digest('hex'),ab=b=>b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),assert=(x,m)=>{if(!x)throw Error(m)};
const weights=read('../scagi_chat_10m_neural_q4.sgm6'),tb=read('../../tok_r50k_4096.bin');
assert(sha(weights)==='c7c61188902e8fa4fd7303281dd5737dbf5879acf65cbd63ec9a965ffb9edf2f','exact neutral Q4');
assert(sha(tb)==='22b703cfb72b395681d78101b7d16e66b1f01a441971fa3311914edd63fc24e1','tokenizer');
assert(sha(read('../sgc6_engine.js'))==='79315f46fa8a51424d9cf5a010f4b0a1b382ee61b5f16ee5d695bbb881eeb8ca','actual engine');
assert(sha(read('../neural_engine.js'))==='c0b97101e37edbff96a19d1f693cf2dff596089a2256d057b57335ebcb1ead36','tokenizer implementation');
const model=new E6.Sgm6Model(ab(weights)),tok=new NE.ScagiTokenizer(ab(tb));
assert(!model.hasGate&&model.D===288,'actual NeuralOnly backbone');
const f=JSON.parse(read('frozen.json'));assert(f.articles.length===36,'frozen');
const start=perf.now(),path='captures';fs.mkdirSync(path,{recursive:true});
function guard(){const a=Number(fs.readFileSync('/proc/meminfo','utf8').match(/MemAvailable:\s+(\d+)/)[1]);assert(a>2*1024*1024&&process.memoryUsage().rss<600*1024*1024,'resource guard')}
function capture(text){
 guard();const ids=tok.encode(text);assert(tok.decode(ids)===text,'lossless roundtrip');assert(ids.length<=model.maxSeq,'native window exceeded');
 model.reset();const arr=new Float32Array(ids.length*model.D),ends=[];let off=0;
 for(let i=0;i<ids.length;i++){const id=ids[i];model.step(id,null,false);arr.set(model.hFinal,i*model.D);assert(model.hFinal.every(Number.isFinite),'finite hidden');off+=tok.idToBytes[id].length;ends.push(off);}
 assert(off===Buffer.byteLength(text,'utf8'),'byte map');
 return {ids,ends,arr};
}
function emit(name,text){
 const {ids,ends,arr}=capture(text);const b=Buffer.from(arr.buffer);const file=path+'/'+name+'.f32';fs.writeFileSync(file,b);
 return {name,file,sha256:sha(b),bytes:b.length,shape:[ids.length,model.D],byte_ends:ends,token_count:ids.length,text_sha:sha(Buffer.from(text))};
}
const manifest=[];
for(const [i,a] of f.articles.entries()){
 const entry={i,split:a.split,context:emit('c'+i,a.context),questions:[]};
 for(const [j,q] of a.questions.entries())entry.questions.push({id:q.id,...emit('q'+i+'-'+j,q.question)});
 manifest.push(entry);fs.writeFileSync('capture-progress.json.tmp',JSON.stringify({frozen_sha:sha(read('frozen.json')),manifest},null,2)+'\n');fs.renameSync('capture-progress.json.tmp','capture-progress.json');console.log(i,a.split,entry.context.token_count,entry.questions.reduce((s,q)=>s+q.token_count,0),Math.round(perf.now()-start));
}
fs.writeFileSync('capture-receipt.json',JSON.stringify({scope:'Actual published frozen Q4 NeuralOnly post-layer final hidden states, context and question separately; no training or target labels used in capture; no native QA head yet.',frozen_sha:sha(read('frozen.json')),weights_sha:sha(weights),tokenizer_sha:sha(tb),engine_sha:sha(read('../sgc6_engine.js')),manifest,contexts:manifest.length,questions:manifest.reduce((s,a)=>s+a.questions.length,0),tokens:manifest.reduce((s,a)=>s+a.context.token_count+a.questions.reduce((s,q)=>s+q.token_count,0),0),elapsed_ms:perf.now()-start,rss:process.memoryUsage().rss},null,2)+'\n');console.log('complete',sha(read('capture-receipt.json')));
