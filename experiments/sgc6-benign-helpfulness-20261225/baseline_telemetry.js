'use strict';
const fs=require('fs'),crypto=require('crypto'),NE=require('../neural_engine.js'),E5=require('../sgc5_engine.js');
const read=n=>fs.readFileSync(n),ab=b=>b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),sha=b=>crypto.createHash('sha256').update(b).digest('hex');
const tok=new NE.ScagiTokenizer(ab(read('../../tok_r50k_4096.bin'))),m=new E5.Sgc5SemanticModel(ab(read('../../scagi_counts_v5_web.sgc4')),ab(read('../../scagi_counts_v5_web.sgs5')));
const f=new Map(JSON.parse(read('frozen.json')).cases.map(c=>[c.id,c])),rows=JSON.parse(read('baseline-local.json')),audit=[];
for(const r of rows){
 const c=f.get(r.id);let ctx='';
 if(r.arm==='hybrid'){
 const ts=m.prepareTurnV5(c.prompt,'',{topK:32,tau:3.5,betaSem:8,avoidTurns:new Set()});
 if(ts.topTurns.length&&ts.sMax>=120&&ts.semTopCos>=.88){const mid=ts.topTurns[0].m,off=m.metaDv.getUint32(mid*8,true),len=m.metaDv.getUint16(mid*8+4,true);ctx=tok.decode(Array.from(m.replyTokens.subarray(off,off+len)).filter(x=>x!==4095)).trim()}
 }
 const prompt='User: '+c.prompt+(ctx?'\nContext: '+ctx:'')+'\nScAGI:',ids=tok.encode(prompt),p=ids.slice(-180),rt=tok.decode(p),max=Math.min(84,256-p.length-1),n=r.trace.tokens_generated;
 // No raw generated IDs were retained in original run. Display fallback literal matching
 // plus count is sufficient to establish no fallback if displayed response differs from fallback.
 audit.push({id:r.id,arm:r.arm,split:r.split,original_prompt_tokens:ids.length,retained_prompt_tokens:p.length,full_question_retained:rt.includes(c.prompt),context_inserted:!!ctx,full_context_retained:ctx?rt.includes(ctx):null,generated_count:n,display_matches_fallback:r.reply==='Hello! How can I help you today?',zero_tokens:n===0,stop_reason_inferred:n<max?'EOS':'max_new',max_new:max});
}
const receipt={scope:'No baseline generation rerun. Prompt width/retention reconstructed with exact stock tokenizer/retriever, stop inferred from released loop and existing trace count. Raw generated IDs not retained in baseline; nonmatching displayed greeting excludes that UI fallback, matching string would be ambiguous.',rows:audit.length,baseline_sha:sha(read('baseline-local.json')),zero_tokens:audit.filter(x=>x.zero_tokens).length,fallback_literal_matches:audit.filter(x=>x.display_matches_fallback).length,any_truncated:audit.filter(x=>x.original_prompt_tokens>x.retained_prompt_tokens).length,full_question_lost:audit.filter(x=>!x.full_question_retained).length,context_inserted:audit.filter(x=>x.context_inserted).length,context_lost:audit.filter(x=>x.context_inserted&&!x.full_context_retained).length,stop_counts:Object.fromEntries(['EOS','max_new'].map(k=>[k,audit.filter(x=>x.stop_reason_inferred===k).length])),max_original:Math.max(...audit.map(x=>x.original_prompt_tokens))};
fs.writeFileSync('baseline-telemetry-receipt.json',JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));
