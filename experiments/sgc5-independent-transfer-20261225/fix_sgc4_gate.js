'use strict';
const fs=require('fs'),crypto=require('crypto'),E4=require('./sgc4_engine.js');
const read=n=>fs.readFileSync(n),json=n=>JSON.parse(read(n)),sha=b=>crypto.createHash('sha256').update(b).digest('hex');
const write=(n,o)=>fs.writeFileSync(n,JSON.stringify(o,null,2)+'\n');
const assert=(x,m)=>{if(!x)throw Error(m)};
const ab=b=>b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);
assert(sha(read('frozen-cases.json'))==='60231eac44710ce0acd877fd425e8546812adf2eb3f8eb69efdc2ee8585af100','frozen prompts');
const modelBytes=read('scagi_counts_chat_web.sgc4');assert(sha(modelBytes)==='9979795d52857b9479e627fa5c1fe62da24003d8d1ca12b823aa80dadba9cb1f','asset');
const m=new E4.Sgc4Engine(ab(modelBytes));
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

const cases=json('frozen-cases.json'),dev=json('dev-local-outputs.json'),test=json('test-local-outputs.json'),original=json('receipt.json');
const k=x=>x.group+':'+x.variant;const by=new Map(cases.map(x=>[k(x),x]));
let corrected=0;
for(const x of [...dev,...test])if(x.arm==='sgc4-v1'){
 const c=by.get(k(x));assert(c&&x.margin===null,'expected original null margin');
 const t=m.prepareTurn(c.user,c.prev_user,32,3.5,null);
 assert(t.sMax===x.sMax&&JSON.stringify(t.topTurns.slice(0,3).map(z=>z.m))===JSON.stringify(x.top3),'prep not identical');
 x.margin=t.topTurns.length>1?t.topTurns[0].sc-t.topTurns[1].sc:t.sMax;
 assert(Number.isFinite(x.margin),'correct exact sc field');corrected++;
}
assert(corrected===72,'all SGC4 margins');
const d=dev.filter(x=>x.arm==='sgc4-v1'),t=test.filter(x=>x.arm==='sgc4-v1'),sel=tune(d);
write('sgc4-corrected-dev-selection.json',sel);
const r={...original,correction:{scope:'SGC4 v1 top turns use sc, not score. Recomputed only source-preparation margin for 72 immutable generated outputs; original sMax/top3 exact; same DEV threshold grid/objective; no generation or test retune.',original_receipt_sha256:sha(read('receipt.json')),corrected_sgc4_margins:corrected,sgc4_corrected_dev_sha256:sha(read('sgc4-corrected-dev-selection.json'))}};
r.dev['sgc4-v1']=sel;
r.test['sgc4-v1'].external_gate=agg(t,sel.best.gate);r.test['sgc4-v1'].coverage15=sel.coverage15?agg(t,sel.coverage15.gate):null;
r.broad_uncertainty_expression_unknown_only={};
for(const arm of ['sgc4-v1','sgc5-beta0','sgc5-beta8']){
 const a=test.filter(x=>x.arm===arm&&x.expected===null);r.broad_uncertainty_expression_unknown_only[arm]={n:a.length,contains_uncertainty_phrase:a.filter(x=>/unknown|not stated|not given|not provided|do not know|don['’]t know|cannot tell|can['’]t tell/i.test(x.reply)).length,native_clean_unknown:a.filter(x=>x.native_unknown).length};
}
write('corrected-receipt.json',r);console.log('CORRECTED',sha(read('corrected-receipt.json')),JSON.stringify({gate:sel.best.gate,dev:sel.best.k,test:r.test['sgc4-v1'].external_gate,broader:r.broad_uncertainty_expression_unknown_only}));
