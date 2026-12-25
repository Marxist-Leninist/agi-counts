'use strict';
const fs=require('fs'),crypto=require('crypto'),path=require('path');const E=require('../sgc5_engine.js'),E4=require('../sgc4_engine.js');
const P=__dirname, R=path.join(P,'..');const read=n=>fs.readFileSync(path.join(R,n));const sha=b=>crypto.createHash('sha256').update(b).digest('hex');
const ab=b=>b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);const assert=(x,m)=>{if(!x)throw Error(m)};
const spec=JSON.parse(fs.readFileSync(path.join(P,'aliases.json')));assert(sha(fs.readFileSync(path.join(P,'aliases.json')))==='badfa1ce0fee39fe292668f6d90b751561cfc4c3235f822a1d234f4bf4b06f5b','fixture hash');
assert(sha(read('scagi_counts_v5_web.sgc4'))==='7274694f567e9de5915eab8ae2d47b0ac7f55085ed07e81d1f50a9e56b8b8d12','weight');
assert(sha(read('scagi_counts_v5_web.sgs5'))==='103f160f12a1b65a72624759e6d846e93c95c4ff2dd7e528cd0e3248675f65b4','sidecar');
assert(sha(read('tok_r50k_4096.bin'))==='22b703cfb72b395681d78101b7d16e66b1f01a441971fa3311914edd63fc24e1','tok');
const m=new E.Sgc5SemanticModel(ab(read('scagi_counts_v5_web.sgc4')),ab(read('scagi_counts_v5_web.sgs5'))),tok=new E4.SgtkTokenizer(ab(read('tok_r50k_4096.bin')));
const opts={alphaCond:.68,alphaGlob:.30,alphaUni:.02,gammaPpmi:1.0};
function state(r,beta){return m.prepareTurnV5(r.current,r.prev,{betaSem:beta,topK:32,tau:3.5,avoidTurns:null})}
function bytes(x){return Buffer.from(x.buffer,x.byteOffset,x.byteLength)}
function dist(s,gen){return m.predictNext(s,gen,opts)}
function pick(p,gen,step){
 const d=new Float32Array(p);if(gen.length>=3){const a=gen[gen.length-2],b=gen[gen.length-1];for(let i=0;i<gen.length-2;i++)if(gen[i]===a&&gen[i+1]===b)d[gen[i+2]]*=.05}
 if(step<3)d[m.eosId]*=.15;let j=0;for(let i=1;i<d.length;i++)if(d[i]>d[j])j=i;return j
}
function pairDecode(a,b,beta){
 const sa=state(a,beta),sb=state(b,beta);let A=[],B=[],doneA=false,doneB=false,distributions=0,diff=0,firstDiff=null,maxAbs=0;
 const sEqual=JSON.stringify(sa.topTurns)===JSON.stringify(sb.topTurns)&&sa.sMax===sb.sMax&&sa.semHits===sb.semHits&&sa.semTopCos===sb.semTopCos&&bytes(sa.ppmiNorm).equals(bytes(sb.ppmiNorm));
 for(let i=0;i<72;i++){
  if(doneA&&doneB)break;
  const pa=doneA?null:dist(sa,A),pb=doneB?null:dist(sb,B);
  if(pa&&pb){
   distributions++;if(!bytes(pa).equals(bytes(pb))){diff++;if(firstDiff===null)firstDiff=i;for(let k=0;k<pa.length;k++)maxAbs=Math.max(maxAbs,Math.abs(pa[k]-pb[k]))}
  }
  if(pa){const k=pick(pa,A,i);if(k===m.eosId)doneA=true;else A.push(k)}
  if(pb){const k=pick(pb,B,i);if(k===m.eosId)doneB=true;else B.push(k)}
 }
 const outA=tok.decode(A).trim()||'I am here and ready to chat!',outB=tok.decode(B).trim()||'I am here and ready to chat!';
 return {beta,state_byte_equal:sEqual,compared_distributions:distributions,distribution_unequal:diff,first_diff_step:firstDiff,max_abs_diff:maxAbs,token_sequences_equal:JSON.stringify(A)===JSON.stringify(B),replies_equal:outA===outB,a_tokens:A.length,b_tokens:B.length,a_exact:outA===a.answer,b_exact:outB===b.answer,a_reply_sha:sha(Buffer.from(outA)),b_reply_sha:sha(Buffer.from(outB)),local_outputs:[outA,outB]};
}
function oracle(r,source){
 // Gold-only recoverability diagnostic. Offsets are supplied by evaluator from the known answer,
 // never passed to the actual model. Last matching occurrence is chosen for last-record task.
 const text=source==='prior'?r.prev:r.current,b=Buffer.from(text),a=Buffer.from(r.answer);const start=b.lastIndexOf(a),end=start+a.length;
 assert(start>=0&&end<=b.length,'gold source span');const copy=b.subarray(start,end).toString('utf8');assert(copy===r.answer,'exact raw bytes');
 const ids=tok.encode(copy),decoded=tok.decode(ids);return {source,byte_start:start,byte_end:end,source_bytes:b.length,exact:copy===r.answer,token_roundtrip:decoded===copy,tokens:ids.length}
}
const rows=[],local={};for(const f of spec.fixtures){
 const a=E.extractPromptFeaturesV5(f.a.current,f.a.prev),b=E.extractPromptFeaturesV5(f.b.current,f.b.prev);
 const ah=sha(Buffer.from(JSON.stringify(a))),bh=sha(Buffer.from(JSON.stringify(b)));const equal=ah===bh&&JSON.stringify(a)===JSON.stringify(b);
 const aa=oracle(f.a,f.source),bb=oracle(f.b,f.source);
 const runs=[0,8].map(beta=>pairDecode(f.a,f.b,beta));local[f.name]=runs.map(x=>({beta:x.beta,outputs:x.local_outputs}));for(const x of runs)delete x.local_outputs;
 const matchNote=a.length===f.expectedRecords&&b.length===f.expectedRecords;
 rows.push({name:f.name,fixture_status:matchNote?'literal count matches note':'transparent reconstruction; notebook count differs',note_record_count:f.expectedRecords,a_records:a.length,b_records:b.length,ordered_features_equal:equal,a_feature_sha:ah,b_feature_sha:bh,oracle:{a:aa,b:bb},decode:runs});
}
const result={scope:'Actual pinned SGC5 Web Counts-only paired fresh-session greedy decoding, unchanged checkpoint and options. Gold-offset raw-span oracle separate and not native reasoning. Three literal pairs match Dreamer counts; prior/short variants reconstructed from incomplete textual description and explicitly differ counts.',fixture_sha:sha(fs.readFileSync(path.join(P,'aliases.json'))),rows};
fs.writeFileSync(path.join(P,'paired-receipt.json'),JSON.stringify(result,null,2)+'\n');fs.writeFileSync(path.join(P,'paired-local-outputs.json'),JSON.stringify(local,null,2)+'\n');
console.log('RECEIPT',sha(fs.readFileSync(path.join(P,'paired-receipt.json'))));for(const x of rows)console.log(x.name,x.a_records,x.b_records,x.ordered_features_equal,x.decode.map(d=>[d.beta,d.compared_distributions,d.distribution_unequal,d.token_sequences_equal,d.a_exact,d.b_exact]),x.oracle.a.exact,x.oracle.b.exact,x.oracle.a.token_roundtrip,x.oracle.b.token_roundtrip)
