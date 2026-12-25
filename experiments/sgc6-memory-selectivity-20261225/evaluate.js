'use strict';
const fs=require('fs'),crypto=require('crypto'),perf=require('perf_hooks').performance,sel=require('./selector.js');
const E6=require('../sgc6_engine.js'),NE=require('../neural_engine.js');
const sha=b=>crypto.createHash('sha256').update(b).digest('hex'),read=n=>fs.readFileSync(n),json=n=>JSON.parse(read(n)),assert=(x,m)=>{if(!x)throw Error(m)};
assert(sha(read('frozen.json'))==='a56a36c605df72fa48d3f2e34c3005911d497b7dbc188e4f59fdb4d4cf3eeac5','frozen');
assert(sha(read('selector.js'))==='3c5feaa7df4131e05cd1cd3d1420cda7f2bc47c183b8acaf0c842b2d57eda82a','selector frozen');
assert(sha(read('../sgc6_engine.js'))==='79315f46fa8a51424d9cf5a010f4b0a1b382ee61b5f16ee5d695bbb881eeb8ca','actual published engine');
const b=read('../../tok_r50k_4096.bin');assert(sha(b)==='22b703cfb72b395681d78101b7d16e66b1f01a441971fa3311914edd63fc24e1','actual tokenizer');
const tok=new NE.ScagiTokenizer(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength));
const cases=json('frozen.json').cases;
const rows=cases.map(c=>{
 const ep=new E6.OnlineEpisodicCounts(tok);for(const f of c.facts)ep.addFact(f);
 const t0=perf.now(),s=ep.prepare(c.q,c.prev),oldMs=perf.now()-t0;
 const t1=perf.now(),cur=ep.prepare(c.q,''),curMs=perf.now()-t1;
 const t2=perf.now(),r=sel.choose(c.facts,c.q,c.prev),ruleMs=perf.now()-t2;
 return {split:c.split,group:c.group,kind:c.kind,gold:c.gold,expected:c.expected,old:s.active?s.matchedTexts.map(x=>({id:x.id,score:x.score,weight:x.weight})):[],current:cur.active?cur.matchedTexts.map(x=>({id:x.id,score:x.score,weight:x.weight})):[],rule:r.accept?r.id:null,rule_reason:r.reason,rule_value:r.accept?r.value:null,old_ms:oldMs,current_ms:curMs,rule_ms:ruleMs};
});
fs.writeFileSync('selector-local-audit.json',JSON.stringify(rows,null,2)+'\n');
const reg=rows.filter(x=>x.split==='regression');
const expected={unrelated:0,stale:26.83,valid_paraphrase:11.78,wrong_entity:24.95,wrong_relation:17.41,exclusion:34,prior_paraphrase:33.39,prior_wrong_entity:40.81,prior_wrong_relation:36.76,prior_exclusion:44.54,conflict:35.26};
for(const r of reg)if(r.kind in expected)assert(Math.abs((r.old[0]?.score??0)-expected[r.kind])<0.011,'dreamer regression '+r.kind+' '+r.old[0]?.score);
assert(reg.find(r=>r.kind==='conflict').old.map(x=>x.id).join()==='1,2'&&reg.find(r=>r.kind==='conflict').old.every(x=>x.weight===.5),'conflicting tie');
const agg=(rs,arm)=>{
 let a={total:rs.length,known:0,unknown:0,selected_correct:0,selected_wrong:0,known_abstain:0,unknown_abstain:0,false_admission:0,wrong_support_in_mix:0,emitted:0};
 for(const r of rs){let ids=arm==='rule'?(r.rule===null?[]:[r.rule]):r[arm].map(x=>x.id),id=ids[0]??null;a.known+=Number(r.gold!==null);a.unknown+=Number(r.gold===null);a.emitted+=Number(id!==null);
 if(r.gold!==null){a.selected_correct+=Number(id===r.gold);a.selected_wrong+=Number(id!==null&&id!==r.gold);a.known_abstain+=Number(id===null)}else{a.unknown_abstain+=Number(id===null);a.false_admission+=Number(id!==null)}
 a.wrong_support_in_mix+=Number(ids.some(i=>i!==r.gold));}
 return a};
const out={scope:'Deterministic bounded policy, independent synthetic structured source/answer oracle; actual released scorer with real tokenizer; selector only, not generated answer quality. No threshold fitting and all code/frozen labels SHA sealed before scoring.',frozen_sha:sha(read('frozen.json')),source_sha:sha(read('selector.js')),raw_audit_sha:sha(read('selector-local-audit.json')),exact_regression_scores_verified:true,regression:reg.map(x=>({kind:x.kind,old:x.old,current:x.current,rule:x.rule,gold:x.gold,reason:x.rule_reason})),arms:{}};
for(const split of ['regression','dev','test']){const rs=rows.filter(x=>x.split===split);out.arms[split]=Object.fromEntries(['old','current','rule'].map(a=>[a,agg(rs,a)]));out.arms[split].by_kind=Object.fromEntries([...new Set(rs.map(x=>x.kind))].map(k=>[k,Object.fromEntries(['old','current','rule'].map(a=>[a,agg(rs.filter(x=>x.kind===k),a)]))]));}
fs.writeFileSync('selector-receipt.json',JSON.stringify(out,null,2)+'\n');console.log(JSON.stringify({arms:Object.fromEntries(Object.entries(out.arms).map(([s,a])=>[s,{old:a.old,current:a.current,rule:a.rule}])),regression:out.regression},null,2));
