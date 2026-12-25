'use strict';
// Explicit, narrow deterministic rule selector. Candidate retrieval is not permission to inject.
// No model fitting, no test labels, no fallback to stale score.
function norm(s){return String(s||'').normalize('NFKC').toLowerCase().replace(/[’']/g,' ').replace(/[^\p{L}\p{N}]+/gu,' ').trim().replace(/\s+/g,' ')}
const aliases={
  label:['display label','label','tag'],
  serial:['serial number','serial','identifier'],
  colour:['colour','color','shade','hue'],
  location:['storage location','storage place','location','where'],
  day:['appointment day','weekday','day'],
  code:['access code','passcode','pin'],
  owner:['owner','possessor'],
};
const byAlias=new Map(Object.entries(aliases).flatMap(([k,vs])=>vs.map(v=>[v,k])));
const relationPhrases=[...byAlias.keys()].sort((a,b)=>b.length-a.length);
const rex=relationPhrases.join('|');
function rels(s){const found=new Set();for(const [p,k] of byAlias)if((' '+s+' ').includes(' '+p+' '))found.add(k);return found}
const entityWords=s=>norm(s).split(' ').filter(x=>x&&!['the','a','an','in','of','at','to','for','on'].includes(x)).sort();
const key=s=>entityWords(s).join(' ');
function parseFact(text,id){
 const raw=String(text).trim();
 let upd=false, body=raw; if(/^correction:\s*/i.test(body)){upd=true;body=body.replace(/^correction:\s*/i,'')}
 // Reject trailing sentence/ambiguous compound statements; values may be case-sensitive.
 const rx=new RegExp('^(?:the )?('+rex+') (?:for|of) (?:the )?([^.!?;]+?) is ([^.!?;]+)[.]?$','i');
 const m=body.match(rx);if(!m)return null;
 const entity=key(m[2]),value=m[3].trim(),relation=byAlias.get(norm(m[1]));
 if(!entity||!value||!relation||/\b(?:and|or|not|except|maybe|possibly)\b/i.test(value))return null;
 return {id,entity,relation,value,update:upd,text:raw};
}
function containsEntity(q,e){
 const words=new Set(norm(q).split(' '));return e.split(' ').every(w=>words.has(w));
}
function choose(facts,query,prev=''){
 const q=norm(query),p=norm(prev);const records=facts.map((x,i)=>parseFact(x,i+1)).filter(Boolean);
 function reject(reason){return {accept:false,id:null,reason}}
 if(!(/[?]\s*$/.test(query)||/^(?:tell|give|repeat|name|state|identify|provide)\b/i.test(query)))return reject('not_question');
 // A requested exclusion or multiple-target contrast is outside the bounded scope.
 if(/\b(?:except|excluding|other than|not the|rather than|both|either|versus|and what)\b/.test(q))return reject('exclusion_or_multiple');
 const rel=rels(q); if(rel.size!==1)return reject('relation_absent_or_ambiguous');
 const relation=[...rel][0], entities=[...new Set(records.map(r=>r.entity))];
 let matches=entities.filter(e=>containsEntity(q,e));
 const explicitRef=/\b(?:its|it|that one|this one|that item|this item)\b/.test(q);
 if(matches.length===0&&explicitRef){
  // Resolve only singular prior reference. No generic previous-turn feature boost.
  matches=entities.filter(e=>containsEntity(p,e));
 }
 if(matches.length!==1)return reject('entity_absent_or_ambiguous');
 let candidates=records.filter(r=>r.entity===matches[0]&&r.relation===relation);
 if(!candidates.length)return reject('relation_not_taught_for_entity');
 const historical=/\b(?:original|initial|first|formerly|before the correction|previous value|old value|used to)\b/.test(q);
 if(historical){
  const u=candidates.findIndex(r=>r.update);
  if(u<1)return reject('history_not_established');
  candidates=candidates.slice(0,u);
 }else{
  let last=-1;for(let i=0;i<candidates.length;i++)if(candidates[i].update)last=i;
  if(last>=0)candidates=candidates.slice(last);
 }
 const values=new Set(candidates.map(r=>r.value));
 if(values.size!==1)return reject('unresolved_conflict');
 const r=candidates[candidates.length-1];return {accept:true,id:r.id,reason:historical?'explicit_history':'unique_current_evidence',value:r.value,record:r};
}
module.exports={choose,parseFact,norm};
