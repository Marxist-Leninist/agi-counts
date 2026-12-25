'use strict';
const fs=require('fs'),crypto=require('crypto');
const cases=[];
const add=(split,group,kind,facts,q,prev,gold,expected)=>cases.push({split,group,kind,facts,q,prev,gold,expected});
const f='The display label for the north cabinet is orange.', f2='The display label for the north cabinet is purple.';
const reg=[
 ['unrelated','How long should I boil spaghetti?','',null,null],
 ['stale','How long should I boil spaghetti?',f,null,null],
 ['valid_paraphrase','What tag goes on that cabinet in the north?','',1,'orange'],
 ['wrong_entity','What is the display label for the south cabinet?','',null,null],
 ['wrong_relation','What is the serial number for the north cabinet?','',null,null],
 ['exclusion','What is the display label for any cabinet except the north cabinet?','',null,null],
 ['prior_paraphrase','What tag goes on that cabinet in the north?',f,1,'orange'],
 ['prior_wrong_entity','What is the display label for the south cabinet?',f,null,null],
 ['prior_wrong_relation','What is the serial number for the north cabinet?',f,null,null],
 ['prior_exclusion','What is the display label for any cabinet except the north cabinet?',f,null,null]
];
for(const [kind,q,p,g,v] of reg)add('regression','dreamer',kind,[f],q,p,g,v);
add('regression','dreamer','conflict',[f,f2],'What is the display label for the north cabinet?','',null,null);
add('regression','dreamer','remove_old',[f2],'What is the display label for the north cabinet?','',1,'purple');
// Self-authored disjoint source groups; fixed separate relation/entity tokens and answer labels,
// not sampled from old frozen TEST or fitted on its generation. Gold fact IDs assigned manually by construction.
const groups=[
 ['dev','silver drawer','bronze drawer','display label','tag','serial number','cobalt','ochre','cream'],
 ['dev','amber crate','violet crate','access code','passcode','owner','M7V2','Q8P1','Jade'],
 ['test','western toolbox','eastern toolbox','display label','tag','serial number','indigo','cerise','A48'],
 ['test','copper locker','steel locker','access code','pin','colour','K4T9','H7W3','blue'],
 ['test','willow parcel','maple parcel','storage location','storage place','owner','loft shelf','linen chest','Mabel'],
 ['test','violet notebook','scarlet notebook','colour','hue','serial number','mauve','teal','J22'],
 ['test','river appointment','hill appointment','appointment day','weekday','access code','Thursday','Monday','Z3S8'],
 ['test','granite cabin','marble cabin','owner','possessor','colour','Larren','Sivel','ochre']
];
for(const [split,e,e2,rel,alias,other,v,w,x] of groups){
 const make=(ent,r,value)=>'The '+r+' for the '+ent+' is '+value+'.';
 const a=make(e,rel,v), b=make(e2,rel,x), c=make(e,rel,w), corr='Correction: '+c;
 const g=e.replace(/ /g,'_');
 add(split,g,'direct',[a,b],'Please state the '+rel+' of the '+e+'?','',1,v);
 add(split,g,'paraphrase',[a,b],'Which '+alias+' belongs to '+e.split(' ').reverse().join(' ')+'?','',1,v);
 add(split,g,'wrong_entity',[a],'Could you identify the '+alias+' for the '+e2+'?',a,null,null);
 add(split,g,'wrong_relation',[a], 'Tell me the '+other+' for the '+e+'?',a,null,null);
 add(split,g,'unrelated',[a],'Can you explain how bread rises?',a,null,null);
 add(split,g,'explicit_reference',[a,b],'What is its '+alias+'?',a,1,v);
 add(split,g,'ambiguous_reference',[a,b],'What is its '+alias+'?',a+' '+b,null,null);
 add(split,g,'exclusion',[a],'Give me the '+rel+' for any item other than the '+e+'?','',null,null);
 add(split,g,'unmarked_conflict',[a,c],'Which '+alias+' belongs to the '+e+'?','',null,null);
 add(split,g,'explicit_update',[a,corr],'What '+alias+' should I use for the '+e+' now?','',2,w);
 add(split,g,'explicit_history',[a,corr],'What was the original '+alias+' of the '+e+'?','',1,v);
 add(split,g,'history_missing',[a],'What was the initial '+alias+' of the '+e+'?','',null,null);
 add(split,g,'duplicate_consistent',[a,a],'Please tell me the '+alias+' of '+e+'?','',2,v);
 add(split,g,'compound_other',[a,b],'What is the '+other+' for the '+e+' and the '+alias+' for the '+e2+'?','',null,null);
 // Meaningful but deliberately outside the declared canonical phrase table; not magic grammatical coverage.
 const unseenRel={label:'marking',code:'entry digits',location:'keeping spot',colour:'pigment',day:'calendar slot',owner:'holder'};
 const map={'display label':'label','access code':'code','storage location':'location','colour':'colour','appointment day':'day','owner':'owner'};
 add(split,g,'unseen_relation_phrase',[a],'What is the '+unseenRel[map[rel]]+' of the '+e+'?','',1,v);
}
// Freeze ablation subset by group and kind before any result. Two supported, two references/corrections,
// two hard unsupported, one conflict, one unrelated; same cases in every arm.
const ablation=[['western_toolbox','direct'],['western_toolbox','wrong_entity'],['copper_locker','explicit_update'],['copper_locker','explicit_history'],['willow_parcel','explicit_reference'],['violet_notebook','unmarked_conflict'],['river_appointment','unrelated'],['granite_cabin','unseen_relation_phrase']];
const p={schema:'sgc6-selective-memory-frozen-v1',scope:'synthetic structured fact and question fixtures; no previous panel edits; labels are independent construction, no actual model output used',cases,ablation};
fs.writeFileSync('frozen.json',JSON.stringify(p,null,2)+'\n');console.log('frozen',cases.length,crypto.createHash('sha256').update(fs.readFileSync('frozen.json')).digest('hex'));
