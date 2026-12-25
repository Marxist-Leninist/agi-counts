'use strict';
const fs=require('fs'),crypto=require('crypto'),S=require('./selector.js');
const cases=[
 {kind:'nested_entity',facts:['The label for the north cabinet is orange.'],q:'What is the label for a replica of the north cabinet?',prev:'',gold:null},
 {kind:'wrong_temporal_relation',facts:['The location for the copper locker is attic.'],q:'Where was the copper locker painted?',prev:'',gold:null},
 {kind:'quoted_reference',facts:['The label for the north cabinet is orange.'],q:'Does the phrase "label for the north cabinet" contain five words?',prev:'',gold:null},
 {kind:'unmarked_negation',facts:['The owner for the white rabbit is Sasha.'],q:'What is the owner of the animal that is not a white rabbit?',prev:'',gold:null},
 {kind:'entity_word_order_collision',facts:['The label for the red blue badge is orange.','The label for the blue red badge is purple.'],q:'What is the label for the red blue badge?',prev:'',gold:1},
 {kind:'multiclause_reference',facts:['The pin for the copper locker is K4.','The pin for the steel locker is K5.'],q:'What is its pin?',prev:'The copper locker is beside the steel locker.',gold:null},
 {kind:'nonexplicit_history',facts:['The label for the north cabinet is orange.','Correction: The label for the north cabinet is purple.'],q:'What colour tag did the north cabinet have yesterday?',prev:'',gold:1},
 {kind:'implicit_correction_unsupported',facts:['The label for the north cabinet is orange.','Actually, the label for the north cabinet is purple.'],q:'What label does the north cabinet have now?',prev:'',gold:2},
 {kind:'unsupported_freeform_fact',facts:['I put the compass in the red toolbox.'],q:'Where is the compass?',prev:'',gold:1}
];
const frozen=JSON.stringify(cases,null,2)+'\n';fs.writeFileSync('adversarial-frozen.json',frozen);
const sha=b=>crypto.createHash('sha256').update(b).digest('hex');
const rows=cases.map(c=>{const r=S.choose(c.facts,c.q,c.prev);return{kind:c.kind,gold:c.gold,selected:r.id,reason:r.reason,correct:r.id===c.gold}});
const out={scope:'Separate post-freeze challenge against unchanged rule; explicit intended relation oracle manually declared; not tuned, not scored as prior TEST; deliberately outside supported grammar exposes scope limits.',fixture_sha:sha(frozen),selector_sha:sha(fs.readFileSync('selector.js')),total:rows.length,correct:rows.filter(r=>r.correct).length,false_admission:rows.filter(r=>r.gold===null&&r.selected!==null).length,wrong_positive:rows.filter(r=>r.gold!==null&&r.selected!==null&&r.selected!==r.gold).length,known_abstain:rows.filter(r=>r.gold!==null&&r.selected===null).length,rows};fs.writeFileSync('adversarial-receipt.json',JSON.stringify(out,null,2)+'\n');console.log(JSON.stringify(out));
