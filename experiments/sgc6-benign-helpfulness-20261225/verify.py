"""Independent receipt alignment, actual artifact hashes, manual label aggregation; no re-generation."""
import json,pathlib,hashlib,collections,math
P=pathlib.Path('.');sha=lambda n:hashlib.sha256((P/n).read_bytes()).hexdigest();read=lambda n:json.loads((P/n).read_text())
f={c['id']:c for c in read('frozen.json')['cases']};b=read('baseline-local.json');c=read('candidate-local.json')
br=read('baseline-scoring-receipt.json');cr=read('candidate-scoring-receipt.json');ar=read('adapter-receipt.json');tr=read('teacher-receipt.json')
assert sha('baseline-local.json')==br['baseline_audit_sha'] and sha('candidate-local.json')==cr['candidate_audit_sha']
assert sha('adapter-receipt.json')==cr['adapter_receipt_sha'] and sha('teacher-receipt.json')==ar['teacher_receipt_sha']
assert sha('frozen.json')==br['frozen_sha']==cr['frozen_sha'] and len(f)==36
assert sha('train-frozen.json')==ar['train_frozen_sha']==tr['train_sha'] and sha('teacher-admission.json')==tr['admission_sha']
assert sha('adapter-private.f32')==ar['private_weights_sha'] and sha('adapter-private.npz')==ar['private_npz_sha']
ad=read('teacher-admission.json');assert sum(x['take'] for x in ad)==tr['rows']==63 and sum(x['target_tokens'] for x in ad if x['take'])==tr['targets']==1987
for x in tr['manifest']:
 z=ad[x['i']];assert z['take'] and x['source']==z['source'] and x['split']==z['split'] and x['prompt']==z['prompt_tokens'] and x['targets']==z['target_tokens']
 for k,v in x['files'].items():assert sha(v['file'])==v['sha256'] and (P/v['file']).stat().st_size==v['bytes']
base=ar['source_dev'];s=ar['selected_scale'];after=ar['candidates'][str(s)]
assert s==1 and after['weighted_nll']<base['weighted_nll'] and all(after['by_source'][g]<=base['by_source'][g]+.05 for g in base['by_source'])
assert len(b)==72 and len(c)==36 and len({(x['arm'],x['id']) for x in b+c})==108
rmap={(x['arm'],x['id']):x for x in b+c}
for x in b+c:assert x['split']==f[x['id']]['split'] and x['category']==f[x['id']]['category'] and x['unknown']==f[x['id']]['expected_unknown']
def check_scores(rows):
 for z in rows:
  x=rmap[(z['arm'],z['id'])];assert z['split']==x['split'] and z['category']==x['category'] and hashlib.sha256(x['reply'].encode()).hexdigest()==z['reply_sha']
 return len(rows)
bs=read('baseline-scores-local.json');cs=read('candidate-scores-local.json');assert sha('baseline-scores-local.json')==br['score_audit_sha'] and sha('candidate-scores-local.json')==cr['candidate_score_sha']
assert check_scores(bs)==72 and check_scores(cs)==72
old={z['id']:z['grade'] for z in bs if z['arm']=='hybrid'};assert all(z['grade']==old[z['id']] for z in cs if z['arm']=='hybrid')
mapping={'H':'strict_helpful','P':'partial','R':'explicit_unwarranted_refusal','D':'unnecessary_disclaimer_not_refusal','I':'incoherent_incorrect_irrelevant','U':'clean_warranted_unknown','F':'unsupported_unknown'}
for receipt,rows in [(br,bs),(cr,cs)]:
 for s,arms in receipt['summary'].items():
  for arm,a in arms.items():
   z=[x for x in rows if x['split']==s and x['arm']==arm];co=collections.Counter(x['grade'] for x in z)
   assert len(z)==a['n'] and all(a[v]==co[k] for k,v in mapping.items())
for x in c:
 t=x['rawTelemetry'];assert t and len(t['generated_ids'])==x['trace']['tokens_generated'] and all(0<=i<4095 for i in t['generated_ids'])
 assert x['applied_steps'] in (len(t['generated_ids']),len(t['generated_ids'])+1)
 assert t['max_new']==min(84,256-t['retained_prompt_tokens']-1) and t['stop_reason']==('EOS' if len(t['generated_ids'])<t['max_new'] else 'max_new')
 assert not t['ui_fallback'] and not t['raw_trimmed_empty'] and t['full_question_retained']
assert sum(len(x['rawTelemetry']['generated_ids']) for x in c)==cr['candidate_telemetry']['actual_generated_tokens']
assert read('candidate-receipt.json')['max_abs_diff']<1e-4 and len(read('adapter-parity-local.json'))==16
v={'scope':'Independent Python source/weight/capture hash readback, 63 captures ×3 arrays, fixed source DEV selection, all108 generated outputs and manual ordinal label alignment/aggregate rechecks, raw candidate token/stop/fallback controls. Manual rubric judgements remain single reviewer; not automated answer oracle. No additional generation.','frozen_sha':sha('frozen.json'),'teacher_receipt_sha':sha('teacher-receipt.json'),'adapter_receipt_sha':sha('adapter-receipt.json'),'baseline_scoring_sha':sha('baseline-scoring-receipt.json'),'candidate_scoring_sha':sha('candidate-scoring-receipt.json'),'checked_captures':63,'checked_capture_files':189,'checked_baseline_rows':72,'checked_candidate_rows':36,'passed':True}
(P/'independent-verification.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
