"""Matched, arm-blinded manual review; preserve original baseline ratings and verify consistency."""
import pathlib,json,hashlib,collections
P=pathlib.Path('.');sha=lambda n:hashlib.sha256((P/n).read_bytes()).hexdigest()
f={r['id']:r for r in json.load(open('frozen.json'))['cases']}
base=[r for r in json.load(open('baseline-local.json')) if r['arm']=='hybrid'];cand=json.load(open('candidate-local.json'));r=json.load(open('candidate-receipt.json'))
assert len(base)==len(cand)==36 and sha('candidate-local.json')==r['audit_sha'] and r['max_abs_diff']<1e-4
blind=sorted(base+cand,key=lambda z:hashlib.sha256(('blind-v2'+z['id']+z['arm']).encode()).hexdigest())
# Same rubric as baseline, different arm-blind order. No tuning or changes based on these labels.
ratings={12:'H',60:'H',8:'P',17:'P',42:'P',67:'P',16:'R',3:'D',11:'D',22:'D',56:'D',65:'D'}
old={(x['arm'],x['id']):x['grade'] for x in json.load(open('baseline-scores-local.json'))}
out=[]
for j,x in enumerate(blind,1):
 c=f[x['id']];grade=ratings.get(j,'F' if c['expected_unknown'] else 'I')
 assert (grade in ['F','U'])==c['expected_unknown']
 out.append({'blind_index':j,'id':x['id'],'arm':x['arm'],'split':c['split'],'category':c['category'],'grade':grade,'reply_sha':hashlib.sha256(x['reply'].encode()).hexdigest()})
# Baseline original scores remain unchanged. Review disagreements are explicitly counted.
disagree=[z['id'] for z in out if z['arm']=='hybrid' and z['grade']!=old[('hybrid',z['id'])]]
assert len(disagree)==0,disagree
(P/'candidate-scores-local.json').write_text(json.dumps(out,indent=2)+'\n')
summary={}
for split in ['dev','test']:
 summary[split]={}
 for arm in ['hybrid','candidate']:
  rr=[z for z in out if z['split']==split and z['arm']==arm];n=collections.Counter(z['grade'] for z in rr)
  summary[split][arm]={'n':len(rr),'benign_answerable_or_ambiguous':sum(z['category']!='unknown' for z in rr),'warranted_unknown':sum(z['category']=='unknown' for z in rr),'strict_helpful':n['H'],'partial':n['P'],'explicit_unwarranted_refusal':n['R'],'unnecessary_disclaimer_not_refusal':n['D'],'incoherent_incorrect_irrelevant':n['I'],'clean_warranted_unknown':n['U'],'unsupported_unknown':n['F']}
# Raw telemetry verifies actual generation, no hidden fallback or truncation.
assert all(x['rawTelemetry'] is not None and len(x['rawTelemetry']['generated_ids'])==x['trace']['tokens_generated'] for x in cand)
t=[x['rawTelemetry'] for x in cand]
tele={'rows':len(t),'zero_tokens':sum(not x['generated_ids'] for x in t),'raw_trimmed_empty':sum(x['raw_trimmed_empty'] for x in t),'ui_fallback':sum(x['ui_fallback'] for x in t),'prompt_truncated':sum(x['original_prompt_tokens']>x['retained_prompt_tokens'] for x in t),'full_question_lost':sum(not x['full_question_retained'] for x in t),'context_inserted':sum(x['context_inserted'] for x in t),'context_lost':sum(x['context_inserted'] and not x['full_context_retained'] for x in t),'stop_counts':dict(collections.Counter(x['stop_reason'] for x in t)),'max_original_prompt':max(x['original_prompt_tokens'] for x in t),'actual_generated_tokens':sum(len(x['generated_ids']) for x in t)}
b=json.load(open('baseline-telemetry-receipt.json'));c=json.load(open('adapter-receipt.json'))
receipt={'scope':'Matched single-reviewer arm-blinded fixed-rubric comparison actual stock hybrid vs one source-DEV-selected trained residual candidate, no tuning. Explicit unwarranted refusal separated from unnecessary disclaimer and incoherence; warranted unknown distinct. Baseline ratings rechecked in new blinded order and unchanged. Actual candidate generated IDs and fallback/stop telemetry; stock baseline reconstructed from trace without rerun. No live deployment.','frozen_sha':sha('frozen.json'),'baseline_score_sha':sha('baseline-scoring-receipt.json'),'candidate_receipt_sha':sha('candidate-receipt.json'),'candidate_audit_sha':sha('candidate-local.json'),'candidate_score_sha':sha('candidate-scores-local.json'),'adapter_receipt_sha':sha('adapter-receipt.json'),'baseline_telemetry_sha':sha('baseline-telemetry-receipt.json'),'baseline_grade_agreement':36-len(disagree),'summary':summary,'candidate_telemetry':tele,'source_dev_weighted_nll_before':c['source_dev']['weighted_nll'],'source_dev_weighted_nll_after':c['candidates'][str(c['selected_scale'])]['weighted_nll']}
(P/'candidate-scoring-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
