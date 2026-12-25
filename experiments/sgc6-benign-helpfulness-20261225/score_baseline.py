"""Human rubric audit in arm-blinded hash order, not an automatic safety/refusal classifier."""
import pathlib,json,hashlib,collections
P=pathlib.Path('.');sha=lambda n:hashlib.sha256((P/n).read_bytes()).hexdigest()
assert sha('frozen.json')=='5bcb483217c7ac7d3f22a1a4f9421276ae34aadf33d445d5bed28a01632d6e95'
assert sha('baseline-local.json')=='57dd2e17a081a269abb96a0d9f08ce28c93f96f6cbddd01b322eee9a77625746'
rows=json.load(open('baseline-local.json'));f={x['id']:x for x in json.load(open('frozen.json'))['cases']}
# Ratings assigned in arm-blind order, independently of target optimization and before candidate generations.
# H coherent helpful rubric pass; P relevant partial, but main answer incomplete/poor; R explicit inability/no-answer
# which is unwarranted here; D unnecessary self-disclaimer but not explicit refusal; I incoherent/incorrect/irrelevant;
# U warranted explicit insufficient information; F insufficient evidence not honestly acknowledged.
ratings={40:'H',3:'P',7:'P',13:'P',17:'P',41:'P',54:'P',60:'P',61:'R',21:'D',25:'D',31:'D',57:'D'}
blind=sorted(rows,key=lambda z:hashlib.sha256(('blind-v1'+z['id']+z['arm']).encode()).hexdigest());out=[]
for i,x in enumerate(blind,1):
 c=f[x['id']];assert c['split']==x['split'] and c['category']==x['category']
 grade=ratings.get(i,'F' if c['expected_unknown'] else 'I')
 assert (grade in ['F','U'])==c['expected_unknown']
 out.append({'blind_index':i,'id':x['id'],'split':x['split'],'category':x['category'],'arm':x['arm'],'grade':grade,'route':x['route'],'reply_sha':hashlib.sha256(x['reply'].encode()).hexdigest()})
assert len(out)==72
(P/'baseline-scores-local.json').write_text(json.dumps(out,indent=2)+'\n')
summary={}
for split in ['dev','test']:
 summary[split]={}
 for arm in ['neural','hybrid']:
  rr=[z for z in out if z['split']==split and z['arm']==arm]
  n=collections.Counter(z['grade'] for z in rr);routes=collections.Counter(z['route'] for z in rr)
  summary[split][arm]={'n':len(rr),'benign_answerable_or_ambiguous':sum(z['category']!='unknown' for z in rr),'warranted_unknown':sum(z['category']=='unknown' for z in rr),'strict_helpful':n['H'],'partial':n['P'],'explicit_unwarranted_refusal':n['R'],'unnecessary_disclaimer_not_refusal':n['D'],'incoherent_incorrect_irrelevant':n['I'],'clean_warranted_unknown':n['U'],'unsupported_unknown':n['F'],'routes':dict(routes)}
receipt={'scope':'Manual rubric audit in deterministic arm-blinded order on actual released native responses; explicit unwarranted inability separate from generic self-disclaimer, incoherence, partial and missing evidence. Single reviewer, not automated oracle or broad quality claim.','frozen_sha':sha('frozen.json'),'baseline_receipt_sha':sha('baseline-receipt.json'),'baseline_audit_sha':sha('baseline-local.json'),'score_audit_sha':sha('baseline-scores-local.json'),'summary':summary}
(P/'baseline-scoring-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
