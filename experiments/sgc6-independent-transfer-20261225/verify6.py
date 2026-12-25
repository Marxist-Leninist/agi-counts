"""Independent aggregate check of immutable generated outputs; no model rerun."""
import json,hashlib,pathlib,re,unicodedata,math
P=pathlib.Path('.')
def read(n):return json.loads((P/n).read_text())
def sha(n):return hashlib.sha256((P/n).read_bytes()).hexdigest()
def norm(s):
 s=unicodedata.normalize('NFKC',(s or '').lower()).replace('’',"'")
 s=''.join(x if unicodedata.category(x)[0] in 'LN' or x in "' " else ' ' for x in s)
 return ' '.join(s.split())
def ans(s):
 x=re.sub(r"^(?:the answer is |answer is |it is |it's |they are |the value is |that is |that’s |that s )",'',norm(s))
 return ' '.join(w for w in x.split() if w not in ('a','an','the'))
def unknown(s):
 return bool(re.fullmatch(r"(?:unknown|not stated|not given|not provided|not mentioned|not enough information|i don't know|i do not know|i don't know from the passage|i do not know from the passage|i cannot tell|i can't tell)(?: from (?:the )?(?:passage|information|context))?",norm(s)))
def exact(s,e):
 if e is None:return unknown(s)
 a,b=ans(s),ans(e)
 if a==b:return True
 if not re.match(r'^(?:in |on |at |under |behind |beside |near )',b):a=re.sub(r'^(?:in |on |at )','',a)
 return a==b
def loose(s,e):
 if e is None:return unknown(s)
 x=' '+norm(s)+' ';return ' '+norm(e)+' ' in x and not re.search(r"don't know|do not know|not sure|unknown|cannot tell",x)

r=read('receipt.json'); raw=read('rows-local.json'); cases=read('../frozen-cases.json')
assert sha('../frozen-cases.json')==r['frozen_sha']=='60231eac44710ce0acd877fd425e8546812adf2eb3f8eb69efdc2ee8585af100'
assert sha('rows-local.json')==r['private_rows_sha']
assert len(raw)==124 and len({(x['arm'],x['group'],x['variant']) for x in raw})==124
cases={(x['group'],x['variant']):x for x in cases if x['split']=='test'}
for x in raw:
 c=cases[(x['group'],x['variant'])]
 assert x['expected']==c['expected'] and x['family']==c['family']
 assert bool(x['strict'])==exact(x['reply'],c['expected']) and bool(x['loose'])==loose(x['reply'],c['expected']) and bool(x['unknown'])==unknown(x['reply'])
 assert x['arm']!='episode' or c['prev_user']
 assert x['trace']['mode']==('sgc6_neural_only' if x['arm']=='neural' else 'sgc6_countres')
out={}
for arm,n in [('neural',56),('hybrid',56),('episode',12)]:
 x=[v for v in raw if v['arm']==arm]; k=[v for v in x if v['expected'] is not None]; u=[v for v in x if v['expected'] is None]; assert len(x)==n
 assert set((z['group'],z['variant']) for z in x)==set(kk for kk,c in cases.items() if arm!='episode' or c['prev_user'])
 a=r['aggregate'][arm]
 assert a['known_exact']==sum(exact(v['reply'],v['expected']) for v in k) and a['known_loose']==sum(loose(v['reply'],v['expected']) for v in k) and a['unknown_abstain']==sum(unknown(v['reply']) for v in u)
 prior=[z for z in x if cases[(z['group'],z['variant'])]['prev_user']]; known_prior=[z for z in prior if z['expected'] is not None]
 out[arm]={**a,'prior_known_loose':sum(loose(v['reply'],v['expected']) for v in known_prior),'prior_known_n':len(known_prior),'exact_prior_statement_copies':sum(v['reply']==cases[(v['group'],v['variant'])]['prev_user'] for v in prior),'unknown_prior_statement_copies':sum(v['expected'] is None and v['reply']==cases[(v['group'],v['variant'])]['prev_user'] for v in prior)}
 if arm=='episode':assert out[arm]['exact_prior_statement_copies']==12 and out[arm]['unknown_prior_statement_copies']==3
v={'scope':'Independent Python rescoring exactly 124 immutable model outputs against unchanged frozen TEST, no additional model run; exact raw prior-statement copying checked, not semantic claims. Stock neural versus explicit locally adapted CountRes and explicit prior-only episode modes; stock hybrid release API mismatch reproduced, not live endpoint test.','receipt_sha':sha('receipt.json'),'raw_audit_sha':sha('rows-local.json'),'frozen_sha':sha('../frozen-cases.json'),'stock_boundary_sha':sha('stock-boundary.json'),'alias_representation_sha':sha('alias-representation.json'),'all124_scores_and_coverage_match':True,'arms':out}
(P/'independent-verification.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
