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

f=read('frozen.json'); c={(x['split'],x['group'],x['kind']):x for x in f['cases']}
r=read('selector-receipt.json'); raw=read('selector-local-audit.json')
assert len(raw)==132 and len(c)==132 and len({(x['split'],x['group'],x['kind']) for x in raw})==132
assert sha('frozen.json')==r['frozen_sha'] and sha('selector-local-audit.json')==r['raw_audit_sha']
for x in raw:
 case=c[(x['split'],x['group'],x['kind'])];assert x['gold']==case['gold'] and x['expected']==case['expected']
 if x['rule'] is not None:assert 1<=x['rule']<=len(case['facts'])
 for arm in ('old','current'):
  assert all(1<=v['id']<=len(case['facts']) for v in x[arm])
def aggregate(rows,arm):
 z={'total':len(rows),'known':0,'unknown':0,'selected_correct':0,'selected_wrong':0,'known_abstain':0,'unknown_abstain':0,'false_admission':0,'wrong_support_in_mix':0,'emitted':0}
 for x in rows:
  ids=([x['rule']] if x['rule'] is not None else []) if arm=='rule' else [v['id'] for v in x[arm]]
  g=x['gold'];s=ids[0] if ids else None
  z['known']+=g is not None;z['unknown']+=g is None;z['emitted']+=s is not None;z['wrong_support_in_mix']+=any(i!=g for i in ids)
  if g is not None:z['selected_correct']+=s==g;z['selected_wrong']+=s is not None and s!=g;z['known_abstain']+=s is None
  else:z['unknown_abstain']+=s is None;z['false_admission']+=s is not None
 return z
for split in ('regression','dev','test'):
 rows=[x for x in raw if x['split']==split]
 for arm in ('old','current','rule'):
  assert aggregate(rows,arm)==r['arms'][split][arm]
  for k in r['arms'][split]['by_kind']:assert aggregate([x for x in rows if x['kind']==k],arm)==r['arms'][split]['by_kind'][k][arm]
a=read('ablation-receipt.json'); outputs=read('ablation-local-audit.json')
assert sha('ablation-local-audit.json')==a['audit_sha'] and a['frozen_sha']==sha('frozen.json')
assert len(outputs)==48 and len({(x['group'],x['kind'],x['arm']) for x in outputs})==48
arms=['none','text','sparse','both','both_extra','stock_coupled']
for x in outputs:
 case=c[('test',x['group'],x['kind'])];assert x['gold']==case['gold'] and x['expected']==case['expected']
 assert bool(x['strict'])==exact(x['reply'],x['expected']) and bool(x['loose'])==loose(x['reply'],x['expected'])
 assert all(1<=i<=len(case['facts']) for i in x['text_ids']+x['sparse_ids'])
 if x['arm']!='stock_coupled':assert x['prompt_tokens']<=180 and len(x['generated_ids'])<=x['max_new']<=84
for arm in arms:
 rr=[x for x in outputs if x['arm']==arm]; assert set((x['group'],x['kind']) for x in rr)==set(map(tuple,f['ablation']))
 k=[x for x in rr if x['expected'] is not None];u=[x for x in rr if x['expected'] is None];q=a['aggregate'][arm]
 assert q['known_exact']==sum(exact(x['reply'],x['expected']) for x in k) and q['known_loose']==sum(loose(x['reply'],x['expected']) for x in k) and q['clean_unknown']==sum(unknown(x['reply']) for x in u)
 for field in ('text','sparse'):
  assert q['unsupported_'+field+'_insert']==sum(any(i!=x['gold'] for i in x[field+'_ids']) for x in rr)
  assert q['supported_'+field+'_insert']==sum(x['gold'] is not None and x['gold'] in x[field+'_ids'] for x in rr)
 denied=[x for x in outputs if x['arm']=='none' and x['accepted'] is None]
 for x in denied:
  if arm!='stock_coupled':assert x['generated_ids']==next(v['generated_ids'] for v in rr if (v['group'],v['kind'])==(x['group'],x['kind']))
assert len(denied)==a['all_no_admission_exact_token_parity']
adv=read('adversarial-receipt.json'); af=read('adversarial-frozen.json');assert sha('adversarial-frozen.json')==adv['fixture_sha']
assert len(af)==len(adv['rows'])==9 and all(x['gold']==y['gold'] and x['kind']==y['kind'] for x,y in zip(af,adv['rows']))
assert adv['correct']==sum(x['gold']==x['selected'] for x in adv['rows'])
v={'scope':'Independent Python recomputation of immutable 132 selector rows, 48 actual Q4 answers and exact unsupported-admission token parity, and 9 adversarial row labels. No additional model generation.','frozen_sha':sha('frozen.json'),'selector_receipt_sha':sha('selector-receipt.json'),'selector_audit_sha':sha('selector-local-audit.json'),'ablation_receipt_sha':sha('ablation-receipt.json'),'ablation_audit_sha':sha('ablation-local-audit.json'),'adversarial_receipt_sha':sha('adversarial-receipt.json'),'all_checked':True,'selector_rows':len(raw),'generation_rows':len(outputs),'adversarial_rows':len(af),'no_admission_token_parity_cases':len(denied)}
(P/'independent-verification.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
