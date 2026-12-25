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
cases=read('frozen-cases.json');d=read('dev-local-outputs.json');t=read('test-local-outputs.json');o=read('receipt.json');r=read('corrected-receipt.json');p=read('parity-receipt.json')
assert sha('frozen-cases.json')=='60231eac44710ce0acd877fd425e8546812adf2eb3f8eb69efdc2ee8585af100'
assert r['correction']['original_receipt_sha256']==sha('receipt.json')
assert all(x['q_exact'] and x['dot_exact'] and x['independent_dot'] and x['argmax_exact'] and x['prob_max_abs']<1e-6 for x in p['results'])
arms=('sgc4-v1','sgc5-beta0','sgc5-beta8');by={(x['group'],x['variant']):x for x in cases}
assert len(d)==16*3 and len(t)==56*3 and len({(x['split'],x['group'],x['variant'],x['arm']) for x in d+t})==72*3
for x in d+t:
 c=by[(x['group'],x['variant'])];assert x['split']==c['split'] and x['expected']==c['expected']
 assert bool(x['strict'])==exact(x['reply'],x['expected'])
 assert bool(x['loose'])==loose(x['reply'],x['expected'])
 assert bool(x['native_unknown'])==unknown(x['reply'])
def jaccard(a,b):return len(set(a)&set(b))/max(1,len(set(a)|set(b)))
out={}
for arm in arms:
 x=[v for v in t if v['arm']==arm];known=[v for v in x if v['expected'] is not None];unk=[v for v in x if v['expected'] is None];assert len(known)==42 and len(unk)==14
 native=r['test'][arm]['native'];assert native==o['test'][arm]['native']
 assert native['known_exact']==sum(exact(v['reply'],v['expected']) for v in known) and native['known_loose']==sum(loose(v['reply'],v['expected']) for v in known) and native['unknown_abstain']==sum(unknown(v['reply']) for v in unk)
 g={}
 for z in x:g.setdefault(z['group'],{})[z['variant']]=z
 pp=r['test'][arm]['pairs'];assert pp==o['test'][arm]['pairs']
 direct_para=sum(a['direct']['strict'] and a['paraphrase']['strict'] for a in g.values());direct_changed=sum(a['direct']['strict'] and a['changed']['strict'] and ans(a['direct']['reply'])!=ans(a['changed']['reply']) for a in g.values())
 assert pp['both_direct_paraphrase_correct']==direct_para and pp['both_original_changed_correct']==direct_changed
 assert pp['unchanged_wrong_reply_on_changed_value']==sum(ans(a['direct']['reply'])==ans(a['changed']['reply']) and not a['changed']['strict'] for a in g.values())
 for k in ('paraphrase','changed','unknown'):assert math.isclose(pp['mean_top3_jaccard_'+k],sum(jaccard(a['direct']['top3'],a[k]['top3']) for a in g.values())/len(g),abs_tol=1e-12)
 gate=r['dev'][arm]['best']['gate']
 if arm=='sgc4-v1':
  assert gate['margin']==1e9 and r['test'][arm]['external_gate']['answered']==0 and r['test'][arm]['external_gate']['unknown_abstain']==14
 else:
  taken=[z for z in x if z['sMax']>=gate['score'] and z['margin']>=gate['margin'] and not z['native_unknown']]
  assert len(taken)==r['test'][arm]['external_gate']['answered']
  assert sum(z['expected'] is None for z in taken)==r['test'][arm]['external_gate']['unknown_wrong']
 out[arm]={'known':len(known),'strict':native['known_exact'],'loose':native['known_loose'],'clean_unknown':native['unknown_abstain'],'pair_exact':direct_para,'changed_pair_exact':direct_changed,'external_emitted':r['test'][arm]['external_gate']['answered']}
v={'scope':'Independent Python re-score of all216 immutable Node generated replies with exact fixture alignment, actual parity, native aggregate and pair cross-check; no additional model execution','original_sha':sha('receipt.json'),'corrected_sha':sha('corrected-receipt.json'),'frozen_sha':sha('frozen-cases.json'),'dev_outputs_sha':sha('dev-local-outputs.json'),'test_outputs_sha':sha('test-local-outputs.json'),'checked_outputs':len(d)+len(t),'all_scoring_and_pair_counts_match':True,'parity_cases':len(p['results']),'test':out}
(P/'independent-verification.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
