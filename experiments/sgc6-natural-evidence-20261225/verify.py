"""Independent exact readback/offset/score audit of fixed outputs, not model re-execution."""
import pathlib,json,hashlib,re,collections,math
P=pathlib.Path('.')
def read(n):return json.loads((P/n).read_text())
def sha(n):return hashlib.sha256((P/n).read_bytes()).hexdigest()
f=read('frozen.json');r=read('ranker-receipt.json');c=read('capture-receipt.json');dv=read('dev-selection.json')
assert sha('frozen.json')==r['frozen_sha']==c['frozen_sha'] and sha('capture-receipt.json')==r['capture_sha']
assert sha('dev-selection.json')==r['dev_sha'] and sha('test-predictions-local.json')==r['test_pred_sha']
assert sha('test-audit-local.json')==r['test_audit_sha'] and sha('swap-audit-local.json')==r['swap_audit_sha']
for a in f['dataset']['assets']:assert sha(a['file'])==a['sha256'] and (P/a['file']).stat().st_size==a['bytes']
assert len({a['title'].casefold() for a in f['articles']})==len({a['context_sha'] for a in f['articles']})==36
ids={}
for i,a in enumerate(f['articles']):
 raw=a['context'].encode('utf8');assert hashlib.sha256(raw).hexdigest()==a['context_sha']
 for q in a['questions']:
  assert q['id'] not in ids; ids[q['id']]=(i,q)
  for st,en,txt in q['gold']:assert raw[st:en].decode('utf8')==txt
 assert sum(bool(q['gold']) for q in a['questions'])==2
 for m in [c['manifest'][i]['context'],*c['manifest'][i]['questions']]:
  assert sha(m['file'])==m['sha256'] and (P/m['file']).stat().st_size==m['bytes']==m['shape'][0]*288*4
assert len(ids)==144
# Reconstruct candidates independently from UTF-8 source offsets and word sequence endpoints.
spans={}
for i,a in enumerate(f['articles']):
 s=a['context']; w=[(len(s[:m.start()].encode()),len(s[:m.end()].encode())) for m in re.finditer(r"\w+(?:['’\-]\w+)*",s,re.UNICODE)]
 spans[i]=set((st,e) for k,(st,_) in enumerate(w) for _,e in w[k:k+8] if e-st<=100)
for arm,x in r['heads'].items():assert sha('head-'+arm+'.npz')==x['file_sha']
arms=set(r['results'])
def verify_rows(rows,split,swap=False):
 counts=collections.Counter()
 for x in rows:
  i,q=ids[x['qid']];assert i==x['i'] and f['articles'][i]['split']==split and x['arm'] in arms
  target=x['target'];st,en=x['start'],x['end'];raw=f['articles'][target]['context'].encode();ans=raw[st:en].decode('utf8')
  assert (st,en) in spans[target] and len(spans[target])==x['num_candidates'] and hashlib.sha256(ans.encode()).hexdigest()==x['answer_sha']
  if not swap:
   assert target==i and x['known']==bool(q['gold']) and x['exact']==any(st==u and en==v for u,v,_ in q['gold'])
   assert x['text_exact']==any(ans.casefold()==z.casefold() for _,_,z in q['gold'])
   assert x['ceiling']==any((u,v) in spans[i] for u,v,_ in q['gold'])
  else:
   assert target!=i and bool(q['gold']) and x['swap_gold_absent']==all(z.encode().lower() not in raw.lower() for _,_,z in q['gold'])
  counts[(x['qid'],x['arm'])]+=1
 assert max(counts.values())==1
 return len(rows)
dev=read('dev-local.json');test=read('test-audit-local.json');swap=read('swap-audit-local.json')
assert verify_rows(dev,'dev')==128 and verify_rows(test,'test')==128 and verify_rows(swap,'test',True)==64
assert [{k:z[k] for k in x} for x,z in zip(read('test-predictions-local.json'),test)]==read('test-predictions-local.json')
def agg(rr,t):
 known=[x for x in rr if x['known']];unknown=[x for x in rr if not x['known']];em=[x for x in rr if x['score']>=t]
 o={'n':len(rr),'known':len(known),'unknown':len(unknown),'candidate_ceiling':sum(x['ceiling'] for x in known),'top1_exact':sum(x['exact'] for x in known),'top1_text_exact':sum(x['text_exact'] for x in known),'emitted':len(em),'correct_emitted':sum(x['exact'] for x in em),'wrong_known_emitted':sum(x['known'] and not x['exact'] for x in em),'false_unknown_emitted':sum(not x['known'] for x in em),'clean_unknown':sum(x['score']<t for x in unknown),'known_abstain':sum(x['score']<t for x in known)}
 o['precision']=o['correct_emitted']/max(1,o['emitted']);o['coverage']=o['emitted']/max(1,o['n']);o['utility']=o['correct_emitted']+o['clean_unknown']-o['wrong_known_emitted']-o['false_unknown_emitted'];return o
for arm in arms:
 rr=[x for x in test if x['arm']==arm];d=[x for x in dev if x['arm']==arm];sw=[x for x in swap if x['arm']==arm and x['swap_gold_absent']]
 t=dv[arm]['threshold'];a=r['results'][arm]
 assert a['test_raw']==agg(rr,-1e99) and a['test_calibrated']==agg(rr,t)
 assert dv[arm]['dev']==agg(d,t)
 ts=[-1e99]+sorted(set(x['score'] for x in d))+[1e99]
 assert t==max(ts,key=lambda y:(agg(d,y)['utility'],agg(d,y)['correct_emitted'],agg(d,y)['precision']))
 assert a['counterfactual_wrong_article_gold_absent_n']==len(sw) and a['counterfactual_false_admission']==sum(x['score']>=t for x in sw)
 pos=[x['score'] for x in rr if x['known']];neg=[x['score'] for x in rr if not x['known']]
 auc=sum((u>v)+.5*(u==v) for u in pos for v in neg)/(len(pos)*len(neg))
 assert math.isclose(auc,a['answerability_auc'],abs_tol=1e-12)
 negated=[x for x in rr if not x['known'] and re.search(r'\b(?:not|never|except|without|no|none)\b',ids[x['qid']][1]['question'],re.I)]
 assert len(negated)==a['natural_negated_surface_impossible_n'] and sum(x['score']>=t for x in negated)==a['negated_false_admission']
v={'scope':'Independent Python exact public dataset hashes, 36 article/context disjointness, 144 gold offset checks, 180 actual capture file hashes, independent word-span candidate enumeration, all 128 DEV and128 TEST outputs and64 no-match control outputs, DEV-only thresholds and raw/calibrated metrics/AUC rechecked. No new model inference or training.','frozen_sha':sha('frozen.json'),'capture_sha':sha('capture-receipt.json'),'ranker_receipt_sha':sha('ranker-receipt.json'),'dev_sha':sha('dev-selection.json'),'test_pred_sha':sha('test-predictions-local.json'),'checked_article_groups':36,'checked_questions':144,'checked_capture_files':180,'checked_dev_rows':128,'checked_test_rows':128,'checked_counterfactual_rows':64,'passed':True}
(P/'independent-verification.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
