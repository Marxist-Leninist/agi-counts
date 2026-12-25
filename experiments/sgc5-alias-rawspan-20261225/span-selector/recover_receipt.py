"""Recover actual persisted untouched TEST outputs after transport stop.
No learned-model retraining, no TEST generation replay. Only deterministic
guarded lexical controls reconstructed from code on altered inputs.
"""
import json,pathlib,hashlib,collections as C,random,re
P=pathlib.Path('.')
def read(n):return json.loads((P/n).read_text())
def sha(n):return hashlib.sha256((P/n).read_bytes()).hexdigest()
M=read('frozen.json');assert sha('frozen.json')=='003f413a6d233e986688787b0f8b3c9fdc6f3446a23d50a02382785d392edeb4'
for n,h in M['files'].items():assert sha(n)==h
sel=read('dev-selection.json');assert sha('dev-selection.json')=='21b691d052f2db1f4f12fcf3d996b84e5f06af0de64f51e6e853af8501499ff3'
assert sha('local-span-audit.json')=='00576410a926d349476718493fd46a24d59b5c468199bdad4b9f902579f6ce3e'
inputs=read('test-inputs.json');labels=read('test-labels.json');raw=read('local-span-audit.json')
assert len(inputs)==len(labels)==264 and len(raw)==1320
by={r['key']:(r,g) for r,g in zip(inputs,labels)};arms=('lexical','count-learned','linear-learned','guarded-lexical','guarded-linear')
assert len({(x['arm'],x['key']) for x in raw})==1320 and all(x['key'] in by and x['arm'] in arms for x in raw)
def exact(c,g):return c is not None and g['known'] and any(all(c[k]==a[k] for k in ('source','start','end','text')) for a in g['gold'])
def source(c,r):
 if c is None:return
 b=r[c['source']].encode();assert 0<=c['start']<c['end']<=len(b) and b[c['start']:c['end']].decode()==c['text']
def aggregate(rows,calibrated=True):
 z=C.Counter();fam={};reasons=C.Counter()
 for x in rows:
  r,g=by[x['key']];c=x['span'];source(c,r);take=bool(c is not None and (x['emitted'] if calibrated else True))
  if calibrated:assert x['strict']==bool(take and exact(c,g))
  else:assert x['strict']==bool(x['emitted'] and exact(c,g))
  z['n']+=1;z['known']+=g['known'];z['unknown']+=not g['known'];reasons[x['reason']]+=1
  f=fam.setdefault(g['family'],C.Counter());f['n']+=1;f['known']+=g['known'];f['unknown']+=not g['known']
  if not take:
   z['abstained']+=1;f['abstained']+=1;z['unknown_correct']+=not g['known'];f['unknown_correct']+=not g['known'];continue
  z['answered']+=1;f['answered']+=1
  if exact(c,g):z['known_exact_offset']+=1;f['known_exact_offset']+=1
  else:z['wrong']+=1;f['wrong']+=1
  if g['known'] and c['text']==g['answer']:z['known_exact_text']+=1;f['known_exact_text']+=1
  if not g['known']:z['unknown_wrong']+=1;f['unknown_wrong']+=1
 return {**z,'known_exact_rate':z['known_exact_offset']/max(1,z['known']),'unknown_abstain_rate':z['unknown_correct']/max(1,z['unknown']),'coverage':z['answered']/max(1,z['n']),'selective_accuracy':z['known_exact_offset']/max(1,z['answered']),'by_family':{k:dict(v) for k,v in fam.items()},'guard_reasons':dict(reasons)}
test={}
for n in arms:
 a=[x for x in raw if x['arm']==n];test[n]={'unthresholded':aggregate(a,False),'dev_calibrated':aggregate(a,True)}
# Audit learned/deterministic matched guarded selector agreement.
gl={x['key']:x for x in raw if x['arm']=='guarded-lexical'};gn={x['key']:x for x in raw if x['arm']=='guarded-linear'}
agreement=sum(gl[k]['emitted']==gn[k]['emitted'] and gl[k]['span']==gn[k]['span'] for k in gl)
# Load only pure candidate/rule definitions from original source, no training/evaluation entrypoint.
src=(P/'selector.py').read_text();prefix=src[:src.index('manifest=json.loads((P/')]
namespace={'__file__':str(P/'selector.py')};exec(compile(prefix,'selector-prefix-only','exec'),namespace)
evaluate=namespace['evaluate'];words=namespace['words']
def predict(rows,models):
 out={n:[] for n in models};count=0
 for r in rows:
  cs,core,scope,matches=namespace['candidates'](r);count+=len(cs)
  for n,(score,guard) in models.items():
   z=namespace['guard_rank'](cs,score,scope,matches) if guard else namespace['rank'](cs,score);source(z[0],r);out[n].append(z)
 return out,count
known=[(r,g) for r,g in zip(inputs,labels) if g['known']][:60];changed=[];cl=[];orig=[];ol=[];mutq=[];ml=[]
for r,g in known:
 rr={**r};answer=g['answer'];rng=random.Random(int(hashlib.sha256(g['key'].encode()).hexdigest()[:16],16));nv=''.join(rng.choice('xYzQw9') for _ in answer)
 while nv==answer or nv in r['current'] or nv in r['prior']:nv=''.join(rng.choice('kMzRt8') for _ in answer)
 assert len(nv.encode())==len(answer.encode());gg=[]
 for s in ('current','prior'):
  b=bytearray(rr[s].encode())
  for a in g['gold']:
   if a['source']==s:assert b[a['start']:a['end']].decode()==answer;b[a['start']:a['end']]=nv.encode();gg.append({**a,'text':nv})
  rr[s]=b.decode()
 changed.append(rr);cl.append({**g,'answer':nv,'gold':gg});orig.append(r);ol.append(g)
 q={**r,'question':r['question'].replace(g['entity'],'Unmentioned'+str(int(hashlib.sha256(g['key'].encode()).hexdigest()[:16],16)))}
 assert q['question']!=r['question'];mutq.append(q);ml.append({**g,'known':False,'answer':None,'gold':[]})
model={'guarded-lexical':(lambda c:c['lex'],True)};gate=sel['guarded-lexical']['threshold'];control={};outp={}
for name,rows,labs in [('original',orig,ol),('changed_value',changed,cl),('absent_entity_query',mutq,ml)]:
 pp,_=predict(rows,model);p=pp['guarded-lexical'];outp[name]=p;control[name]=evaluate(p,labs,gate)
 if name=='original':
  for r,z in zip(rows,p):
   c=z[0];f={k:c[k] for k in ('source','start','end','text')} if c else None;emit=c is not None and z[1]>=gate[0] and z[2]>=gate[1]
   assert f==gl[r['key']]['span'] and emit==gl[r['key']]['emitted'],'guarded lexical original changed'
control['changed_both_correct']=sum(exact(a[0],g) and exact(b[0],h) and a[1]>=gate[0] and a[2]>=gate[1] and b[1]>=gate[0] and b[2]>=gate[1] for a,b,g,h in zip(outp['original'],outp['changed_value'],ol,cl))
positions={}
for f in ('near_cap','over_cap'):
 z=[]
 for r,g in zip(inputs,labels):
  if g['family']==f:
   a=g['gold'][0];z.append(len(words(r[a['source']].encode()[:a['start']].decode()))+1)
 positions[f]={'n':len(z),'min_word_1indexed':min(z),'max_word_1indexed':max(z),'over64':sum(x>64 for x in z)}
receipt={'scope':'Recovered actual immutable untouched TEST span audit from interrupted run; independent strict UTF8 byte-offset and calibrated-score output verification, all1320 arm-row selections checked. No learned model rerun. Separately deterministic guarded lexical control only, original subset exactly matched; interrupted learned-model changed controls not recovered. Synthetic separate question/current/prior source-span task not native SGC5 or general intelligence.','frozen_sha':sha('frozen.json'),'dev_selection_sha':sha('dev-selection.json'),'selector_source_sha':sha('selector.py'),'audit_sha':sha('local-span-audit.json'),'checked_spans':len(raw),'test':test,'guarded_lexical_linear_exact_selection_agreement':agreement,'matched_guarded_lexical_controls':control,'raw_word_positions':positions,'training_scope':'Original observed training528 source tasks, DEV132, same deterministic rules and learned rankers, test264. Process interrupted after complete audit before final receipt; exact training time and learned additional controls unavailable.'}
(P/'recovered-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print('RECOVERED',sha('recovered-receipt.json'),'agreement',agreement)
for n,x in test.items():
 a=x['dev_calibrated'];print(n,a.get('known_exact_offset',0),a.get('unknown_correct',0),a.get('wrong',0),a.get('answered',0))
print('controls',[(k,(v.get('known_exact_offset',0),v.get('unknown_correct',0),v.get('wrong',0))) if isinstance(v,dict) else (k,v) for k,v in control.items()],'positions',positions)
