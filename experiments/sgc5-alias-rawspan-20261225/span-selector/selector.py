"""Separate declared raw-span extraction with hidden answer offsets.
General lexical source/recency guard plus learned candidate scorer. Synthetic template
diagnostic only; not a native SGC5 route, not a free-form assistant.
"""
import re,math,json,hashlib,pathlib,random,collections as C,itertools,time,resource
P=pathlib.Path('.')
W=re.compile(r"[^\W_]+(?:[-_][^\W_]+)*",re.UNICODE)
S=re.compile(r'[^.!?;\n]+(?:[.!?;]|$)')
STOP=set('a an the to of in on at for and or is am are was were be been being with as what which who whom whose how where when why my your its his her their it this that these those me us please give tell identify name linked assigned value represents belongs belonging has have had reads read entry record recorded lists list set shows show uses use from by answer question does do s member information'.split())
LATEST={'last','latest','final','newest','recent'};CURRENT={'current','present','active'};PRIOR={'prior','previous','earlier','former'};TIME=LATEST|CURRENT|PRIOR|{'most'}
CUE=STOP|TIME|{'reads','lists','assigned','has','is','as','for','uses'}
def sha(b):return hashlib.sha256(b).hexdigest()
def stable(s):return int(sha(s.encode())[:16],16)
def words(s):return [x.group(0).lower() for x in W.finditer(s)]
def norm(s):return s.lower()
def query(q):
 qset=set(words(q));scope='latest' if qset&LATEST else 'current' if qset&CURRENT else 'prior' if qset&PRIOR else 'neutral'
 return qset-STOP-TIME,scope
def shape(s):
 if any(c.isdigit() for c in s):return 'alphanum' if any(c.isalpha() for c in s) else 'number'
 if s.isupper():return 'upper'
 if s.islower():return 'lower'
 return 'mixed'
def ctxword(s,core):
 w=s.lower()
 return 'CORE' if w in core else w if w in CUE else shape(s)
def candidates(r):
 core,scope=query(r['question']);records=[]
 for source in ('current','prior'):
  txt=r[source]
  assert len(txt.encode())<=32768
  for ordinal,m in enumerate(S.finditer(txt)):
   sentence=m.group(0);ts=list(W.finditer(sentence));terms={x.group(0).lower() for x in ts}
   if not ts:continue
   hit=len(core&terms);full=bool(core) and hit==len(core);records.append({'source':source,'ordinal':ordinal,'offset':m.start(),'sentence':sentence,'tokens':ts,'hit':hit,'full':full})
 matches={s:[x['ordinal'] for x in records if x['source']==s and x['full']] for s in ('current','prior')}
 out=[]
 for rec in records:
  src=rec['source'];ord=rec['ordinal'];ts=rec['tokens'];n=len(ts);txt=r[src];full=rec['full'];ms=matches[src]
  for i,t in enumerate(ts):
   a=rec['offset']+t.start();b=rec['offset']+t.end();c=t.group(0);ba=len(txt[:a].encode());bb=len(txt[:b].encode());assert txt.encode()[ba:bb].decode()==c and 0<=ba<bb<=len(txt.encode())
   ccore=c.lower() in core;cstop=c.lower() in CUE
   before=ts[i-1].group(0) if i else '';after=ts[i+1].group(0) if i+1<n else '';prev2=ts[i-2].group(0) if i>1 else '';next2=ts[i+2].group(0) if i+2<n else ''
   gap=rec['sentence'][ts[i-1].end():t.start()] if i else '';gap2=rec['sentence'][t.end():ts[i+1].start()] if i+1<n else ''
   dist=min((abs(i-j) for j,z in enumerate(ts) if z.group(0).lower() in core),default=99)
   lastmatch=bool(ms and ord==ms[-1]);firstmatch=bool(ms and ord==ms[0])
   f=[('scope',scope),('source',src),('scope_source',scope+':'+src),('hit',min(rec['hit'],4)),('full',int(full)),('core',int(ccore)),('stop',int(cstop)),('shape',shape(c)),('len',min(len(c)//2,5)),('position',min(4,int(5*i/max(1,n)))),('last_word',int(i==n-1)),('first_word',int(i==0)),('dist',min(6,dist)),('before',ctxword(before,core)),('after',ctxword(after,core)),('prev2',ctxword(prev2,core)),('next2',ctxword(next2,core)),('gap',gap.strip()[:3]),('gap2',gap2.strip()[:3]),('matches_cur',min(3,len(matches['current']))),('matches_prior',min(3,len(matches['prior']))),('scope_matches',scope+':'+str(min(3,len(ms)))),('last_match',int(lastmatch)),('scope_last',scope+':'+str(int(lastmatch))),('scope_first',scope+':'+str(int(firstmatch))),('full_noncore',str(int(full))+':'+str(int(not ccore and not cstop))),('position_shape',str(int(i==n-1))+':'+shape(c)),('source_full',src+':'+str(int(full)))]
   f=tuple(k+'='+str(v) for k,v in f)
   # Fixed direct lexical comparator. Does not inspect target text.
   lex=2.0*rec['hit']+2*full+1.2*(not ccore and not cstop)+.35*(i==n-1)-.25*min(dist,6)+.3*(shape(c)=='alphanum')-.7*ccore-.5*cstop
   if scope=='current':lex+=1.5*(src=='current')
   elif scope=='prior':lex+=1.5*(src=='prior')
   elif scope=='latest':lex+=1.0*lastmatch+.3*(src=='current')
   else:lex+=.25*(src=='current')
   out.append({'source':src,'record':ord,'start':ba,'end':bb,'text':c,'hit':rec['hit'],'full':full,'in_core':ccore,'in_stop':cstop,'scope':scope,'features':f,'lex':lex})
 return out,core,scope,matches
def exact(c,g):
 return c is not None and g['known'] and any(all(c[k]==a[k] for k in ('source','start','end','text')) for a in g['gold'])
class Count:
 def __init__(self):self.a=C.Counter();self.b=C.Counter();self.na=0.;self.nb=0.
 def update(self,fs,y,w):
  if y:self.na+=w;d=self.a
  else:self.nb+=w;d=self.b
  for f in fs:d[f]+=w
 def score(self,c):
  fs=c['features'];return sum(math.log((self.a[x]+.2)/(self.b[x]+.2))+math.log((self.nb+1)/(self.na+1)) for x in fs)/len(fs)
class Linear:
 def __init__(self):self.w=C.defaultdict(float);self.g=C.defaultdict(lambda:.1);self.bias=0.;self.bg=.1
 def score(self,c):return self.bias+sum(self.w[x] for x in c['features'])/math.sqrt(len(c['features']))
 def update(self,c,y,w):
  z=max(-30.,min(30.,self.score(c)));e=(1/(1+math.exp(-z))-y)*w;self.bg+=e*e;self.bias-=.3*e/math.sqrt(self.bg)
  g=e/math.sqrt(len(c['features']))
  for f in c['features']:
   gg=g+.0001*self.w[f];self.g[f]+=gg*gg;self.w[f]-=.3*gg/math.sqrt(self.g[f])
def rank(cs,score):
 if not cs:return None,-1e9,0.,'empty'
 z=sorted([(score(c),c) for c in cs],key=lambda x:(-x[0],-x[1]['lex'],x[1]['source'],x[1]['start']))
 # Distinct value margin: duplicate same exact source value does not create fake ambiguity.
 a,c=z[0];other=next((v for v,x in z[1:] if x['text']!=c['text']),a-10)
 return c,a,a-other,'unrestricted'
def guard_rank(cs,score,scope,matches):
 """Declared general source policy, not a learned claim: full query core evidence,
 requested source scope, explicit latest record, abstain conflicting neutral records."""
 eligible=[c for c in cs if c['full'] and not c['in_core'] and not c['in_stop']]
 if scope=='current':eligible=[c for c in eligible if c['source']=='current']
 elif scope=='prior':eligible=[c for c in eligible if c['source']=='prior']
 else:
  if any(c['source']=='current' for c in eligible):eligible=[c for c in eligible if c['source']=='current']
 if not eligible:return None,-1e9,0.,'no_matching_eligible_source'
 by=C.defaultdict(list)
 for c in eligible:by[(c['source'],c['record'])].append(c)
 if scope=='latest':
  last=max(k[1] for k in by);eligible=[c for c in eligible if c['record']==last]
 else:
  # Equal-scope matching records with conflicting best spans are unknown.
  winners=[rank(v,score)[0] for v in by.values()];vals={v['text'] for v in winners if v}
  if len(vals)>1:return None,-1e9,0.,'conflicting_evidence'
 c,s,margin,_=rank(eligible,score)
 return c,s,margin,'selected_source'
def evaluate(pred,lab,gate=(-1e10,-1e10)):
 out=C.Counter();fam={};reasons=C.Counter()
 for (c,s,m,why),g in zip(pred,lab):
  take=c is not None and s>=gate[0] and m>=gate[1];out['n']+=1;out['known']+=g['known'];out['unknown']+=not g['known'];reasons[why]+=1
  z=fam.setdefault(g['family'],C.Counter());z['n']+=1;z['known']+=g['known'];z['unknown']+=not g['known']
  if not take:out['abstained']+=1;z['abstained']+=1;out['unknown_correct']+=not g['known'];z['unknown_correct']+=not g['known'];continue
  out['answered']+=1;z['answered']+=1
  if exact(c,g):out['known_exact_offset']+=1;z['known_exact_offset']+=1
  else:out['wrong']+=1;z['wrong']+=1
  if g['known'] and c['text']==g['answer']:out['known_exact_text']+=1;z['known_exact_text']+=1
  if not g['known']:out['unknown_wrong']+=1;z['unknown_wrong']+=1
 return {**out,'known_exact_rate':out['known_exact_offset']/max(1,out['known']),'unknown_abstain_rate':out['unknown_correct']/max(1,out['unknown']),'coverage':out['answered']/max(1,out['n']),'selective_accuracy':out['known_exact_offset']/max(1,out['answered']),'by_family':{k:dict(v) for k,v in fam.items()},'guard_reasons':dict(reasons)}
def tune(pred,lab):
 a=sorted(x[1] for x in pred if x[0] is not None);b=sorted(x[2] for x in pred if x[0] is not None)
 cuts=lambda x:[-1e10]+([x[min(len(x)-1,int(len(x)*q))] for q in (.05,.1,.2,.4,.6,.8,.9,.95)] if x else [])+[1e10]
 best=None
 for t in itertools.product(cuts(a),cuts(b)):
  r=evaluate(pred,lab,t);key=(r.get('known_exact_offset',0)+r.get('unknown_correct',0)-2*r.get('wrong',0),r.get('known_exact_offset',0),r['selective_accuracy'])
  if best is None or key>best[0]:best=(key,t,r)
 return {'threshold':best[1],'dev':best[2],'utility':best[0][0]}
def verify_source(c,r):
 if c is None:return
 b=r[c['source']].encode();assert 0<=c['start']<c['end']<=len(b) and b[c['start']:c['end']].decode()==c['text']
def guard_resource():
 mem=int(next(x.split()[1] for x in open('/proc/meminfo') if x.startswith('MemAvailable:')))
 assert mem>2*1024**2 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<500000
manifest=json.loads((P/'frozen.json').read_text())
def load(split,kind):
 f=P/f'{split}-{kind}.json';b=f.read_bytes();assert sha(b)==manifest['files'][f.name];return json.loads(b)
def predict(rows,models):
 out={n:[] for n in models};count=0
 for r in rows:
  cs,core,scope,matches=candidates(r);count+=len(cs)
  for n,(score,guard) in models.items():
   z=guard_rank(cs,score,scope,matches) if guard else rank(cs,score);verify_source(z[0],r);out[n].append(z)
 return out,count
t0=time.monotonic();tr=load('train','inputs');tl=load('train','labels');assert [r['key'] for r in tr]==[g['key'] for g in tl]
count=Count();linear=Linear();ex=[];stats=C.Counter()
for r,g in zip(tr,tl):
 guard_resource();cs,*_=candidates(r);pos=[c for c in cs if exact(c,g)];neg=[c for c in cs if not exact(c,g)];stats['n']+=1;stats['known']+=g['known'];stats['gold_present']+=bool(pos);stats['candidates']+=len(cs)
 assert not g['known'] or pos,'synthetic target candidate missing'
 neg=sorted(neg,key=lambda c:(-c['lex'],c['start']));rng=random.Random(stable(r['key']));neg=neg[:16]+rng.sample(neg[16:],min(16,len(neg[16:])))
 ee=[]
 for y,arr in ((1,pos),(0,neg)):
  for c in arr:
   w=1/max(1,len(arr));count.update(c['features'],y,w);ee.append((c,y,w))
 ex.append(ee)
for epoch in range(8):
 order=list(range(len(ex)));random.Random(920+epoch).shuffle(order)
 for i in order:
  ee=ex[i][:];random.Random(120+epoch+i).shuffle(ee)
  for c,y,w in ee:linear.update(c,y,w)
models={'lexical':(lambda c:c['lex'],False),'count-learned':(count.score,False),'linear-learned':(linear.score,False),'guarded-lexical':(lambda c:c['lex'],True),'guarded-linear':(linear.score,True)}
dv=load('dev','inputs');dl=load('dev','labels');dp,dc=predict(dv,models)
sel={n:tune(p,dl) for n,p in dp.items()};(P/'dev-selection.json').write_text(json.dumps(sel,indent=2)+'\n')
# Primary declared learned selector; lexical guard remains matched control. Test only after seal.
ss=sha((P/'dev-selection.json').read_bytes());print('DEV SEALED',ss,{n:(s['dev'].get('known_exact_offset',0),s['dev'].get('wrong',0),s['threshold']) for n,s in sel.items()},flush=True)
te=load('test','inputs');tlab=load('test','labels');tp,tc=predict(te,models)
test={n:{'unguarded_threshold':evaluate(p,tlab),'dev_calibrated':evaluate(p,tlab,sel[n]['threshold'])} for n,p in tp.items()}
# Audit all actual byte selections on original TEST inputs, no gold values injected.
audit=[]
for n,p in tp.items():
 for r,g,z in zip(te,tlab,p):
  c=z[0];verify_source(c,r)
  take=c is not None and z[1]>=sel[n]['threshold'][0] and z[2]>=sel[n]['threshold'][1]
  audit.append({'key':r['key'],'arm':n,'span':{k:c[k] for k in ('source','start','end','text')} if c else None,'emitted':bool(take),'strict':bool(take and exact(c,g)),'reason':z[3]})
(P/'local-span-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
# Fresh value substitutions use evaluator gold offsets only to construct a NEW test input.
# The model receives only changed raw source, never offsets/labels.
known=[(r,g) for r,g in zip(te,tlab) if g['known']][:60];changed=[];cl=[];orig=[];ol=[];mutq=[];ml=[]
for r,g in known:
 rr={**r};answer=g['answer'];rng=random.Random(stable(g['key']));nv=''.join(rng.choice('xYzQw9') for _ in answer)
 while nv==answer or nv in r['current'] or nv in r['prior']:nv=''.join(rng.choice('kMzRt8') for _ in answer)
 assert len(nv.encode())==len(answer.encode())
 gg=[]
 for s in ('current','prior'):
  b=bytearray(rr[s].encode())
  for a in g['gold']:
   if a['source']==s:assert b[a['start']:a['end']].decode()==answer;b[a['start']:a['end']]=nv.encode();gg.append({**a,'text':nv})
  rr[s]=b.decode()
 changed.append(rr);cl.append({**g,'answer':nv,'gold':gg});orig.append(r);ol.append(g)
 q={**r,'question':r['question'].replace(g['entity'],'Unmentioned'+str(stable(g['key'])))}
 assert q['question']!=r['question']
 mutq.append(q);ml.append({**g,'known':False,'answer':None,'gold':[]})
control={}
for name,rows,labels in [('original',orig,ol),('changed_value',changed,cl),('absent_entity_query',mutq,ml)]:
 pp,_=predict(rows,{'guarded-linear':models['guarded-linear'],'guarded-lexical':models['guarded-lexical']});control[name]={n:evaluate(p,labels,sel[n]['threshold']) for n,p in pp.items()}
 if name=='original':op=pp
 if name=='changed_value':control['changed_both_correct']={n:sum(exact(a[0],g) and exact(b[0],h) and a[1]>=sel[n]['threshold'][0] and a[2]>=sel[n]['threshold'][1] and b[1]>=sel[n]['threshold'][0] and b[2]>=sel[n]['threshold'][1] for a,b,g,h in zip(op[n],pp[n],ol,cl)) for n in pp}
# Independent raw word position range for near/over cap controls.
positions={}
for f in ('near_cap','over_cap'):
 z=[]
 for r,g in zip(te,tlab):
  if g['family']==f:
   a=g['gold'][0];z.append(len(words(r[a['source']].encode()[:a['start']].decode()))+1)
 positions[f]={'n':len(z),'min_word_1indexed':min(z),'max_word_1indexed':max(z),'over64':sum(x>64 for x in z)}
report={'scope':'Declared synthetic raw span selector with explicit separate question/current/prior input; exact byte-offset extraction, generic source/recency/conflict guard and learned scorer. No original alias fixtures or live SGC5 integration. Not general language understanding.','frozen_sha':sha((P/'frozen.json').read_bytes()),'dev_selection_sha':ss,'training':dict(stats),'training_examples':sum(len(x) for x in ex),'feature_entries':{'count':len(count.a)+len(count.b),'linear':len(linear.w)},'dev':sel,'test':test,'controls':control,'raw_word_positions':positions,'candidate_counts':{'dev':dc,'test':tc},'span_audit_sha':sha((P/'local-span-audit.json').read_bytes()),'wall_s':time.monotonic()-t0,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
(P/'receipt.json').write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE',sha((P/'receipt.json').read_bytes()),flush=True)
