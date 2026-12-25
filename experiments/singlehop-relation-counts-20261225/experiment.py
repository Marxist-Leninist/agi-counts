"""Supervised local single-hop span extraction, source-evidence provenance.
Counts likelihood ratio versus equally featured small learned linear ranker.
Not multi-hop AGI or a chat model.
"""
import collections as C,math,re,json,pathlib,hashlib,random,time,resource,itertools,zlib,array
P=pathlib.Path(__file__).parent
W=re.compile(r"[^\W_]+(?:['’-][^\W_]+)*",re.UNICODE)
SENT=re.compile(r'[^.!?\n]+(?:[.!?]|$)')
STOP=set('a an the of in on for to by and or with from as at is are was were be been being has have had did do does this that these those which who what where when how whose whom it he she they them their his her its there then than after before into through about called name known also first second most one two three many same all some other not but'.split())
ART={'a','an','the'};PREP={'of','the','de','van','von','da','di','and','in','la','le','al','del'}
def sha(b):return hashlib.sha256(b).hexdigest()
def words(s):return [x.group(0).casefold() for x in W.finditer(str(s))]
def norm(s):return ' '.join(x for x in words(s) if x not in ART)
def content(s):return set(words(s))-STOP
def stable(s):return int(sha(s.encode())[:16],16)
def bins(x,edges):return sum(x>=z for z in edges)
def type_of(s):
 if re.search(r'\d',s):return 'number'
 if any(x and x[0].isupper() for x in s.split()):return 'name'
 return 'common'
def qtype(q):
 t=words(q)
 if not t:return 'other'
 if t[0] in ('who','whom','whose'):return 'person'
 if t[0]=='when' or any(x in t[:5] for x in ('year','date','month')):return 'time'
 if t[0]=='where' or any(x in t[:5] for x in ('country','city','place','location','state')):return 'place'
 if t[:2]==['how','many']:return 'number'
 if t[0]=='which':return 'which'
 return 'other'
def compat(qt,tp):return int(qt in ('time','number') and tp=='number' or qt in ('place','person') and tp=='name' or qt in ('other','which'))
def idf_train(rows):
 c=C.Counter();n=0
 for r in rows:
  for p in r['paragraphs']:n+=1;c.update(content(p['title']+' '+p['text']))
 return {w:math.log((n+1)/(x+1))+1 for w,x in c.items()}
def ov(a,b,idf):
 return sum(idf.get(w,4.) for w in a&b)/max(.001,sum(idf.get(w,4.) for w in a))
def exact(c,g):return bool(c and g['known'] and c['norm']==norm(g['answer']))
def f1(a,b):
 x=C.Counter(norm(a).split());y=C.Counter(norm(b).split());n=sum((x&y).values())
 return 2*n/(sum(x.values())+sum(y.values())) if n else 0.
def has(h,n):
 a=words(h);b=words(n)
 return bool(b and any(a[i:i+len(b)]==b for i in range(len(a)-len(b)+1)))
def extract(r,idf,maxcand=1200):
 q=r['question'];qw=content(q);qt=qtype(q);occ={}
 for p in r['paragraphs']:
  para=p['text'];title=p['title'];pv=ov(qw,content(title+' '+para),idf);tv=ov(qw,content(title),idf)
  # Include exact title as source text, distinct location flag.
  sources=[('title',title,0,0)]+[('text',m.group(0),m.start(),i+1) for i,m in enumerate(SENT.finditer(para))]
  for field,s,offset,si in sources:
   ts=list(W.finditer(s));sw=[m.group(0).casefold() for m in ts];sv=ov(qw,set(sw)-STOP,idf);qpos=[i for i,x in enumerate(sw) if x in qw]
   for i,m in enumerate(ts):
    if sw[i] in STOP or len(sw[i])<2 and not sw[i].isdigit():continue
    for j in range(i+1,min(len(ts),i+6)+1):
     start=m.start();end=ts[j-1].end();surface=s[start:end];tail=sw[j-1]
     if tail in STOP:continue
     if re.search(r'[.!?;:\n]',surface) or len(surface)>90:break
     nw=j-i;tp=type_of(surface)
     if nw>=4 and tp=='common':continue
     # All eligible spans are exact contiguous source character substrings.
     k=norm(surface)
     if not k:continue
     d=min((min(abs(i-z),abs(j-1-z)) for z in qpos),default=64)
     left=sw[max(0,i-6):i];right=sw[j:min(len(sw),j+6)]
     contained=int(has(q,surface));cap=compat(qt,tp)
     lex=2.5*sv+1.2*pv+.9*tv+.3*cap-.045*min(d,20)-1.0*contained+.06*min(nw,4)-.025*max(0,nw-2)
     # Source offset check before storing candidate; no labels in this operation.
     full=title if field=='title' else para
     assert full[offset+start:offset+end]==surface
     old=occ.get(k)
     if old is None or lex>old['lex']:
      occ[k]={'text':surface,'norm':k,'lex':lex,'paragraph':p['idx'],'field':field,'start':offset+start,'end':offset+end,'left':left,'right':right,'qt':qt,'type':tp,'nwords':nw,'pov':pv,'sov':sv,'tov':tv,'dist':d,'qexact':contained,'si':si,'freq':1 if old is None else old['freq']+1}
     else:old['freq']+=1
   if field=='title' and len(title)<=90 and norm(title):
    k=norm(title);tp=type_of(title);lex=2.5*sv+1.2*pv+.9*tv+.3*compat(qt,tp)-1.*has(q,title)
    if k not in occ or lex>occ[k]['lex']:
     occ[k]={'text':title,'norm':k,'lex':lex,'paragraph':p['idx'],'field':'title','start':0,'end':len(title),'left':[],'right':[],'qt':qt,'type':tp,'nwords':len(words(title)),'pov':pv,'sov':sv,'tov':tv,'dist':64,'qexact':int(has(q,title)),'si':0,'freq':1}
 return sorted(occ.values(),key=lambda c:(-c['lex'],c['norm']))[:maxcand]
N=1<<18
def hashf(s):return zlib.crc32(s.encode('utf-8'))&(N-1)
def features(q,c,cross=True,shuffle_q=None):
 # Shared hashed sparse features for both count and learned ranker. Candidate answer
 # identity excluded. Direct structural features include 13 categories.
 s=[('qt',c['qt']),('type',c['type']),('compat',compat(c['qt'],c['type'])),('n',min(c['nwords'],6)),('p',bins(c['pov'],(.1,.25,.5,.75))),('s',bins(c['sov'],(.05,.15,.3,.5,.75))),('t',bins(c['tov'],(.05,.15,.3,.6))),('d',bins(c['dist'],(2,5,10,20,50))),('in_q',c['qexact']),('pos',bins(c['si'],(1,3,6,10))),('freq',bins(c['freq'],(2,3,5,10))),('lex',bins(c['lex'],(-.5,0,.5,1.,2.,3.))),('field',c['field'])]
 base=[hashf('S:'+k+'='+str(v)) for k,v in s];lex=[]
 if cross:
  qq=shuffle_q if shuffle_q is not None else q
  # Meaningful query words (including wh/type but excluding stopwords and answer identity).
  terms=list(dict.fromkeys(t for t in words(qq) if t not in STOP or t in ('who','when','where','what','which','how')))[:10]
  for side,ctx in [('L',c['left'][-4:]),('R',c['right'][:4])]:
   for j,w in enumerate(ctx):
    if w in STOP and w not in ('in','of','by','on','from','to','as','was','is'):continue
    lex.append(hashf('L:'+side+':'+w))
    for x in terms:lex.append(hashf('X:'+x+':'+side+':'+w))
  for x in terms:lex.append(hashf('Q:'+x+':T:'+c['type']))
 return tuple(sorted(set(base))),tuple(sorted(set(lex)))
class Counts:
 def __init__(self,cross=True):
  self.cross=cross;self.pos=C.Counter();self.neg=C.Counter();self.pk=0.;self.nk=0.
 def update(self,f,y,w):
  b,l=f;d=self.pos if y else self.neg
  if y:self.pk+=w
  else:self.nk+=w
  for i in b:d[i]+=w
  if self.cross:
   for i in l:d[i]+=w
 def score(self,f):
  b,l=f
  def v(i):return math.log((self.pos[i]+.2)/(self.neg[i]+.2))+math.log((self.nk+1)/(self.pk+1))
  a=sum(v(i) for i in b)/max(1,len(b))
  # Same feature groups as learned linear; normalized spectral weight, no label at test.
  if self.cross and l:a+=.65*sum(v(i) for i in l)/math.sqrt(len(l))
  return a
class Linear:
 """Small learned discriminative sparse logit, not a neural language model."""
 def __init__(self):
  self.w=array.array('f',[0.])*N;self.g=array.array('f',[.1])*N;self.bias=0.;self.bg=.1
 def score(self,f):
  b,l=f;scale=.65/math.sqrt(max(1,len(l)))
  return self.bias+sum(self.w[i] for i in b)/max(1,len(b))+scale*sum(self.w[i] for i in l)
 def update(self,f,y,weight):
  b,l=f;z=max(-30.,min(30.,self.score(f)));err=(1/(1+math.exp(-z))-y)*weight
  self.bg+=err*err;self.bias-=.4*err/math.sqrt(self.bg)
  for fs,scale in ((b,1/max(1,len(b))),(l,.65/math.sqrt(max(1,len(l))))):
   grad=err*scale
   for i in fs:
    g=grad+.00001*self.w[i]
    self.g[i]+=g*g;self.w[i]-=.4*g/math.sqrt(self.g[i])
def guard():
 rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 mem=int(next(x.split()[1] for x in open('/proc/meminfo') if x.startswith('MemAvailable:')))
 if rss>850000 or mem<3*1024**2:raise RuntimeError(('guard',rss,mem))
def load(s,k):
 f=P/f'{s}-{k}.json';b=f.read_bytes();assert sha(b)==manifest['split'][s][k+'_sha'];return json.loads(b)
def rank_all(cand,q,models,shuffle_q=None):
 fs=[features(q,c,True,shuffle_q) for c in cand]
 results={}
 for n,m in models.items():
  if not cand:results[n]=(None,-1e9,0.);continue
  scores=[c['lex'] if m is None else m.score(f) for c,f in zip(cand,fs)]
  best=sorted(range(len(scores)),key=lambda i:(-scores[i],-cand[i]['lex'],cand[i]['norm']))[:2]
  j=best[0];margin=scores[j]-(scores[best[1]] if len(best)>1 else scores[j]-1)
  results[n]=(cand[j],scores[j],margin)
 return results
def summarize(pred,gt,rows,t=(-1e10,-1e10)):
 z=C.Counter();f=0.;sub={}
 for (c,score,margin),g,r in zip(pred,gt,rows):
  z['n']+=1;z['known']+=g['known'];z['unknown']+=not g['known']
  labels=['natural' if not r['structured_input'] else 'structured','first' if r['first_step'] else 'later','oracle_previous' if r['oracle_previous_answer'] else 'no_oracle_previous']
  for k in labels:
   d=sub.setdefault(k,C.Counter());d['n']+=1;d['known']+=g['known']
  take=c is not None and score>=t[0] and margin>=t[1]
  if not take:
   z['abstained']+=1;z['unknown_abstain']+=not g['known'];continue
  z['answered']+=1
  if exact(c,g):
   z['correct']+=1
   for k in labels:sub[k]['correct']+=1
  else:z['wrong']+=1
  if not g['known']:z['unknown_wrong']+=1
  else:
   f+=f1(c['text'],g['answer']);z['support_hit']+=c['paragraph']==g['support_idx']
 return {**z,'EM':z['correct']/max(1,z['known']),'F1':f/max(1,z['known']),'coverage':z['answered']/max(1,z['n']),'selective_accuracy':z['correct']/max(1,z['answered']),'subgroups':{k:dict(v) for k,v in sub.items()}}
def tune(p,g,rs):
 cuts=lambda a:[-1e10]+[a[min(len(a)-1,int(len(a)*x))] for x in (.25,.5,.65,.75,.85,.9,.95)]+[1e10]
 a=sorted(x[1] for x in p);b=sorted(x[2] for x in p);best=alt=None
 for t in itertools.product(cuts(a),cuts(b)):
  r=summarize(p,g,rs,t);key=(r.get('correct',0)-r.get('wrong',0)+.15*r.get('unknown_abstain',0),r.get('correct',0),r['selective_accuracy'])
  if best is None or key>best[0]:best=(key,t,r)
  if r['coverage']>=.15 and (alt is None or key>alt[0]):alt=(key,t,r)
 return {'threshold':best[1],'dev':best[2],'utility':best[0][0],'coverage15_threshold':alt[1] if alt else None,'coverage15_dev':alt[2] if alt else None}
def paraphrase(q):
 for pat,repl in [(r'^Who is ','Which person is '),(r'^Who was ','Which person was '),(r'^Who ','Which person '),(r'^Where ','In which place '),(r'^When ','At what time '),(r'^What is ','Identify '),(r'^Which ','What ')]:
  if re.match(pat,q,re.I):return re.sub(pat,repl,q,count=1,flags=re.I)
 return None
manifest=json.loads((P/'frozen.json').read_text());t0=time.monotonic();train=load('train','inputs');tl=load('train','labels');assert [x['key'] for x in train]==[x['key'] for x in tl]
idf=idf_train(train);base=Counts(False);cross=Counts(True);learn=Linear();examples=[];tc=C.Counter()
for i,(r,g) in enumerate(zip(train,tl)):
 guard();cs=extract(r,idf);pos=[c for c in cs if exact(c,g)];neg=[c for c in cs if not exact(c,g)]
 tc['n']+=1;tc['known']+=g['known'];tc['ceiling']+=bool(pos);tc['candidates']+=len(cs)
 # Unknown rows supply genuine negative examples. Known rows without candidate
 # gold cannot train as negative (candidate miss).
 if not pos and g['known']:continue
 rng=random.Random(stable(r['key']));negs=neg[:16]+rng.sample(neg[16:],min(16,len(neg[16:])))
 ex=[]
 for y,arr in [(1,pos),(0,negs)]:
  for c in arr:
   f=features(r['question'],c);weight=1/max(1,len(arr));ex.append((f,y,weight));base.update(f,y,weight);cross.update(f,y,weight)
 examples.append(ex)
 if i%25==0:print('TRAIN_EXTRACT',i,dict(tc),round(time.monotonic()-t0,1),flush=True)
assert tc['ceiling']>=20
# Exact same feature examples for learned discriminative model and count estimators.
for epoch in range(6):
 order=list(range(len(examples)));random.Random(919+epoch).shuffle(order)
 for i in order:
  ex=examples[i][:]
  random.Random(8011+epoch+i).shuffle(ex)
  for f,y,w in ex:learn.update(f,y,w)
 print('LEARN',epoch+1,'example_groups',len(examples),'elapsed',round(time.monotonic()-t0,1),flush=True)
models={'lexical':None,'count-structural':base,'count-relation':cross,'learned-linear-relation':learn}
def predict(rows,labels,models,shuffle=False):
 out={n:[] for n in models};cov=C.Counter();tim=C.Counter()
 for i,(r,g) in enumerate(zip(rows,labels)):
  guard();t=time.monotonic();cs=extract(r,idf);tim['extract_s']+=time.monotonic()-t
  cov['n']+=1;cov['known']+=g['known'];cov['ceiling']+=any(exact(c,g) for c in cs);cov['candidates']+=len(cs)
  q2=None
  if shuffle:
   same=[x['question'] for j,x in enumerate(rows) if j!=i and qtype(x['question'])==qtype(r['question'])]
   q2=same[stable(r['key'])%len(same)] if same else rows[(i+1)%len(rows)]['question']
  t=time.monotonic();res=rank_all(cs,r['question'],models,q2);tim['shared_feature_rank_s']+=time.monotonic()-t
  for n,v in res.items():out[n].append(v)
  if i%20==0:print('PREDICT',i,len(rows),round(time.monotonic()-t0,1),flush=True)
 return out,dict(cov),dict(tim)
dev=load('dev','inputs');dl=load('dev','labels');dp,dc,dt=predict(dev,dl,models)
sel={n:tune(p,dl,dev) for n,p in dp.items()};(P/'dev-selection.json').write_text(json.dumps(sel,indent=2)+'\n')
# Select learned-vs-count control by DEV unconditional answerable EM, independent of test.
chosen=max(('count-relation','learned-linear-relation'),key=lambda n:(summarize(dp[n],dl,dev)['EM'],summarize(dp[n],dl,dev)['F1'],n))
selsha=sha((P/'dev-selection.json').read_bytes());print('DEV SEALED',selsha,'relation control',chosen,flush=True)
test=load('test','inputs');gt=load('test','labels');tp,cc,tt=predict(test,gt,models)
results={}
for n,p in tp.items():
 z=sel[n];results[n]={'unconditional':summarize(p,gt,test),'calibrated':summarize(p,gt,test,z['threshold']),'coverage15':summarize(p,gt,test,z['coverage15_threshold']) if z['coverage15_threshold'] else None}
# Matching relation-word shuffling, no source or candidate changes.
sp,sc,st=predict(test,gt,{chosen:models[chosen]},True)
controls={'shuffled_query_relation_unconditional':summarize(sp[chosen],gt,test),'shuffled_query_relation_calibrated':summarize(sp[chosen],gt,test,sel[chosen]['threshold'])}
eligible=[(r,g,p) for r,g,p in zip(test,gt,tp[chosen]) if g['known']][:35]
for mode in ('support_only_ORACLE','drop_support','drop_distractor','mechanical_paraphrase'):
 rr=[];gg=[];orig=[];orig_g=[]
 for r,g,p in eligible:
  u={**r};ps=r['paragraphs'];gold=g['support_idx']
  if mode=='support_only_ORACLE':u['paragraphs']=[x for x in ps if x['idx']==gold]
  elif mode=='drop_support':
   u['paragraphs']=[x for x in ps if x['idx']!=gold]
   # Keep only clean missing-answer control; label this newly unavailable.
   if any(has(x['title']+' '+x['text'],g['answer']) for x in u['paragraphs']):continue
  elif mode=='drop_distractor':
   other=[x['idx'] for x in ps if x['idx']!=gold]
   if not other:continue
   gone=other[stable(r['key'])%len(other)];u['paragraphs']=[x for x in ps if x['idx']!=gone]
  else:
   q=paraphrase(r['question'])
   if q is None:continue
   u['question']=q
  rr.append(u);gg.append({**g,'known':False,'answer':'','support_idx':None} if mode=='drop_support' else g);orig.append(p);orig_g.append(g)
 if rr:
  pp,_,_=predict(rr,gg,{chosen:models[chosen]});controls[mode+'_original_unconditional']=summarize(orig,orig_g,rr)
  controls[mode+'_unconditional']=summarize(pp[chosen],gg,rr);controls[mode+'_calibrated']=summarize(pp[chosen],gg,rr,sel[chosen]['threshold'])
report={'scope':'Actual source-local single-hop supervised extraction, prior-answer-filled later inputs are oracle diagnostics; no general chat/multihop/13B or neural LM claims','frozen_sha':sha((P/'frozen.json').read_bytes()),'dev_selection_sha':selsha,'train':dict(tc),'dev_coverage':dc,'test_coverage':cc,'training_groups':len(examples),'training_candidates':sum(len(x) for x in examples),'feature_table_entries':{'base':len(base.pos)+len(base.neg),'relation':len(cross.pos)+len(cross.neg),'learned_nonzero':sum(w!=0. for w in learn.w),'learned_weights_bytes':learn.w.itemsize*len(learn.w),'hash_slots':N},'dev':sel,'test':results,'selected_relation_for_controls':chosen,'controls':controls,'timing':{'dev':dt,'test':tt,'shuffle':st},'wall_s':time.monotonic()-t0,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
(P/'receipt.json').write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE',sha((P/'receipt.json').read_bytes()),flush=True)
