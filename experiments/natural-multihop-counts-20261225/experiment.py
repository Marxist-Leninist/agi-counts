"""Count-based local-input semantic evidence pilot. No neural model or external retrieval.

All inference candidates are source spans or titles, extracted without labels.
A graph path is only a candidate-scoring feature; not proof that a relation is true.
"""
import collections as C, math,re,json,pathlib,hashlib,random,time,resource,itertools,statistics,os
P=pathlib.Path(__file__).parent
WORD=re.compile(r"[^\W_]+(?:['’-][^\W_]+)*",re.UNICODE)
SENT=re.compile(r'(?<=[.!?])\s+|\n+')
STOP=set(('a an the of in on for to by and or with from as at is are was were be been being has have had did do does this that these those which who what where when how whose whom it he she they them their his her its there then than after before into through about called name known also first second most one two three many same all some other not but').split())
PREP={'of','the','de','van','von','da','di','and','in','la','le','al','del'}
def words(s):return [x.group(0).lower() for x in WORD.finditer(s)]
def norm(s):return ' '.join(x for x in words(str(s)) if x not in ('a','an','the'))
def content(s):return set(words(s))-STOP
def sha(b):return hashlib.sha256(b).hexdigest()
def bins(x,edges):return sum(x>=z for z in edges)
def typ(s):
 a=words(s)
 if not a:return 'empty'
 if re.search(r'\d',s):return 'numeric'
 if any(x and x[0].isupper() for x in s.split()):return 'name'
 return 'common'
def qtype(q):
 a=words(q)
 if not a:return 'other'
 if a[0] in ('who','whom','whose'):return 'person'
 if a[0]=='when' or 'year' in a[:4] or 'date' in a[:4]:return 'time'
 if a[0]=='where' or any(x in a[:4] for x in ('country','city','place','location')):return 'place'
 if a[:2]==['how','many']:return 'numeric'
 if a[0]=='which':return 'which'
 return 'other'
def compatible(qt,t):
 return int((qt in ('time','numeric') and t=='numeric') or (qt in ('person','place') and t=='name') or qt in ('other','which'))
def candidates(s):
 # Explicit source spans: proper name substrings up to five tokens, numeric phrases,
 # and non-stop unigrams. No candidate is generated from labels or test aliases.
 ts=list(WORD.finditer(s));out={}
 for i,m in enumerate(ts):
  w=m.group(0);lo=w.lower()
  if lo not in STOP and (len(w)>1 or w.isdigit()):out.setdefault(norm(w),(w,i,i+1))
  if not (w[0].isupper() or re.search(r'\d',w)):continue
  for j in range(i+1,min(i+6,len(ts)+1)):
   tail=ts[j-1].group(0)
   if j>i+1 and not (tail[0].isupper() or tail.lower() in PREP or re.search(r'\d',tail)):break
   if tail.lower() in PREP:continue
   c=s[m.start():ts[j-1].end()]
   if len(c)>80 or not norm(c):continue
   # Do not cross punctuation or distant clauses.
   if re.search(r'[.!?;:\n]',c):break
   out.setdefault(norm(c),(c,i,j))
 return out
def proper(s):
 ts=list(WORD.finditer(s));result=set()
 for i,m in enumerate(ts):
  a=m.group(0)
  if not a[0].isupper() or a.lower() in STOP or len(a)<2:continue
  for j in range(i+1,min(len(ts),i+4)+1):
   b=ts[j-1].group(0)
   if not b[0].isupper() and b.lower() not in PREP:break
   if b.lower() in PREP:continue
   c=s[m.start():ts[j-1].end()]
   if not re.search(r'[.!?;:\n]',c):result.add(norm(c))
 return result
def idf_train(rows):
 df=C.Counter()
 for r in rows:
  for p in r['paragraphs']:df.update(content(p['title']+' '+p['paragraph_text']))
 n=sum(len(r['paragraphs']) for r in rows)
 return {t:math.log((n+1)/(v+1))+1 for t,v in df.items()}
def overlap(a,b,idf):
 if not a:return 0.
 z=sum(idf.get(t,4.) for t in a)
 return sum(idf.get(t,4.) for t in a&b)/z
def stable_int(s):return int(sha(s.encode())[:16],16)
def graph_features(qsets,titles,allsets,entities,idf,permute=False,seed=0):
 # Build directed graph from genuine title/entity mentions between distinct supplied passages.
 n=len(titles);edges=[[] for _ in range(n)]
 for i in range(n):
  for j in range(n):
   if i==j:continue
   title=titles[j];shared=entities[i]&entities[j]
   exact=title in entities[i] if title else False
   # Require an actual multi-token named bridge or one rare specific proper name.
   strong=[x for x in shared if len(x.split())>=2 or (len(x)>=5 and idf.get(x,5)>4)]
   if not exact and not strong:continue
   link=title if exact else sorted(strong,key=lambda x:(-len(x.split()),x))[0]
   strength=1.0 if exact else .65 if len(link.split())>=2 else .35
   edges[i].append((j,strength,link))
 if permute:
  rng=random.Random(seed);mapping=list(range(n));rng.shuffle(mapping)
  edges=[[(mapping[j],w,'SHUFFLED') for j,w,l in e if mapping[j]!=i] for i,e in enumerate(edges)]
 # Best 1- and 2-edge path ending in each paragraph; score source anchor,
 # complementary query coverage and link strength. No gold supporting indices.
 anch=[overlap(qsets,allsets[i],idf) for i in range(n)]
 paths=[(0.,0.,0.,(),()) for _ in range(n)]
 for i in range(n):
  if anch[i]==0:continue
  for j,w,l in edges[i]:
   cov=overlap(qsets,allsets[i]|allsets[j],idf);extra=max(0.,cov-max(anch[i],anch[j]))
   v=(.50*anch[i]+.35*cov+.15*w,extra,w,(i,j),(l,))
   if v[:3]>paths[j][:3]:paths[j]=v
   for k,w2,l2 in edges[j]:
    if k in (i,j):continue
    c2=overlap(qsets,allsets[i]|allsets[j]|allsets[k],idf);extra2=max(0.,c2-max(anch[i],anch[j],anch[k]))
    v2=(.45*anch[i]+.4*c2+.15*min(w,w2)-.05,extra2,min(w,w2),(i,j,k),(l,l2))
    if v2[:3]>paths[k][:3]:paths[k]=v2
 return anch,paths
FEATURES=('qtype','ctype','compat','nwords','sentence','para','title','distance','frequency','qexact','position','lexical','graphscore','coveragegain','bridge','depth')
BASE=FEATURES[:12]
GRAPH=FEATURES[:8]+FEATURES[12:] # equal 12 feature groups: replaces count/position/lexical with graph state
FULL=FEATURES
def extract(row,idf,shuffle=False):
 q=row['question'];qw=content(q);qt=qtype(q);ps=row['paragraphs']
 txt=[p['title']+' '+p['paragraph_text'] for p in ps]
 titles=[norm(p['title']) for p in ps];allsets=[content(x) for x in txt];entities=[proper(x)|{titles[i]} for i,x in enumerate(txt)];anch,path=graph_features(qw,titles,allsets,entities,idf,shuffle,stable_int(row['key']))
 occ={}
 for i,p in enumerate(ps):
  ts=content(p['title']);tov=overlap(qw,ts,idf);gs,gain,bridge,chain,links=path[i]
  sentences=[p['title']]+SENT.split(p['paragraph_text'])
  for si,s in enumerate(sentences):
   sw=content(s);sov=overlap(qw,sw,idf);tok=words(s);qpos=[k for k,t in enumerate(tok) if t in qw]
   cs=candidates(s)
   # Entire title is a known source candidate even if it is not title-cased.
   if si==0 and titles[i]:cs[titles[i]]=(p['title'],0,len(tok))
   for key,(surface,a,b) in cs.items():
    if not key or not surface:continue
    tp=typ(surface);nw=len(key.split())
    dist=min((abs(a-k) for k in qpos),default=64);exact=int(key in qw or key in ' '.join(words(q)))
    lex=2.4*sov+1.0*anch[i]+.65*tov+.18*compatible(qt,tp)-.04*min(dist,20)-.7*exact+.07*min(nw,4)
    features={'qtype':qt,'ctype':tp,'compat':compatible(qt,tp),'nwords':min(nw,6),'sentence':bins(sov,(.05,.15,.3,.5,.75)),'para':bins(anch[i],(.1,.25,.5,.75)),'title':bins(tov,(.1,.25,.5,.8)),'distance':bins(dist,(2,5,10,20,50)),'qexact':exact,'position':bins(si,(1,3,6,10)),'lexical':bins(lex,(-.5,0,.5,1.,2.,3.)),'graphscore':bins(gs,(.1,.25,.45,.65,.85)),'coveragegain':bins(gain,(.01,.1,.2,.4)),'bridge':bins(bridge,(.2,.5,.8)),'depth':min(len(chain),3)}
    # Same occurrence selection for all models, avoiding a different candidate budget.
    old=occ.get(key)
    if old is None:occ[key]=[surface,lex,features,p['idx'],tuple(ps[z]['idx'] for z in chain),links,1]
    else:
     old[6]+=1
     if lex>old[1]:occ[key]=[surface,lex,features,p['idx'],tuple(ps[z]['idx'] for z in chain),links,old[6]]
 # Candidate cap fixed before labels. All arms receive exact same candidate set.
 result=[]
 for key,(s,lex,f,p,ch,links,num) in sorted(occ.items(),key=lambda x:(-x[1][1],x[0]))[:600]:
  f['frequency']=bins(num,(2,3,5,10))
  result.append({'text':s,'norm':key,'lex':lex,'f':f,'paragraph':p,'path':ch,'links':links})
 return result
class CountRank:
 def __init__(self,features):self.features=features;self.c=[C.Counter(),C.Counter()];self.t=[C.Counter(),C.Counter()];self.v={f:set() for f in features}
 def update(self,c,y,w):
  for f in self.features:
   k=(f,c['f'][f]);self.c[y][k]+=w;self.t[y][f]+=w;self.v[f].add(k[1])
 def score(self,c):
  z=0.
  for f in self.features:
   key=(f,c['f'][f]);v=len(self.v[f])+1
   z+=math.log((self.c[1][key]+.5)/(self.t[1][f]+.5*v))-math.log((self.c[0][key]+.5)/(self.t[0][f]+.5*v))
  return z
 def size(self):return sum(len(x) for x in self.c)
def gtset(g):return {norm(g['answer']),*(norm(x) for x in g['aliases'])}-{''} if g['answerable'] else set()
def f1(a,b):
 x=C.Counter(norm(a).split());y=C.Counter(norm(b).split());n=sum((x&y).values())
 return 2*n/(sum(x.values())+sum(y.values())) if n else 0.
def correct(c,g):return bool(c and g['answerable'] and c['norm'] in gtset(g))
def guard():
 rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 mem=int(next(x.split()[1] for x in open('/proc/meminfo') if x.startswith('MemAvailable:')))
 if rss>850000 or mem<3*1024**2:raise RuntimeError(('guard',rss,mem))
def load(n,kind):
 f=P/f'{n}-{kind}.json';b=f.read_bytes();assert sha(b)==manifest['split'][n][kind+'_sha'];return json.loads(b)
def nearest(q,train):
 a=content(q);ngr=set(zip(words(q),words(q)[1:]));best=None
 for t,g in train:
  if not g['answerable']:continue
  b=content(t['question']);ng2=set(zip(words(t['question']),words(t['question'])[1:]))
  score=(len(a&b)+2*len(ngr&ng2))/max(1,len(a|b)+2*len(ngr|ng2))
  if best is None or score>best[0]:best=(score,g['answer'])
 return {'text':best[1],'norm':norm(best[1]),'paragraph':None,'path':()},best[0],0.
def rank(cs,model):
 if not cs:return None,-1e9,0.
 s=sorted([(model.score(c) if model else c['lex'],c) for c in cs],key=lambda x:(-x[0],-x[1]['lex'],x[1]['norm']))
 return s[0][1],s[0][0],s[0][0]-(s[1][0] if len(s)>1 else s[0][0]-1)
def aggregate(pred,gt,threshold):
 out=C.Counter();f=0.;correct_hops=C.Counter();n_hops=C.Counter()
 for (c,score,margin),g in zip(pred,gt):
  take=c is not None and score>=threshold[0] and margin>=threshold[1];out['n']+=1
  if g['answerable']:out['answerable']+=1;n_hops[g['hops']]+=1
  else:out['unknown']+=1
  if not take:
   out['abstained']+=1
   if not g['answerable']:out['unknown_abstain']+=1
   continue
  out['answered']+=1
  if correct(c,g):out['correct']+=1;correct_hops[g['hops']]+=1
  else:out['wrong']+=1
  if not g['answerable']:out['unknown_wrong']+=1
  else:
   f+=max(f1(c['text'],a) for a in [g['answer']]+g['aliases'])
   if c.get('paragraph') in g['support']:out['answer_source_support']+=1
   if len(set(c.get('path',()))&set(g['support']))>=2:out['two_support_path']+=1
 return {**out,'answerable_EM':out['correct']/max(1,out['answerable']),'answerable_F1':f/max(1,out['answerable']),'coverage':out['answered']/max(1,out['n']),'selective_accuracy':out['correct']/max(1,out['answered']),'per_hop':{str(k):[correct_hops[k],v] for k,v in sorted(n_hops.items())}}
def tune(pred,g):
 ss=sorted(x[1] for x in pred);ms=sorted(x[2] for x in pred)
 cuts=lambda a:[-1e10]+[a[min(len(a)-1,int(len(a)*q))] for q in (.25,.5,.7,.8,.9,.95)]+[1e10]
 best=None;best_nontrivial=None
 for t in itertools.product(cuts(ss),cuts(ms)):
  r=aggregate(pred,g,t)
  # Correct answer +1; incorrect emitted -1; correct unknown abstain +0.15.
  # Prefer positive answer count, then selective accuracy in ties.
  util=r.get('correct',0)-r.get('wrong',0)+.15*r.get('unknown_abstain',0)
  key=(util,r.get('correct',0),r['selective_accuracy'])
  if best is None or key>best[0]:best=(key,t,r)
  if r['coverage']>=.15 and (best_nontrivial is None or key>best_nontrivial[0]):best_nontrivial=(key,t,r)
 return best,best_nontrivial
def paraphrase(s):
 # Fixed, mechanically transformed robustness probes, not human-authored paraphrases.
 rules=[(r'^Who is ','Which person is '),(r'^Who was ','Which person was '),(r'^Who ','Which person '),(r'^Where ','In which place '),(r'^When ','At what time '),(r'^What is ','Identify '),(r'^What was ','Identify the former ')]
 for pat,repl in rules:
  if re.match(pat,s):return re.sub(pat,repl,s,count=1)
 return None
manifest=json.loads((P/'frozen.json').read_text());t0=time.monotonic();train=load('train','inputs');train_gt=load('train','labels');assert [x['key'] for x in train]==[x['key'] for x in train_gt]
idfs=idf_train(train);models={'count-direct':CountRank(BASE),'count-graph-equal':CountRank(GRAPH),'count-graph-full':CountRank(FULL)}
train_coverage=C.Counter()
for i,(r,g) in enumerate(zip(train,train_gt)):
 guard();cs=extract(r,idfs);gold=gtset(g);pos=[c for c in cs if c['norm'] in gold];neg=[c for c in cs if c['norm'] not in gold]
 train_coverage['n']+=1;train_coverage['answerable']+=g['answerable'];train_coverage['gold_present']+=bool(pos)
 if pos:
  # Matched positive occurrences and 20 hard+20 deterministic random negatives, train only.
  negs=neg[:20]+random.Random(stable_int(r['key'])).sample(neg[20:],min(20,len(neg[20:])))
 elif not g['answerable']:negs=neg[:20]+random.Random(stable_int(r['key'])).sample(neg[20:],min(20,len(neg[20:])))
 else:continue # unsupported gold cannot supply false negative labels
 for m in models.values():
  for c in pos:m.update(c,1,1/max(1,len(pos)))
  for c in negs:m.update(c,0,1/max(1,len(negs)))
 if i%30==0:print('TRAIN',i,dict(train_coverage),round(time.monotonic()-t0,1),flush=True)
assert train_coverage['gold_present']>=10
def predict(rows,gt,include_shuffle=False):
 pred={n:[] for n in ['question-ngram-recall','lexical-direct',*models]};cov=C.Counter();tim=C.Counter()
 if include_shuffle:pred['graph-shuffled']=[]
 for i,(r,g) in enumerate(zip(rows,gt)):
  guard();t=time.monotonic();cs=extract(r,idfs);tim['candidate_graph_s']+=time.monotonic()-t
  cov['n']+=1;cov['answerable']+=g['answerable'];cov['gold_present']+=any(c['norm'] in gtset(g) for c in cs);cov['candidate_count']+=len(cs)
  t=time.monotonic();pred['question-ngram-recall'].append(nearest(r['question'],list(zip(train,train_gt))));tim['question-ngram-recall']+=time.monotonic()-t
  for n,m in [('lexical-direct',None),*models.items()]:
   t=time.monotonic();pred[n].append(rank(cs,m));tim[n]+=time.monotonic()-t
  if include_shuffle:
   t=time.monotonic();sh=extract(r,idfs,True);assert [x['norm'] for x in sh]==[x['norm'] for x in cs];pred['graph-shuffled'].append(rank(sh,models['count-graph-equal']));tim['graph-shuffled']+=time.monotonic()-t
  if i%25==0:print('PREDICT',i,len(rows),round(time.monotonic()-t0,1),flush=True)
 return pred,dict(cov),dict(tim)
dev=load('dev','inputs');dg=load('dev','labels');dp,dc,dt=predict(dev,dg)
selections={n:tune(p,dg) for n,p in dp.items()}
# Freeze all thresholds before opening test labels.
sel={n:{'utility':x[0][0][0],'threshold':x[0][1],'dev':x[0][2],'coverage15_threshold':x[1][1] if x[1] else None,'coverage15_dev':x[1][2] if x[1] else None} for n,x in selections.items()}
(P/'dev-selection.json').write_text(json.dumps(sel,indent=2)+'\n');print('DEV SEALED',sha((P/'dev-selection.json').read_bytes()),flush=True)
test=load('test','inputs');tg=load('test','labels');tp,tc,tt=predict(test,tg,True)
# Apply graph equal threshold unchanged to shuffled control.
sel['graph-shuffled']=sel['count-graph-equal']
results={}
for n,p in tp.items():
 s=sel[n];results[n]={'unconditional':aggregate(p,tg,(-1e10,-1e10)),'calibrated':aggregate(p,tg,s['threshold']),'coverage15':aggregate(p,tg,s['coverage15_threshold']) if s['coverage15_threshold'] else None}
# Negative controls on held-out input only. Source labels used by evaluator to remove
# support, never by inference. Compare random matched distractor removal, actual path model.
controls={};m=models['count-graph-equal'];eligible=[(r,g) for r,g in zip(test,tg) if g['answerable'] and g['support']][:40]
for mode in ('drop_support','drop_distractor','paraphrase'):
 pairs=[];original=[]
 for r,g in eligible:
  rr={**r}
  if mode=='paraphrase':
   q=paraphrase(r['question'])
   if q is None:continue
   rr['question']=q
  else:
   ps=r['paragraphs'];gold=set(g['support']);choices=[p['idx'] for p in ps if (p['idx'] in gold)==(mode=='drop_support')]
   if not choices:continue
   gone=random.Random(stable_int(r['key'])).choice(choices);rr['paragraphs']=[p for p in ps if p['idx']!=gone]
  pairs.append((rank(extract(rr,idfs),m),g));original.append((rank(extract(r,idfs),m),g))
 controls[mode]=aggregate([a for a,b in pairs],[b for a,b in pairs],sel['count-graph-equal']['threshold']) if pairs else {}
 # Same subset's unconditional results so all-abstain cannot hide impact.
 controls[mode+'_unconditional']=aggregate([a for a,b in pairs],[b for a,b in pairs],(-1e10,-1e10)) if pairs else {}
 controls[mode+'_original_unconditional']=aggregate([a for a,b in original],[b for a,b in original],(-1e10,-1e10)) if original else {}
report={'scope':'Actual public natural MuSiQue Full supplied-passage span QA; no 13B inference, no external retrieval or neural weights; graph path does not prove semantics','frozen_sha':sha((P/'frozen.json').read_bytes()),'selection_sha':sha((P/'dev-selection.json').read_bytes()),'train_coverage':dict(train_coverage),'dev_coverage':dc,'test_coverage':tc,'count_table_entries':{n:m.size() for n,m in models.items()},'dev':sel,'test':results,'negative_controls':controls,'dev_timing':dt,'test_timing':tt,'wall_s':time.monotonic()-t0,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
(P/'receipt.json').write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE',sha((P/'receipt.json').read_bytes()),flush=True)
