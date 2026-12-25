"""Article-disjoint natural evidence selector. No gold span supplied to candidate generation."""
import pathlib,json,hashlib,re,math,time,collections,os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
P=pathlib.Path('.')
def read(n):return json.loads((P/n).read_text())
def sha(n):return hashlib.sha256((P/n).read_bytes()).hexdigest()
def emit(n,o):
 t=P/(n+'.tmp');t.write_text(json.dumps(o,indent=2,ensure_ascii=False,allow_nan=False)+'\n');t.replace(P/n)
def guard():
 a=int(re.search(r'MemAvailable:\s+(\d+)',pathlib.Path('/proc/meminfo').read_text()).group(1))
 rss=int(re.search(r'VmRSS:\s+(\d+)',pathlib.Path('/proc/self/status').read_text()).group(1))
 assert a>2097152 and rss<900000,(a,rss)
f=read('frozen.json');assert sha('frozen.json')=='a2c01e1635e2575b81c8bd8f0b0c5b441fa103e08c987731d7d511f813c77264'
cap=read('capture-receipt.json');assert cap['frozen_sha']==sha('frozen.json') and cap['contexts']==36 and cap['questions']==144
assert cap['weights_sha']=='c7c61188902e8fa4fd7303281dd5737dbf5879acf65cbd63ec9a965ffb9edf2f'
articles=f['articles']
assert len({a['title'].casefold() for a in articles})==len({a['context_sha'] for a in articles})==36
word_re=re.compile(r"\w+(?:['’\-]\w+)*",re.UNICODE)
stop=set('a an the is was were are be of to for in on at by with and or but from as it this that these those which what who when where why how did does do has have had will would could can should'.split())
def words(s):return [m.group().casefold() for m in word_re.finditer(s)]
def terms(s):return set(words(s))-stop
def tri(s):
 s=' '.join(words(s));return {s[i:i+3] for i in range(max(0,len(s)-2)) if ' ' not in s[i:i+3]}
train_doc=[a['context'] for a in articles if a['split']=='train']
df=collections.Counter(w for s in train_doc for w in terms(s));idf=lambda w:math.log((1+len(train_doc))/(1+df[w]))+1
proj=np.random.default_rng(2806).normal(0,1/math.sqrt(32),size=(288,32)).astype(np.float32)
def hidden(m,text):
 p=P/m['file'];b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==m['sha256'] and len(b)==m['bytes'] and hashlib.sha256(text.encode()).hexdigest()==m['text_sha']
 x=np.frombuffer(b,dtype='<f4').reshape(m['shape']);assert x.shape[1]==288 and np.isfinite(x).all()
 assert m['byte_ends'][-1]==len(text.encode())
 return x,np.array(m['byte_ends'])
def norm(a):
 return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-9)
contexts={};qvec={}
for i,(a,m) in enumerate(zip(articles,cap['manifest'])):
 assert i==m['i'] and a['split']==m['split'];h,ends=hidden(m['context'],a['context']);contexts[i]=(h,ends)
 for q,n in zip(a['questions'],m['questions']):
  assert q['id']==n['id'];h,_=hidden(n,q['question']);qvec[q['id']]=(norm(h.mean(axis=0)),norm(h[-1]))
# Fixed within-split article-shuffled representation control, no labels.
split_ids={s:[(i,q['id']) for i,a in enumerate(articles) if a['split']==s for q in a['questions']] for s in ('train','dev','test')}
shuffle={}
for s,ids in split_ids.items():
 for j,(i,q) in enumerate(ids):
  k=(j+4)%len(ids);assert ids[k][0]!=i;shuffle[q]=ids[k][1]
def make_context(i):
 text=articles[i]['context']; ms=list(word_re.finditer(text));ws=[m.group().casefold() for m in ms];h,ends=contexts[i]
 byte=[0]
 for c in text:byte.append(byte[-1]+len(c.encode()))
 # Enumerate every contiguous 1..8 word span <=100 bytes, no use of annotations.
 ij=[];spans=[];spantext=[]
 for a in range(len(ms)):
  for b in range(a,min(len(ms),a+8)):
   st,en=byte[ms[a].start()],byte[ms[b].end()]
   if en-st>100:continue
   ij.append((a,b));spans.append((st,en));spantext.append(text[ms[a].start():ms[b].end()])
 ij=np.array(ij,dtype=np.int32);spans=np.array(spans,dtype=np.int32)
 starts=np.searchsorted(ends,spans[:,0],side='right');last=np.searchsorted(ends,spans[:,1],side='left')
 assert np.all(starts<=last) and np.max(last)<len(h)
 prefix=np.vstack([np.zeros((1,288),dtype=np.float32),np.cumsum(h,axis=0,dtype=np.float32)])
 means=(prefix[last+1]-prefix[starts])/(last-starts+1)[:,None]
 hm,hs,he=norm(means.astype(np.float32)),norm(h[starts]),norm(h[last])
 return {'text':text,'ws':ws,'ij':ij,'spans':spans,'spantext':spantext,'hm':hm,'hs':hs,'he':he,'proj':norm(hm@proj)}
def lexical(c,q):
 ws=c['ws'];qwords=terms(q);qt=tri(q);qweight=max(1.,sum(idf(w) for w in qwords))
 def overlap(x):return sum(idf(w) for w in set(x)&qwords)/qweight
 # Candidate features are counts/lexical only. No relation-, entity-, or answer-specific routes.
 feats=[];direct=[];qfirst=words(q)[:1];wh=[float(z in qfirst) for z in ['who','where','when','what','which','how','why']]
 for (i,j),s in zip(c['ij'],c['spantext']):
  n=j-i+1;local=ws[max(0,i-12):i]+ws[j+1:min(len(ws),j+13)];wide=ws[max(0,i-25):i]+ws[j+1:min(len(ws),j+26)]
  sset=set(ws[i:j+1]);near=overlap(local);far=overlap(wide);own=overlap(sset)
  cm=tri(' '.join(local));sim=len(qt&cm)/max(1,len(qt|cm))
  pos=i/max(1,len(ws));case=float(s[:1].isupper());digit=float(any(ch.isdigit() for ch in s));freq=sum(ws.count(w) for w in sset)/max(1,len(ws)*len(sset))
  left=overlap(ws[max(0,i-8):i]);right=overlap(ws[j+1:min(len(ws),j+9)])
  feats.append([near,far,own,sim,n/8,len(s.encode())/100,pos,case,digit,freq,left,right,*wh])
  direct.append(2*near+far+sim-own-.03*n)
 return np.asarray(feats,dtype=np.float32),np.asarray(direct,dtype=np.float64)
def neural(c,qid):
 qm,qe=qvec[qid];qp=norm(qm@proj)
 # Actual frozen neural representations, deterministic projection and learned pair interaction features.
 return np.column_stack([c['hm']@qm,c['hs']@qm,c['he']@qm,c['hm']@qe,c['he']@qe,c['proj']@qp,c['proj']*qp]).astype(np.float32)
def feats(c,q):
 L,d=lexical(c,q['question']);N=neural(c,q['id']);S=neural(c,shuffle[q['id']])
 return {'lexical':L,'hybrid':np.column_stack([L,N]),'shuffled_neural':np.column_stack([L,S])},d
allctx={i:make_context(i) for i in range(len(articles))}
def label(c,q):
 # Gold offset matching only; gold not passed to either feature function or candidate enumeration.
 gold={(s,e) for s,e,_ in q['gold']};return np.array([(int(s),int(e)) in gold for s,e in c['spans']],dtype=np.int8)
trainX={a:[] for a in ['lexical','hybrid','shuffled_neural']};trainY=[]
counts={'train_questions':0,'train_answerable':0,'train_candidate_count':0,'train_known_ceiling':0,'train_positive_samples':0}
for i,a in enumerate(articles):
 if a['split']!='train':continue
 guard();c=allctx[i]
 for q in a['questions']:
  X,_=feats(c,q);y=label(c,q);pos=np.flatnonzero(y);neg=np.flatnonzero(~y.astype(bool));rng=np.random.default_rng(int(hashlib.sha256(q['id'].encode()).hexdigest()[:8],16));n=rng.choice(neg,size=min(96,len(neg)),replace=False);take=np.r_[pos,n]
  for arm in trainX:trainX[arm].append(X[arm][take])
  trainY.append(y[take]);counts['train_questions']+=1;counts['train_answerable']+=bool(q['gold']);counts['train_candidate_count']+=len(y);counts['train_known_ceiling']+=bool(len(pos));counts['train_positive_samples']+=len(pos)
Y=np.concatenate(trainY);assert Y.sum()>0
models={}
for arm in trainX:
 X=np.concatenate(trainX[arm]);sc=StandardScaler().fit(X);model=LogisticRegression(C=.5,class_weight='balanced',solver='liblinear',max_iter=100,random_state=4).fit(sc.transform(X),Y)
 models[arm]=(sc,model)
 np.savez_compressed('head-'+arm+'.npz',coef=model.coef_,intercept=model.intercept_,mu=sc.mean_,scale=sc.scale_)
 print('trained',arm,X.shape,model.n_iter_.tolist(),flush=True)
def score(c,q):
 X,d=feats(c,q);out={'direct_counts':d}
 for arm,(sc,m) in models.items():out[arm]=m.decision_function(sc.transform(X[arm]))
 return out
def predictions(indices,swapped=False):
 rows=[]
 for i,a in indices:
  guard()
  for q in a['questions']:
   if swapped and not q['gold']:continue # control eligibility selected by original known label, not selector score
   target=i
   if swapped:
    # Fixed next article in the same TEST split; keep original question representation, no-answer span condition verified after scoring.
    ii=[j for j,b in enumerate(articles) if b['split']=='test'];target=ii[(ii.index(i)+1)%len(ii)]
   c=allctx[target];sco=score(c,{'id':q['id'],'question':q['question']})
   for arm,s in sco.items():
    assert np.isfinite(s).all();k=int(np.argmax(s));st,en=map(int,c['spans'][k]);margin=float(s[k]-np.partition(s,-2)[-2]) if len(s)>1 else 0.
    rows.append({'i':i,'target':target,'qid':q['id'],'arm':arm,'start':st,'end':en,'score':float(s[k]),'margin':margin,'num_candidates':len(s),'answer_sha':hashlib.sha256(c['text'].encode()[st:en]).hexdigest()})
 return rows
qmap={q['id']:(i,q) for i,a in enumerate(articles) for q in a['questions']}
def annotate(rows):
 out=[]
 for x in rows:
  i,q=qmap[x['qid']];assert i==x['i'];c=allctx[x['target']];st,en=x['start'],x['end'];ans=c['text'].encode()[st:en].decode('utf8')
  assert hashlib.sha256(ans.encode()).hexdigest()==x['answer_sha']
  goldoffs={(s,e) for s,e,_ in q['gold']};known=bool(goldoffs)
  if x['target']!=i:
   # Counterfactual is exact answer-absence only, not independently adjudicated semantic unanswerability.
   absent=all(txt.encode().lower() not in c['text'].encode().lower() for _,_,txt in q['gold'])
   out.append({**x,'known':False,'exact':False,'text_exact':False,'ceiling':False,'swap_gold_absent':absent});continue
  out.append({**x,'known':known,'exact':(st,en) in goldoffs,'text_exact':any(ans.casefold()==txt.casefold() for _,_,txt in q['gold']),'ceiling':bool(goldoffs&set(map(tuple,c['spans']))),'negated_surface':bool(re.search(r'\b(?:not|never|except|without|no|none)\b',q['question'],re.I))})
 return out
def agg(rr,threshold=-1e99):
 k=[x for x in rr if x['known']];u=[x for x in rr if not x['known']];emit=[x for x in rr if x['score']>=threshold]
 r={'n':len(rr),'known':len(k),'unknown':len(u),'candidate_ceiling':sum(x['ceiling'] for x in k),'top1_exact':sum(x['exact'] for x in k),'top1_text_exact':sum(x['text_exact'] for x in k),'emitted':len(emit),'correct_emitted':sum(x['exact'] for x in emit),'wrong_known_emitted':sum(x['known'] and not x['exact'] for x in emit),'false_unknown_emitted':sum(not x['known'] for x in emit),'clean_unknown':sum(x['score']<threshold for x in u),'known_abstain':sum(x['score']<threshold for x in k)}
 r['precision']=r['correct_emitted']/max(1,r['emitted']);r['coverage']=r['emitted']/max(1,r['n'])
 r['utility']=r['correct_emitted']+r['clean_unknown']-r['wrong_known_emitted']-r['false_unknown_emitted']
 return r
dev=annotate(predictions([(i,a) for i,a in enumerate(articles) if a['split']=='dev']));emit('dev-local.json',dev)
thresholds={}
for arm in ['direct_counts',*models]:
 rr=[x for x in dev if x['arm']==arm];ts=[-1e99]+sorted(set(x['score'] for x in rr))+[1e99]
 best=max(ts,key=lambda t:(agg(rr,t)['utility'],agg(rr,t)['correct_emitted'],agg(rr,t)['precision']));thresholds[arm]={'threshold':best,'dev':agg(rr,best)}
emit('dev-selection.json',thresholds);print('DEV SEALED',sha('dev-selection.json'),flush=True)
# TEST predictions immutable before labels consulted by evaluator.
test_pred=predictions([(i,a) for i,a in enumerate(articles) if a['split']=='test']);emit('test-predictions-local.json',test_pred)
test=annotate(test_pred);emit('test-audit-local.json',test)
swap_pred=predictions([(i,a) for i,a in enumerate(articles) if a['split']=='test'],True);emit('swap-predictions-local.json',swap_pred);swap=annotate(swap_pred);emit('swap-audit-local.json',swap)
result={}
for arm,setting in thresholds.items():
 rr=[x for x in test if x['arm']==arm];sw=[x for x in swap if x['arm']==arm and x['swap_gold_absent']];neg=[x for x in rr if x['negated_surface'] and not x['known']];t=setting['threshold']
 result[arm]={'test_raw':agg(rr),'test_calibrated':agg(rr,t),'dev_threshold':t,'answerability_auc':float(roc_auc_score([x['known'] for x in rr],[x['score'] for x in rr])),'counterfactual_wrong_article_gold_absent_n':len(sw),'counterfactual_false_admission':sum(x['score']>=t for x in sw),'natural_negated_surface_impossible_n':len(neg),'negated_false_admission':sum(x['score']>=t for x in neg)}
receipt={'scope':'Actual licensed natural SQuAD2 balanced subset, article-disjoint. Exact offset candidates, separate train-learned lexical and neural+lexical logistic heads over frozen actual Q4 hidden states; no neural backbone update. Shuffled neural representation control. DEV-only utility threshold; TEST predictions sealed before scoring. Counterfactual wrong-article test certifies original gold strings absent, not adjudicated semantic truth. No full benchmark/general QA claim. Pretraining contamination not excluded.','frozen_sha':sha('frozen.json'),'capture_sha':sha('capture-receipt.json'),'dev_sha':sha('dev-selection.json'),'test_pred_sha':sha('test-predictions-local.json'),'test_audit_sha':sha('test-audit-local.json'),'swap_audit_sha':sha('swap-audit-local.json'),'train_counts':counts,'train_total_samples':len(Y),'heads':{arm:{'features':len(models[arm][0].mean_),'file_sha':sha('head-'+arm+'.npz')} for arm in models},'results':result}
emit('ranker-receipt.json',receipt);print(json.dumps(receipt),flush=True)
