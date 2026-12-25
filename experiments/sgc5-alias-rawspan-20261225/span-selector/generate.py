"""Fresh synthetic, disjoint-template source binding diagnostic; not general NLP."""
import json,random,pathlib,hashlib,re,string
P=pathlib.Path('.')
ATTR=['label','code','locker','color','badge','shelf','token','route','tag','serial']
T={
 'train':['{e} has {a} {v}.','For {e}, the {a} is {v}.','{e}: {a} = {v}.','The {a} belonging to {e} reads {v}.','Record {e} - {a}: {v}.','{a} for {e}: {v}.'],
 'dev':["{e}'s {a} was set to {v}.",'Entry for {e} lists {a} as {v}.','The recorded {a} for {e} is {v}.'],
 'test':['At {e}, the assigned {a} reads {v}.',"The entry lists {v} as {e}'s {a}.",'{e} is assigned {v} for {a}.','Record of {e} shows: {a} {v}.','As the {a}, {e} uses {v}.']}
Q={
 'train':['What is the {t}{a} for {e}?','Which {t}{a} belongs to {e}?',"Give {e}'s {t}{a}."],
 'dev':['Tell me the {t}{a} assigned to {e}.','For {e}, what is its {t}{a}?'],
 'test':['For {e}, identify the {t}{a}.','Name the {t}{a} linked with {e}.',"Which value represents {e}'s {t}{a}?"]}
TIME={'train':{'latest':['last','latest'],'current':['current'],'prior':['previous','earlier']},'dev':{'latest':['most recent'],'current':['present'],'prior':['prior']},'test':{'latest':['final','newest'],'current':['active','current'],'prior':['former','previous']}}
FAMILIES=['single','case','latest','stale_current','prior_requested','conflict','absent','stale_only','near_cap','over_cap','duplicate_consistent']
N={'train':48,'dev':12,'test':24}
def sha(b):return hashlib.sha256(b).hexdigest()
def entity(r,split):
 prefix={'train':'Tr','dev':'Dv','test':'Ts'}[split]
 return prefix+''.join(r.choice(string.ascii_lowercase) for _ in range(6))
def value(r,split,i):
 # Fresh artificial values; varied case and digits. No original alias-fixture strings.
 if i%3==0:return ''.join(r.choice(string.ascii_lowercase) for _ in range(3))+str(r.randrange(10,99))
 if i%3==1:return r.choice(string.ascii_lowercase)+r.choice(string.ascii_uppercase)+str(r.randrange(100,999))
 return ''.join(r.choice(string.ascii_lowercase) for _ in range(6))
def filler(n):
 w=('Routine records were archived during the morning review and notes were stored safely'.split()*20)[:n]
 return ' '.join(w).capitalize()+'.'
def record(r,split,e,a,v,target=False):
 s=r.choice(T[split]).format(e=e,a=a,v=v);assert s.count(v)==1
 return s,v if target else None
def join(records,source):
 text='';gold=[]
 for s,v in records:
  if text:text+=' '
  base=len(text.encode());text+=s
  if v is not None:
   start=base+len(s[:s.index(v)].encode());end=start+len(v.encode());assert text.encode()[start:end].decode()==v
   gold.append({'source':source,'start':start,'end':end,'text':v})
 return text,gold
def mk(split,family,i):
 r=random.Random(int(sha((split+':'+family+':'+str(i)).encode())[:16],16))
 e=entity(r,split);a=r.choice(ATTR);v=value(r,split,i);v2=value(r,split,i+1)
 while v2==v:v2=value(r,split,i+2)
 if family=='case':
  v=r.choice(string.ascii_lowercase)+r.choice(string.ascii_uppercase)+str(r.randrange(10,99));v2=v.swapcase()
 distract=[]
 for j in range(3):
  ee=entity(r,split);aa=a if j%2==0 else r.choice([x for x in ATTR if x!=a]);vv=v2 if family=='case' and j==0 else value(r,split,i+j+7)
  distract.append(record(r,split,ee,aa,vv))
 recs=distract[:];prior=[];temporal='';known=True
 if family in ('single','case'):recs.insert(r.randrange(len(recs)+1),record(r,split,e,a,v,True))
 elif family=='latest':
  temporal='latest';recs.insert(0,record(r,split,e,a,v2));recs.append(record(r,split,e,a,v,True))
 elif family=='stale_current':
  temporal='current';prior=[record(r,split,e,a,v2)];recs.insert(1,record(r,split,e,a,v,True))
 elif family=='prior_requested':
  temporal='prior';prior=[record(r,split,e,a,v,True)];recs.insert(1,record(r,split,e,a,v2))
 elif family=='conflict':
  known=False;recs.insert(0,record(r,split,e,a,v));recs.append(record(r,split,e,a,v2))
 elif family=='absent':
  known=False
  # Half have target entity but wrong attribute, others target attribute but wrong entity.
  if i%2==0:recs.insert(1,record(r,split,e,r.choice([x for x in ATTR if x!=a]),v))
 elif family=='stale_only':
  temporal='current';known=False;prior=[record(r,split,e,a,v)]
 elif family in ('near_cap','over_cap'):
  n=54+i%5 if family=='near_cap' else 75+i%12
  recs=[(filler(n),None),record(r,split,e,a,v,True)]+recs
 elif family=='duplicate_consistent':
  recs.insert(0,record(r,split,e,a,v,True));recs.append(record(r,split,e,a,v,True))
 cur,g1=join(recs,'current');prev,g2=join(prior,'prior')
 t=(r.choice(TIME[split][temporal])+' ') if temporal else ''
 q=r.choice(Q[split]).format(e=e,a=a,t=t)
 key=f'{split}:{family}:{i}';gold=g1+g2;assert bool(gold)==known
 return {'key':key,'question':q,'current':cur,'prior':prev}, {'key':key,'family':family,'known':known,'answer':v if known else None,'gold':gold,'entity':e,'attribute':a,'temporal':temporal}
M={'scope':'Declared synthetic explicit question/current/prior source interface; all test record and question templates differ from train/dev; no original alias fixtures or external data; not general language benchmark','templates':T,'queries':Q,'counts':{},'files':{}}
for split,n in N.items():
 inp=[];lab=[]
 for f in FAMILIES:
  for i in range(n):
   a,b=mk(split,f,i);inp.append(a);lab.append(b)
 order=list(range(len(inp)));random.Random(999+len(split)).shuffle(order);inp=[inp[i] for i in order];lab=[lab[i] for i in order]
 M['counts'][split]={'n':len(inp),'known':sum(x['known'] for x in lab),'unknown':sum(not x['known'] for x in lab)}
 for kind,x in [('inputs',inp),('labels',lab)]:
  p=P/f'{split}-{kind}.json';p.write_text(json.dumps(x,indent=2)+'\n');M['files'][p.name]=sha(p.read_bytes())
assert not set(T['train'])&set(T['test']) and not set(Q['train'])&set(Q['test'])
(P/'frozen.json').write_text(json.dumps(M,indent=2)+'\n');print('FROZEN',sha((P/'frozen.json').read_bytes()),M['counts'])
