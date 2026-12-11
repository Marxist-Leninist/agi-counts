"""Bounded loopback HTTP runtime for exact AGI Counts 6.2B + learned 4096."""
import argparse, collections, codecs, heapq, json, math, os, random, re, subprocess, time, threading, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tiktoken
from exact_short import ExactCounts

DECODERS={'fast':None,'cascade96':96.,'cascade128':128.,'discount32':'discount32'}
MAX_CONTEXT=4096
MAX_OUTPUT=4096
DEFAULT_OUTPUT=64
EXPECTED='66578b21cb433b4a2d3a7ea1b2689fb82b5c2ad9'
ARCHIVE_SHA='cced09a13a8158d5e3c446d74473d697d12f535aaf1a2b0e74b9e9507724f236'
SHORT_NAME='counts-6200m.cntflat.zst'
LONG_NAME='counts-6200m-4k.joint'
SEP='␞'

class Runtime:
 def __init__(self,root,learned):
  self.m=ExactCounts(root/SHORT_NAME,6_200_000_000)
  self.enc=tiktoken.get_encoding('o200k_base')
  self.stop=set(self.enc._special_tokens.values())
  self.avail=set(self.enc._mergeable_ranks.values())|self.stop
  self.order=sorted(self.avail,key=lambda j:(-self.m.uni[j],j))
  self.n=self.m.h[1]; self.v=self.m.h[3]; self.alpha=self.m.h[5]; self.mix=self.m.h[6]
  self.proc=subprocess.Popen([str(learned),str(root/LONG_NAME)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
  assert self.ask('R')=='ready'
 def ask(self,s):
  self.proc.stdin.write(s+'\n');self.proc.stdin.flush()
  out=self.proc.stdout.readline()
  if out=='':raise RuntimeError('learned process closed')
  return out.rstrip('\n')
 def features(self,cmd,cap):
  xs=self.ask(cmd).split()
  if len(xs)%3:raise RuntimeError('learned response invalid')
  weights=collections.defaultdict(float);dist=[]
  for j,w,d in zip(xs[::3],xs[1::3],xs[2::3]):
   j,d,w=int(j),int(d),float(w)
   if j not in self.avail or not 8<d<=MAX_CONTEXT or not 0<w<100:raise RuntimeError('learned feature invalid')
   if d<=cap: weights[j]+=w;dist.append(d)
  return weights,dist
 def prior(self,j):return (self.m.uni[j]+self.alpha)/(self.n+self.alpha*self.v)
 def group(self,k,key):
  m=self.m; lo,hi=m.bounds[k:k+2];i=max(lo,m.left(lo,hi,key,k)-1);row={}
  while i<hi and m.index(i)[5:5+k]<=key:
   b=m.block(i);s=k+2;a,z=0,len(b)//s
   while a<z:
    t=(a+z)//2
    if tuple(b[t*s:t*s+k])<key:a=t+1
    else:z=t
   for j in range(a*s,len(b),s):
    if tuple(b[j:j+k])!=key:break
    tok=b[j+k]
    if tok in row:raise RuntimeError('duplicate compressed context row')
    row[tok]=b[j+k+1]
   i+=1
  return row
 def prepare(self,ctx,decoder,weights):
  tau=DECODERS[decoder]; groups=[]
  for k in range(min(8,len(ctx)),0,-1):
   row=self.group(k,tuple(ctx[-k:][::-1]))
   if row:
    groups.append((row,sum(row.values())))
    if tau is None:break
  stages=[(row,n,min(2048.,max(1.,32.*math.sqrt(len(row)))) if tau=='discount32' else tau) for row,n in reversed(groups)]
  support=set(weights)
  for row,_ in groups:support.update(row)
  norm=1+sum(weights.values())
  def base(j):
   p=self.prior(j)
   if tau is None:
    if groups:
     row,n=groups[0];p=(1-self.mix)*row.get(j,0)/n+self.mix*p
   else:
    for row,n,t in stages:
     p=(max(row.get(j,0)-.75,0.)+(t+.75*len(row))*p)/(n+t) if tau=='discount32' else (row.get(j,0)+t*p)/(n+t)
   return p
  def joint(j):return (base(j)+weights.get(j,0.))/norm
  return support,base,joint
 def top(self,ctx,decoder,weights,ban,penalized,penalty,k=64,verify=False):
  support,base,joint=self.prepare(ctx,decoder,weights)
  # In the complement of context union and learned hits, scores depend only on
  # global prior; adding penalized ids prevents breaking that monotone order.
  support.update(penalized);ids=(support&self.avail)-ban; outsiders=0
  for j in self.order:
   if j in support or j in ban:continue
   ids.add(j);outsiders+=1
   if outsiders>=k:break
  def key(j):return (joint(j)/penalty**penalized.get(j,0),-j)
  chosen=heapq.nlargest(k,ids,key=key)
  if not chosen:raise RuntimeError('no eligible token')
  if verify:
   allids=self.avail-ban
   ref=heapq.nlargest(k,allids,key=key)
   assert chosen==ref, 'sparse union missed a top token'
   for j in chosen:
    if decoder!='discount32':
     assert math.isclose(base(j),self.m.score(ctx[-8:],j,decoder),abs_tol=1e-14,rel_tol=1e-12)
   if decoder=='discount32':
    # Independent compressed-store group lookup and closed-form expansion.
    ref_groups=[self.group(o,tuple(ctx[-o:][::-1])) for o in range(min(8,len(ctx)),0,-1)]
    assert math.isclose(math.fsum(map(base,range(self.v))),1.,abs_tol=1e-12)
    assert math.isclose(math.fsum(map(joint,range(self.v))),1.,abs_tol=1e-12)
    ref_stages=[]
    for row in filter(None,ref_groups):
     t=min(2048.,max(1.,32.*math.sqrt(len(row)))); d=sum(row.values())+t
     ref_stages.append((row,d,t+.75*len(row)))
    for j in set(chosen)|support|{self.order[0]}:
     scale=1.; terms=[]
     for row,d,carry in ref_stages:
      terms.append(scale*max(0.,row.get(j,0)-.75)/d)
      scale*=carry/d
     terms.append(scale*self.prior(j))
     assert math.isclose(base(j),math.fsum(terms),abs_tol=1e-14,rel_tol=1e-12)
  return [(j,key(j)[0],joint(j)) for j in chosen]
 def generate(self,q,emit,cancel=None):
  cancel=cancel or threading.Event()
  now=time.monotonic();ctx=self.enc.encode_ordinary(q['prompt'])
  cap=q['context_tokens']; ctx=ctx[-cap:]
  hist=ctx[:]; out=[]; scores=[]; hits=far=0; secs=0; finish='length'
  assert self.ask('R')=='ready'
  assert self.ask('A '+' '.join(map(str,ctx)))=='ready'
  weights,dists=self.features('P',cap); rng=random.Random(q['seed'])
  rendered='';sent='';decode=codecs.getincrementaldecoder('utf-8')('replace')
  for _ in range(q['max_tokens']):
   if cancel.is_set():finish='cancelled';break
   hits+=bool(dists);far+=any(d>2048 for d in dists)
   recent=collections.Counter(hist[-64:]); rep=q['repetition_penalty']
   penalized={j:min(2,x) for j,x in recent.items()} if rep!=1 else {}
   ban=set(self.stop)
   if q['no_repeat_ngram']==4 and len(hist)>=3:
    tail=hist[-3:]
    ban.update(hist[i+3] for i in range(len(hist)-3) if hist[i:i+3]==tail)
   options=self.top(hist, q['decoder'],weights,ban,penalized,rep)
   if cancel.is_set():finish='cancelled';break
   if q['temperature']==0:j,_,prob=options[0]
   else:
    scale=[(p/options[0][1])**(1/q['temperature']) for _,p,_ in options]
    j,_,prob=rng.choices(options,weights=scale,k=1)[0]
   out.append(j);scores.append(-math.log2(prob));hist.append(j)
   rendered+=decode.decode(self.enc.decode_single_token_bytes(j))
   if not q['continue_after_separator'] and SEP in rendered:
    rendered=rendered.split(SEP,1)[0];finish='separator'
   if rendered[len(sent):]:emit({'event':'delta','text':rendered[len(sent):]});sent=rendered
   if finish=='separator':break
   weights,dists=self.features('N '+str(j),cap)
  if finish!='separator':
   final=decode.decode(b'',final=True)
   if final:rendered+=final;emit({'event':'delta','text':final})
  elapsed=time.monotonic()-now
  return {'model':'agi-counts-6200m','text':rendered,'tokens_generated':len(out),'requested_tokens':q['max_tokens'],'decoder':q['decoder'],'stop_reason':finish,'elapsed_seconds':elapsed,'server_elapsed_seconds':elapsed,'context_tokens':cap,'working_context_tokens':cap,'learned_context_tokens':4096,'learned_active_steps':hits,'learned_steps_over_2048':far,'stats':{'input_tokens':len(ctx),'tokens_per_second':len(out)/max(elapsed,1e-9),'mean_base_bits_per_generated_token':sum(scores)/len(scores) if scores else None,'temperature':q['temperature'],'seed':q['seed'],'top_k':64,'server_includes_model_load':False}}

def parse(data):
 if not isinstance(data,dict):raise ValueError('expected JSON object')
 p=data['prompt']
 if not isinstance(p,str) or not 1<=len(p.encode('utf8'))<=32000:raise ValueError('prompt outside 1–32000 UTF-8 bytes')
 out={}
 for name,default,lo,hi in [('max_tokens',DEFAULT_OUTPUT,1,MAX_OUTPUT),('context_tokens',4096,1,4096),('seed',42,0,2**31-1),('no_repeat_ngram',4,0,4),('repetition_penalty',1.15,1.,2.),('temperature',.7,0,1.5)]:
  val=data.get(name,default); types=(int,) if isinstance(default,int) else (int,float)
  if type(val) not in types or not lo<=val<=hi:raise ValueError(name+' out of range')
  out[name]=val
 if out['no_repeat_ngram'] not in (0,4):raise ValueError('no_repeat_ngram must be 0 or 4')
 d=data.get('decoder','fast')
 if d not in DECODERS:raise ValueError('unknown decoder')
 continue_after=data.get('continue_after_separator',False)
 if not isinstance(continue_after,bool):raise ValueError('invalid separator control')
 request_id=data.get('request_id') or uuid.uuid4().hex
 if not isinstance(request_id,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}',request_id):raise ValueError('invalid request_id')
 out.update(prompt=p,decoder=d,continue_after_separator=continue_after,request_id=request_id)
 return out

class Server(ThreadingHTTPServer):
 daemon_threads=True
 block_on_close=False
 request_queue_size=16
 def __init__(self,address,handler):
  super().__init__(address,handler)
  self.generation_lock=threading.Lock()
  self.state_lock=threading.Lock()
  self.active={}
 def status(self):
  alive=self.model.proc.poll() is None
  with self.state_lock: busy=bool(self.active)
  return {'state':'ready' if alive else 'error','phase':'ready' if alive else 'error','model':'agi-counts-6200m','model_loaded':alive,'busy':busy,'progress':1. if alive else 0.,'tokenizer':'o200k_base','trained_tokens':6200000000,'target_tokens':6200000000,'table_entries':6200000000,'target_table_entries':6200000000,'context_tokens':4096,'learned_context_tokens':4096,'native_count_context_tokens':8,'working_context_tokens_max':4096,'max_output_tokens':MAX_OUTPUT,'default_output_tokens':DEFAULT_OUTPUT,'streaming':True,'stream_required_above_tokens':0,'default_decoder':'fast','decoders':list(DECODERS),'release_revision':EXPECTED,'archive_sha256':ARCHIVE_SHA,'archive_bytes':42452251279,'cancel_supported':True,'generation_deadline_seconds':None,'runtime_version':'20261211-6200m-canary-v1'}
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def setup(self):
  self.request.settimeout(30);super().setup()
 def response(self,d,code=200):
  body=json.dumps(d).encode();self.send_response(code);self.send_header('Content-Type','application/json');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
 def read_json(self):
  n=int(self.headers.get('Content-Length',''))
  if not 0<n<=65536:raise ValueError('request size outside limits')
  data=json.loads(self.rfile.read(n))
  if not isinstance(data,dict):raise ValueError('expected object')
  return data
 def do_GET(self):
  if self.path!='/status':return self.response({'error':'not found'},404)
  data=self.server.status()
  return self.response(data,200 if data['model_loaded'] else 503)
 def do_POST(self):
  if self.path not in ('/generate','/cancel'):return self.response({'error':'not found'},404)
  try:
   data=self.read_json()
   if self.path=='/cancel':
    request_id=data.get('request_id')
    if not isinstance(request_id,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}',request_id):raise ValueError('invalid request_id')
    with self.server.state_lock:
     event=self.server.active.get(request_id)
     if event:event.set()
    return self.response({'request_id':request_id,'cancelled':event is not None})
   q=parse(data)
  except (ValueError,KeyError,TypeError,UnicodeError) as e:return self.response({'error':str(e)},400)
  if not self.server.generation_lock.acquire(False):return self.response({'error':'6.2B busy; retry shortly'},429)
  cancel=threading.Event()
  with self.server.state_lock:self.server.active[q['request_id']]=cancel
  try:
   self.send_response(200);self.send_header('Content-Type','application/x-ndjson; charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('X-Accel-Buffering','no');self.end_headers()
   def emit(row):
    row=dict(row,request_id=q['request_id'])
    self.wfile.write(json.dumps(row,ensure_ascii=False).encode()+b'\n');self.wfile.flush()
   try:
    result=self.server.model.generate(q,emit,cancel)
    result['request_id']=q['request_id']
    emit({'event':'done','result':result})
   except (BrokenPipeError,ConnectionResetError,TimeoutError):cancel.set()
   except Exception as e:
    print('generation error',type(e).__name__,flush=True)
    try:emit({'event':'error','error':'inference failed'})
    except OSError:pass
  finally:
   cancel.set()
   with self.server.state_lock:self.server.active.pop(q['request_id'],None)
   self.server.generation_lock.release()

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--learned',type=Path,required=True);p.add_argument('--port',type=int,default=18532)
 p.add_argument('--self-test',action='store_true')
 x=p.parse_args();assert (x.root/SHORT_NAME).stat().st_size==42452251279
 r=Runtime(x.root,x.learned.resolve())
 if x.self_test:
  examples=["", "Alex: My favourite colour is violet.", "the", " I have found that", " 1 + 1 equals "]
  # Real trained long cue, with two exact cue tokens spaced >2,048 apart.
  cue=r.enc.encode_ordinary(" The colour is")
  ids=cue+[r.enc.encode_ordinary(" violet")[0]]+[r.enc.encode_ordinary(" x")[0]]*3654+cue
  r.ask('R');r.ask('A '+' '.join(map(str,ids)));weights,dist=r.features('P',4096)
  assert weights and max(dist)>2048,(weights,dist)
  for text in examples:
   ctx=r.enc.encode_ordinary(text)
   for dec in DECODERS:r.top(ctx,dec,weights,set(r.stop),{1:2,10:1},1.15,k=64,verify=True)
  for dec in DECODERS:
   q=parse(dict(prompt=r.enc.decode(ids),decoder=dec,context_tokens=4096,max_tokens=8,temperature=0))
   ev=[];g=r.generate(q,ev.append)
   assert g['tokens_generated']==8 and g['learned_steps_over_2048']>0 and ev
   print(json.dumps({'decoder':dec,'dense_parity_prompts':len(examples),'stream_deltas':len(ev),'long_steps':g['learned_steps_over_2048'],'elapsed':g['elapsed_seconds']}),flush=True)
  return
 server=Server(('127.0.0.1',x.port),Handler);server.model=r
 try:server.serve_forever()
 finally:
  server.server_close()
  with server.state_lock:
   for event in server.active.values():event.set()
  r.proc.terminate()
  try:r.proc.wait(5)
  except subprocess.TimeoutExpired:r.proc.kill()
  r.m.close()

if __name__=='__main__':main()

