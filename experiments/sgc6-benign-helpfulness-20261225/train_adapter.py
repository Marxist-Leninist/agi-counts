"""Bounded trainable residual logits on the actual frozen CountRes final hidden state."""
import pathlib,json,hashlib,time,re
import numpy as np
P=pathlib.Path('.')
def sha(n):return hashlib.sha256((P/n).read_bytes()).hexdigest()
def read(n):return json.loads((P/n).read_text())
def emit(n,x):
 t=P/(n+'.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');t.replace(P/n)
def guard():
 a=int(re.search(r'MemAvailable:\s+(\d+)',pathlib.Path('/proc/meminfo').read_text()).group(1));rss=int(re.search(r'VmRSS:\s+(\d+)',pathlib.Path('/proc/self/status').read_text()).group(1))
 assert a>2097152 and rss<800000,(a,rss)
assert sha('train-frozen.json')=='f8d870136916f5c87f2dc9227154e08a03dd94fa8a2856b1b68807ce76b47a14'
r=read('teacher-receipt.json');assert r['train_sha']==sha('train-frozen.json')
source_weights={'everyday_train':.60,'squad_train_answerable':.20,'squad_train_impossible':.20}
def arrays(split):
 H=[];L=[];T=[];groups=[];w=[];entries=[m for m in r['manifest'] if m['split']==split]
 by={s:sum(x['source']==s for x in entries) for s in source_weights}
 assert all(n>0 for n in by.values())
 for q in entries:
  f=q['files'];n=q['targets']
  for k in f:assert sha(f[k]['file'])==f[k]['sha256'] and (P/f[k]['file']).stat().st_size==f[k]['bytes']
  H.append(np.fromfile(f['h']['file'],dtype='<f4').reshape(n,288));L.append(np.fromfile(f['l']['file'],dtype='<f4').reshape(n,4096));T.append(np.fromfile(f['t']['file'],dtype='<u2').astype(np.int64))
  groups.extend([q['source']]*n);w.extend([source_weights[q['source']]/(by[q['source']]*n)]*n)
 return np.concatenate(H),np.concatenate(L),np.concatenate(T),np.array(groups),np.array(w,dtype=np.float64)
H,L,T,G,W=arrays('train');Hd,Ld,Td,Gd,Wd=arrays('dev')
assert np.isfinite(H).all() and np.isfinite(L).all() and T.max()<4096 and T.min()>=0
rng=np.random.default_rng(6026);proj=rng.normal(0,1/np.sqrt(32),size=(288,32)).astype(np.float32)
def norm(h):return h/np.maximum(np.linalg.norm(h,axis=1,keepdims=True),1e-9)
A=norm(H)@proj;B=norm(Hd)@proj;mu=A.mean(axis=0).astype(np.float32);std=np.maximum(A.std(axis=0),1e-4).astype(np.float32)
def features(a):return np.column_stack([np.clip((a-mu)/std,-4,4),np.ones(len(a),dtype=np.float32)]).astype(np.float32)
X=features(A);Xd=features(B);weights=np.zeros((33,4096),dtype=np.float32);m=np.zeros_like(weights);v=np.zeros_like(weights)
bound=2.;lr=.025;steps=240;batch=32;beta1=.9;beta2=.999
def logits(base,x,w,s):return base+s*bound*np.tanh((x@w)/bound)
def nll(base,x,t,groups,w,model,s):
 y=logits(base,x,model,s);z=y-y.max(axis=1,keepdims=True);logsum=np.log(np.exp(z).sum(axis=1));loss=logsum-z[np.arange(len(t)),t]
 return {'weighted_nll':float(np.sum(loss*w)/w.sum()),'unweighted_nll':float(loss.mean()),'by_source':{g:float(loss[groups==g].mean()) for g in source_weights}}
base=nll(Ld,Xd,Td,Gd,Wd,weights,0);start=time.monotonic()
for k in range(1,steps+1):
 if k%20==1:guard()
 ii=rng.choice(len(T),size=batch,replace=True,p=W/W.sum());x=X[ii];raw=x@weights;th=np.tanh(raw/bound);z=L[ii]+bound*th;z-=z.max(axis=1,keepdims=True);p=np.exp(z);p/=p.sum(axis=1,keepdims=True);p[np.arange(batch),T[ii]]-=1
 grad=x.T@(p*(1-th*th))/batch+.0005*weights
 gnorm=np.linalg.norm(grad);grad*=min(1.,1./max(gnorm,1e-9))
 m=beta1*m+(1-beta1)*grad;v=beta2*v+(1-beta2)*(grad*grad);weights-=lr*(m/(1-beta1**k))/(np.sqrt(v/(1-beta2**k))+1e-8)
 assert np.isfinite(weights).all()
 if k%60==0:print(k,nll(Ld,Xd,Td,Gd,Wd,weights,1),flush=True)
# Fixed source DEV selection only: weighted improvement and no >0.05 nats mean source loss regression.
candidates={str(s):nll(Ld,Xd,Td,Gd,Wd,weights,s) for s in [0,.5,1]}
eligible=[s for s in [.5,1] if candidates[str(s)]['weighted_nll']<base['weighted_nll'] and all(candidates[str(s)]['by_source'][g]<=base['by_source'][g]+.05 for g in source_weights)]
selected=min(eligible,key=lambda s:candidates[str(s)]['weighted_nll']) if eligible else 0
np.savez_compressed('adapter-private.npz',proj=proj,mu=mu,std=std,weights=weights)
raw=proj.astype('<f4').tobytes()+mu.astype('<f4').tobytes()+std.astype('<f4').tobytes()+weights.astype('<f4').tobytes();(P/'adapter-private.f32').write_bytes(raw)
receipt={'scope':'Train actual residual weight matrix over fixed random projection of frozen CountRes native final hidden states. No backbone change, no refusal-token-specific objective, no safety routing change. Teacher-forced actual logits with counts and complete source prompts. Source DEV selection before any candidate panel generation; per-source no-regression guard.','train_frozen_sha':sha('train-frozen.json'),'teacher_receipt_sha':sha('teacher-receipt.json'),'source_dev':base,'candidates':candidates,'selected_scale':selected,'selected_by':'source DEV weighted NLL improvement and no source mean NLL increase >0.05 nats; scale set {0,.5,1}, no TEST','params':weights.size,'projection_dims':[288,32],'weight_dims':[33,4096],'bound':bound,'steps':steps,'train_targets':len(T),'dev_targets':len(Td),'elapsed_s':time.monotonic()-start,'source_train_targets':{g:int(sum(G==g)) for g in source_weights},'source_dev_targets':{g:int(sum(Gd==g)) for g in source_weights},'private_weights_sha':sha('adapter-private.f32'),'private_npz_sha':sha('adapter-private.npz')}
emit('adapter-receipt.json',receipt);print(json.dumps(receipt),flush=True)
