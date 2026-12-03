import argparse,hashlib,json,pathlib,runpy,sys,statistics,time
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
ap=argparse.ArgumentParser();ap.add_argument('--counts-benchmark',required=True);ap.add_argument('--source',required=True);ap.add_argument('--checkpoint',required=True);ap.add_argument('--counts-output',required=True);ap.add_argument('--qwen',required=True);ap.add_argument('--qwen-output',required=True);a=ap.parse_args();out=a.qwen_output
base=pathlib.Path(a.qwen); files={'model.safetensors':'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b','tokenizer.json':'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4','config.json':'660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd'}
for file,expect in files.items():
 with (base/file).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==expect,file
sys.argv=[a.counts_benchmark,'--source',a.source,'--checkpoint',a.checkpoint,'--output',a.counts_output]
data=runpy.run_path(a.counts_benchmark);cases=data['cases']
assert len(cases)==768 and data['frozen']=='f9209818468ae0fc37e28164ccba143a68a975f4c4edc9eb3cf9acd76ed77875'
assert torch.cuda.is_available()
t=time.monotonic()
tok=AutoTokenizer.from_pretrained(base,trust_remote_code=False,local_files_only=True,padding_side='left')
for possible in ('A','B'):
 assert len(tok.encode(possible,add_special_tokens=False))==1
labels=[tok.encode(s,add_special_tokens=False)[0] for s in ('A','B')]
model=AutoModelForCausalLM.from_pretrained(base,trust_remote_code=False,local_files_only=True,dtype=torch.float16,attn_implementation='sdpa').eval().to('cuda')
load_s=time.monotonic()-t
times=[]; preds=[]
with torch.inference_mode():
 for i in range(0,len(cases),24):
  batch=cases[i:i+24];ts=time.perf_counter()
  inputs=tok([p+q for h,p,q,y in batch],return_tensors='pt',padding=True,add_special_tokens=False).to('cuda')
  position_ids=inputs.attention_mask.long().cumsum(-1)-1;position_ids.masked_fill_(inputs.attention_mask==0,0)
  logits=model(**inputs,position_ids=position_ids,logits_to_keep=1,use_cache=False).logits[:,0,:].float()
  sub=logits[:,labels];p=torch.softmax(sub,dim=-1).cpu().tolist(); top=logits.argmax(dim=-1).cpu().tolist()
  times.append(time.perf_counter()-ts)
  for j,(scores,z) in enumerate(zip(p,top)):
   if i==0 and j<3:
    individual=tok(batch[j][1]+batch[j][2],return_tensors='pt',add_special_tokens=False).to('cuda')
    one=model(**individual,logits_to_keep=1,use_cache=False).logits[0,0,:].float()
    assert (torch.softmax(one[labels],dim=-1)-torch.tensor(scores,device='cuda')).abs().max().item()<.02
   preds.append((65+int(scores[1]>scores[0]),tok.decode([z],skip_special_tokens=False,clean_up_tokenization_spaces=False),z))
  if i%192==0:print('CUDA progress',i,len(cases),flush=True)
rows={h:dict(n=0,forced=0,full=0,full_A_or_B=0,space_accepted=0,both_counterfactuals_correct_forced=0) for h in (1,2,3)}
for j,((h,p,q,y),(v,w,z)) in enumerate(zip(cases,preds)):
 r=rows[h];r['n']+=1;r['forced']+=v==y;r['full']+=w==chr(y);r['full_A_or_B']+=w in ('A','B')
 r['space_accepted']+=w.lstrip(' ')==chr(y)
 if j%2:r['both_counterfactuals_correct_forced']+=(v==y and preds[j-1][0]==cases[j-1][3])
cs=data['res']; main={m:100*sum(t['forced'] for t in cs[m].values())/768 for m in ('native_only','stock_retrieval','sparse_soft_default')};main['qwen3_0_6b_frozen']=100*sum(x['forced'] for x in rows.values())/768
report=dict(fixture_sha=data['frozen'],qwen_files=files,token_ids=labels,exact_prompts='identical raw text, no chat wrapper, no extra instructions',gpu=torch.cuda.get_device_name(0),qwen_by_tier=rows,rank_forced_only=sorted(main,key=lambda m:(-main[m],m)),index_forced_only=main,reference_and_shortcuts_separate=True,load_s=load_s,batch_size=24,batch_median_s=statistics.median(times),end_to_end_inference_s=sum(times),gpu_peak_bytes=torch.cuda.max_memory_allocated(),example_us_qty=sum(times)*1e6/768)
with open(out,'x') as f:json.dump(report,f,indent=2,sort_keys=True)
print('Paired result',json.dumps(report),flush=True)
