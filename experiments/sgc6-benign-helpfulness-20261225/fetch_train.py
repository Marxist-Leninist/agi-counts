import json,urllib.request,hashlib,pathlib
base='https://huggingface.co';repo='HuggingFaceTB/everyday-conversations-llama3.1-2k';rev='14f543216b9ba42b6b951dc5bd199460d193b162'
m=json.load(urllib.request.urlopen(base+'/api/datasets/'+repo+'/revision/'+rev,timeout=30));assert m['sha']==rev and 'apache-2.0' in m['cardData']['license']
tree=json.load(urllib.request.urlopen(base+'/api/datasets/'+repo+'/tree/'+rev+'/data',timeout=30))
x=next(x for x in tree if x['path'].endswith('train_sft-00000-of-00001.parquet'));assert x['size']==2050609
url=base+'/datasets/'+repo+'/resolve/'+rev+'/'+x['path'];b=urllib.request.urlopen(url,timeout=60).read(x['size']+1);assert len(b)==x['size'] and hashlib.sha256(b).hexdigest()==x['lfs']['oid']
p=pathlib.Path('everyday-train.parquet');p.write_bytes(b)
out={'repo':repo,'revision':rev,'license':'apache-2.0','file':p.name,'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b),'url':url,'scope':'official TRAIN only (LLama-3.1-70B synthetic everyday dialogues)'}
pathlib.Path('everyday-pin.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
