import json,urllib.request,hashlib,pathlib,concurrent.futures
base='https://huggingface.co';repo='rajpurkar/squad_v2'
def get(u,n=30000000):return urllib.request.urlopen(u,timeout=90).read(n)
m=json.loads(get(base+'/api/datasets/'+repo));rev=m['sha'];assert m['cardData']['license']==['cc-by-sa-4.0'],m.get('cardData')
tree=json.loads(get(base+'/api/datasets/'+repo+'/tree/'+rev+'/squad_v2'))
wanted={'train-00000-of-00001.parquet':16369982,'validation-00000-of-00001.parquet':1350511}
def fetch(x):
 n=x['path'].split('/')[-1]; assert x['size']==wanted[n] and x['lfs']['oid']
 url=base+'/datasets/'+repo+'/resolve/'+rev+'/'+x['path']; b=get(url,x['size']+1); assert len(b)==x['size'] and hashlib.sha256(b).hexdigest()==x['lfs']['oid'];pathlib.Path(n).write_bytes(b);return {'file':n,'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest(),'url':url}
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex: a=list(ex.map(fetch,[x for x in tree if x['path'].split('/')[-1] in wanted]))
assert len(a)==2
out={'repo':repo,'revision':rev,'license':m['cardData']['license'][0],'assets':a};pathlib.Path('data-pins.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
