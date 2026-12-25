import urllib.request,hashlib,json,pathlib,concurrent.futures
repo='ScAGI/agi-counts-chat';rev='ca09d467fadfc9077cccb76c1c029bb134c42552'
assets=[('scagi_counts_chat_web.sgc4',10689542,'9979795d52857b9479e627fa5c1fe62da24003d8d1ca12b823aa80dadba9cb1f'),('scagi_counts_v5_web.sgc4',11883234,'7274694f567e9de5915eab8ae2d47b0ac7f55085ed07e81d1f50a9e56b8b8d12'),('scagi_counts_v5_web.sgs5',1383580,'103f160f12a1b65a72624759e6d846e93c95c4ff2dd7e528cd0e3248675f65b4'),('tok_r50k_4096.bin',46349,'22b703cfb72b395681d78101b7d16e66b1f01a441971fa3311914edd63fc24e1')]
def get(x):
 n,size,h=x;u='https://huggingface.co/'+repo+'/resolve/'+rev+'/checkpoints/'+n;p=pathlib.Path(n)
 with urllib.request.urlopen(u,timeout=90) as r:b=r.read(size+1)
 assert len(b)==size and hashlib.sha256(b).hexdigest()==h
 p.write_bytes(b);print('verified',n,size,h,flush=True);return {'file':n,'bytes':size,'sha256':h,'url':u}
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:r=list(ex.map(get,assets))
pathlib.Path('asset-manifest.json').write_text(json.dumps({'repo':repo,'revision':rev,'assets':r},indent=2)+'\n')
