import json, hashlib, urllib.request, pathlib, concurrent.futures
manifest=json.load(open('assets.json'))
assets=manifest['assets']+[{'name':'neural_engine.js','bytes':34249,'sha256':'c0b97101e37edbff96a19d1f693cf2dff596089a2256d057b57335ebcb1ead36','url':'https://raw.githubusercontent.com/Marxist-Leninist/agi-counts-chat/766f801b57da80f26437ec191208198c50569e15/web/neural_engine.js'}]
def fetch(a):
 with urllib.request.urlopen(a['url'],timeout=90) as r: b=r.read(a['bytes']+1)
 assert len(b)==a['bytes'] and hashlib.sha256(b).hexdigest()==a['sha256'],a['name']
 pathlib.Path(a['name']).write_bytes(b)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(fetch,assets))
