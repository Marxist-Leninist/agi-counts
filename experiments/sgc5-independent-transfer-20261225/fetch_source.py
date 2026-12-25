"""Retrieve exact public peer engine source from immutable GitHub commit."""
import pathlib,hashlib,urllib.request
base='https://raw.githubusercontent.com/Marxist-Leninist/agi-counts-chat/f588c8661112be4ebb1c6052a147dfd409cf6458/'
files=[('web/sgc4_engine.js','sgc4_engine.js',20220,'589cc4d12f0e1e2ca63543aebf7631ac715c765d'),('web/sgc5_engine.js','sgc5_engine.js',18203,'4f0055731c23ebfba2a870ae96212adaa3cfe221'),('web/sgc5_app.js','sgc5_app.js',16166,'613ee8b4fa7a272282d4f06157cca2e1f6f7ca88'),('benchmarks/sgc5_parity_fixtures.json','sgc5_parity_fixtures.json',5829,'bebcee20f17541938f1665952c3d7aec0aa338af')]
for src,dst,n,h in files:
 with urllib.request.urlopen(base+src,timeout=45) as r:b=r.read(n+1)
 assert len(b)==n and hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==h
 with pathlib.Path(dst).open('xb') as f:f.write(b)
 print(dst,h)
