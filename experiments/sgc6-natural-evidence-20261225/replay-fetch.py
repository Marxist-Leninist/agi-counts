"""Exact pinned public dataset replay, without reading current main or using credentials."""
from pathlib import Path
import json,urllib.request,hashlib
for a in json.load(open('data-pins.json'))['assets']:
 with urllib.request.urlopen(a['url'],timeout=90) as r:b=r.read(a['bytes']+1)
 assert len(b)==a['bytes'] and hashlib.sha256(b).hexdigest()==a['sha256']
 Path(a['file']).write_bytes(b)
