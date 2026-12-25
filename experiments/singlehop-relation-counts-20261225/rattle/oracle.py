"""Independent finite source-index oracle, not a Rattle compiler verdict."""
import json,pathlib,hashlib,itertools
p=pathlib.Path(__file__).parent
valid=invalid=0;bad_end=bad_len=0;boundary=[]
for n in range(0,25):
 source=tuple(range(n))
 for base,s,e in itertools.product(range(n+2),repeat=3):
  a=base+s;b=base+e
  # Independent slicing reference: ensure exact length, no silent Python clipping.
  ref=source[a:b];legal=0<=base<=n and 0<=s<e and len(ref)==e-s
  check=base<=n and s<e and e<=n-base
  assert check==legal,(n,base,s,e)
  if not check:invalid+=1;continue
  valid+=1
  assert a<b<=n and len(ref)==b-a==e-s
  bad_end+=int(b+1 != a+len(ref) or b+1>n)
  bad_len+=int(e-s-1!=len(ref))
  if not boundary and b==n:boundary=[n,base,s,e]
# Edge values outside finite interior; actual 1 MiB cap.
for n,base,s,e in [(1048576,0,0,1048576),(1048576,1048575,0,1),(1048576,500000,1,548576)]:
 assert 0<=base+s<base+e<=n and base+e-(base+s)==e-s
r={'scope':'independent finite character-index oracle, no Rattle verification/native executable/Unicode proof','valid':valid,'invalid':invalid,'end_mutant_mismatch':bad_end,'length_mutant_mismatch':bad_len,'boundary_witness':boundary,'large_boundary_cases':3}
(p/'oracle-receipt.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
