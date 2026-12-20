"""256 sorted checkpoint slices; write a key at every 512th record incl. first."""
import hashlib,mmap,os,pathlib,struct,sys
model,index,out=map(pathlib.Path,sys.argv[1:])
b=index.read_bytes(); assert len(b)==2096 and b[:8]==b'SGIDX100'
with model.open('rb') as f:
    assert hashlib.file_digest(f,'sha256').digest()==b[8:40]
    f.seek(0)
    h=f.read(28);assert h[:8]==b'SGCT100M'
    rows,=struct.unpack_from('<Q',h,8)
    stops=struct.unpack_from('<257Q',b,40);assert stops[0]==0 and stops[-1]==rows
    slices=[]
    with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
        for a,z in zip(stops,stops[1:]):
            vals=[struct.unpack_from('<Q',m,28+12*i)[0] for i in range(a,z,512)]
            assert all(a<b for a,b in zip(vals,vals[1:])); slices.append(vals)
partial=out.with_suffix('.partial')
with partial.open('xb') as f:
    f.write(b'SGFENCE1'+b[8:40]+struct.pack('<I',512))
    for vals in slices:f.write(struct.pack('<I',len(vals)))
    for vals in slices:
        for v in vals:f.write(struct.pack('<Q',v))
    f.flush();os.fsync(f.fileno())
os.replace(partial,out)
print(out.stat().st_size,sum(map(len,slices)),flush=True)
