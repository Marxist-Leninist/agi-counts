"""Exercise boundary rows and corrupted hints with synthetic, sorted buckets."""
import hashlib,sys,subprocess,struct,tempfile
from pathlib import Path
from fences import build

def test(old,new):
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        ix=p/'buckets.idx'
        file=p/'test.ckpt'
        side=p/'buckets.idx.blocks'
        prefix=(2<<36)|(7<<18)|8
        def request(bin_,seed='77'):
            return subprocess.run([bin_,str(file),str(ix),str(n),'1','7,8','1',seed,'4'],
                                  timeout=5,capture_output=True)
        def expect_fail():
            r=request(new)
            assert r.returncode>0 and not r.stdout,(r.returncode,r.stdout)
        for start in [0,1,126,127,128,129,255,256,257]:
            for hits in [1,128,129,257]:
                keys=[(prefix<<18)-start+i for i in range(start+hits)]
                keys.extend([((prefix+1)<<18)+i for i in range(15)])
                n=len(keys)
                data=struct.pack('<8sQQI',b'SGCT100M',n,n,1)+b''.join(struct.pack('<QI',key,1) for key in keys)
                file.write_bytes(data)
                ix.write_bytes(b'SGIDX100'+hashlib.sha256(data).digest()+struct.pack('<257Q',0,*([n]*256)))
                if side.exists(): side.unlink()
                build(file,ix,side)
                for seed in ('0','1','77','2147483646'):
                    ref=request(old,seed)
                    got=request(new,seed)
                    assert ref.returncode==got.returncode==0 and got.stdout==ref.stdout
        valid=side.read_bytes()
        for faulty in [valid[:-1],b'badmagic'+valid[8:],valid[:8]+bytes(32)+valid[40:],valid[:40]+bytes(len(valid)-40),valid[:40]+b'\xff'*(len(valid)-40)]:
            side.write_bytes(faulty)
            expect_fail()
        print('PASS 144 sampled comparisons, 5 negative cases')
if __name__=='__main__': test(*sys.argv[1:])
