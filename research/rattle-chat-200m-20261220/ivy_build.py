"""Build native Ivy Bridge variants of two pinned Rattle Counts executables.
Use only with these exact baseline artifacts and the Rattle native-v2 memory fixture.
All originals stay intact. This is an experimental post-link step with no theorem.
"""
from pathlib import Path
import hashlib,sys,tempfile,subprocess
from shutil import copyfile
sha=lambda b:hashlib.sha256(b).hexdigest()

def assemble(body):
    with tempfile.TemporaryDirectory() as tmp:
        obj=Path(tmp)/'bits.o'
        raw=Path(tmp)/'bits.bin'
        subprocess.run(['as','--64','-o',obj,'-'],input=('.text\n'+body+'\n').encode(),check=True)
        subprocess.run(['objcopy','-O','binary','-j','.text',obj,raw],check=True)
        return raw.read_bytes()

def check(x):
    if not x: raise ValueError('unexpected compiler or fixture layout')

# The baseline has a redundant OR or SUB and a spill followed by an immediate
# reload. Replace those operations along with the count instruction.
ctz=assemble("bsfq %rax,%rax\njnz 1f\nmovl $64,%eax\n1:")
clz=assemble("bsrq %rax,%rax\njnz 1f\nmovl $127,%eax\n1: xorl $63,%eax")
fixture=Path(sys.argv[1]).read_bytes()
check(sha(fixture)=='10a7e4f45317f0c25ef49adcf5ae650cb422b7dd82f38d07101f781b820adeeb')
scalar=[fixture[pos:pos+n] for pos,n in [(0x13e30,102),(0x14170,27),(0x14290,68)]]
check(sha(b''.join(scalar))=='93ae16930d45a02715c07ada227e9331a15f604ed8c6eacd42a48503b9f514fd')
for name,digest,base,bits in [
 ('partition/partition','12e959be82c4f25a253b197f3ac1f670d254f6441c39007689129e7721c0e0a3',0x896c0,
  [(0x1b095,ctz),(0x22c19,ctz),(0x22cf9,clz)]),
 ('merge/resumable','fb2e9d26783a0246b1ccc057dacdcaed720890c808dbc9d12410d06123272d60',0x88550,
  [(0x1b585,ctz)])]:
    data=bytearray(Path(name).read_bytes())
    check(sha(data)==digest)
    for code,offset,extent in zip(scalar,[0,0x340,0x460],[0x331,0x117,0x1e6]):
        data[base+offset:base+offset+extent]=code.ljust(extent,b'\xcc')
    for at,code in bits:
        check(len(code)<=17)
        data[at:at+17]=code.ljust(17,b'\x90')
    # u32 CTZ has nonzero upper bits, so BSF always has defined output.
    old=bytes.fromhex('480bc2f3480fbcc0')
    check(data.count(old)==1)
    data=data.replace(old,bytes.fromhex('480bc290480fbcc0'))
    out=Path('ivy')/name
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('xb') as handle: handle.write(data)
    out.chmod(0o700)
    print(out,sha(data))
for name in ['feeder.py','train.py','verify.py','runtime.py','smoke.py']:
    copyfile(name,Path('ivy')/name)
