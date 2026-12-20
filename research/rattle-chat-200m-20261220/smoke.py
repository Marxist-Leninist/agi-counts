"""Small deterministic fixture only. Tests use isolated data and never touch production."""
from collections import Counter
import json
from pathlib import Path
import resource
import struct
import subprocess
from runtime import executable
import tempfile

from train import HERE, MERGE, PART, run, sha, require, receipt, CAP, BODY, TARGET
from verify import verify


def rejects(call, phrase):
    try:
        call()
    except (RuntimeError, ValueError) as e:
        require(phrase in str(e), f'wrong error {e}')
        return
    raise RuntimeError('unexpected acceptance of ' + phrase)


def compact_test(parent):
    root = Path(tempfile.mkdtemp(dir=parent, prefix='test-'))
    data = root/'tokenized'
    data.mkdir()
    pack = data/'train.pack'
    expected = Counter()
    docs = body = total = 0
    with pack.open('xb') as f:
        for offset in range(512):
            seq = [(0, 12), (1, 30+offset%14), (1, 45), (0, 17), (2, 108+offset%67),
                   (2, 36+offset%11), (0, 99)]
            f.write(struct.pack('<I', len(seq)))
            docs += 1
            total += len(seq)
            signature = 0
            for i, (role,t) in enumerate(seq):
                f.write(struct.pack('<I', (role<<18)|t))
                if role:
                    body += 1
                if role == 1:
                    signature = (33*(signature if seq[i-1][0]==1 else 0)+t+1)%262144
                expected[t] += 1
                if i:
                    expected[(1<<54)|(seq[i-1][1]<<18)|t] += 1
                if i >= 2:
                    expected[(2<<54)|(seq[i-2][1]<<36)|(seq[i-1][1]<<18)|t] += 1
                if role == 2:
                    prev = seq[i-1][1] if seq[i-1][0] == 2 else 262143
                    expected[(3<<54)|(signature<<36)|(prev<<18)|t] += 1
    receipt(data/'train.json', dict(binary_bytes=pack.stat().st_size, train_docs=docs,
            generated_content_tokens=body, template_inclusive_tokens=total,
            partition_input_sha256=sha(pack)))
    rejects(lambda: run(root, TARGET, BODY, 0), 'shortfall')
    first = run(root, 700, body, 0)
    require(len(expected) == first['distinct_candidates'], 'distinct mismatch')
    def order(key):
        bucket = 0
        for shift in range(0,56,8):
            bucket ^= (key>>shift) & 255
        return bucket, key
    best = sorted(expected, key=lambda k: (-expected[k], *order(k)))[:700]
    checkpoint = root/'verified/200m.ckpt'
    raw = checkpoint.read_bytes()
    require(list(struct.iter_unpack('<QI', raw[28:])) == [(k,expected[k]) for k in sorted(best, key=order)],
            'oracle mismatch')
    times = [f.stat().st_mtime_ns for f in sorted((root/'compact').glob('*.u64le'))]
    other = run(root, 700, body, 0)
    require(other == first and times == [f.stat().st_mtime_ns for f in sorted((root/'compact').glob('*.u64le'))],
            'resume mismatch')
    altered = root/'wrong.ckpt'
    altered.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
    rejects(lambda: verify(root, altered, 700), 'wrong selection')
    empty = root/'not-enough.ckpt'
    result = subprocess.run([*executable(MERGE),'rank',root/'compact',str(TARGET),empty],capture_output=True)
    require(result.returncode and b'NEED_MORE_DATA' in result.stderr and not empty.exists(), 'shortfall')
    reject = root/'over-cap'
    result = subprocess.run([*executable(PART),pack,reject,str(CAP+1)],capture_output=True)
    require(result.returncode and not reject.exists(), 'cap')
    result = subprocess.run([*executable(MERGE),'rank',root/'compact',str(TARGET+1),empty],capture_output=True)
    require(result.returncode and b'NEED_MORE_DATA' not in result.stderr and not empty.exists(), 'target')
    corrupt = root/'compact/part-0.u64le'
    with corrupt.open('ab') as f:
        f.write(b'X')
    rejects(lambda: run(root,700,body,0), 'bad compact bucket')
    print(json.dumps({'fixture_only':True, 'oracle_match':True, 'resume_match':True,
          'rejects':['content shortfall','bad output','entry shortfall','over token cap',
                     'over entry cap','damaged resume'],
          'selected':first['entries'], 'candidates':first['distinct_candidates'],
          'updates':first['all_updates'], 'sha256':first['sha256']},sort_keys=True))


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    with tempfile.TemporaryDirectory(prefix='counts-smoke-') as parent:
        compact_test(parent)
