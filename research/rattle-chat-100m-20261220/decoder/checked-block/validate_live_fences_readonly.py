"""Independent read-only validation of the live sparse fence directory."""
from pathlib import Path
import datetime, fcntl, hashlib, json, os, struct, subprocess, time
import numpy as np

started = time.monotonic()
live = Path('/srv/sg-rattle-counts-100m-v2')
service = 'sg-rattle-counts-100m-release'
pid = int(subprocess.check_output(['systemctl', 'show', service, '-p', 'MainPID', '--value']))
assert pid > 0
matches = []
for entry in (Path('/proc') / str(pid) / 'fd').iterdir():
    try:
        target = os.readlink(entry)
    except FileNotFoundError:
        continue
    if 'memfd:counts-100m-readonly' in target:
        matches.append(entry)
assert len(matches) == 1, matches
index = (live / 'buckets.idx').read_bytes()
sidecar = (live / 'buckets.idx.blocks').read_bytes()
assert len(index) == 2096 and index[:8] == b'SGIDX100'
assert len(sidecar) >= 40 and sidecar[:8] == b'SGBLK128'
assert sidecar[8:40] == index[8:40]
stops = struct.unpack_from('<257Q', index, 40)
assert stops[0] == 0 and stops[-1] == 100_000_000
assert all(a <= b for a, b in zip(stops, stops[1:]))
total_fences = sum((b-a+127)//128 for a,b in zip(stops,stops[1:]))
assert len(sidecar) == 40 + 8*total_fences
stored = np.frombuffer(sidecar, dtype='<u8', offset=40)
dtype = np.dtype([('key','<u8'),('count','<u4')])
assert dtype.itemsize == 12
fd = os.open(matches[0], os.O_RDONLY)
try:
    stat = os.fstat(fd)
    seals = fcntl.fcntl(fd, fcntl.F_GET_SEALS)
    required = fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW | fcntl.F_SEAL_WRITE
    assert seals & required == required, seals
    assert stat.st_size == 1_200_000_028
    header = os.pread(fd, 28, 0)
    magic, rows, updates, cutoff = struct.unpack('<8sQQI', header)
    assert magic == b'SGCT100M' and rows == stops[-1] and cutoff > 0
    digest = hashlib.sha256(header)
    fence_cursor = 0
    rows_checked = 0
    chunks = 0
    for bucket,(begin,end) in enumerate(zip(stops,stops[1:])):
        previous = None
        for at in range(begin,end,65536):
            count = min(65536,end-at)
            data = os.pread(fd,12*count,28+12*at)
            assert len(data) == 12*count, (bucket,at)
            digest.update(data)
            records = np.frombuffer(data,dtype=dtype)
            keys = records['key']
            assert np.all(keys >> np.uint64(56) == 0), (bucket,at,'key domain')
            assert np.all(records['count'] >= cutoff), (bucket,at,'cutoff')
            assert len(keys) < 2 or np.all(keys[1:] > keys[:-1]), (bucket,at,'order')
            if previous is not None:
                assert int(keys[0]) > previous, (bucket,at,'chunk order')
            previous = int(keys[-1])
            folded = keys ^ (keys >> np.uint64(32))
            folded ^= folded >> np.uint64(16)
            assert np.all(((folded ^ (folded >> np.uint64(8))) & np.uint64(255)) == bucket), (bucket,at,'bucket')
            endpoints = np.arange(127,count,128,dtype=np.int64)
            if count % 128:
                endpoints = np.append(endpoints,count-1)
            expected = keys[endpoints]
            assert np.array_equal(expected,stored[fence_cursor:fence_cursor+len(expected)]), (bucket,at,'fence')
            fence_cursor += len(expected)
            rows_checked += count
            chunks += 1
    assert fence_cursor == total_fences and rows_checked == rows
    assert digest.digest() == index[8:40], 'checkpoint hash'
    assert os.fstat(fd).st_size == stat.st_size
finally:
    os.close(fd)
assert (live / 'buckets.idx').read_bytes() == index
assert (live / 'buckets.idx.blocks').read_bytes() == sidecar
assert int(subprocess.check_output(['systemctl','show',service,'-p','MainPID','--value'])) == pid
result = {
    'observed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'status':'PASS',
    'read_only':True,
    'service':service,
    'service_pid':pid,
    'checkpoint_seals':seals,
    'checkpoint_bytes':stat.st_size,
    'checkpoint_sha256':digest.hexdigest(),
    'rows_independently_checked':rows_checked,
    'fences_independently_checked':fence_cursor,
    'buckets_checked':256,
    'max_read_bytes':65536*12,
    'chunks_read':chunks,
    'checks':['sealed immutable source','full checkpoint SHA-256','strict per-bucket key order','bucket membership','key domain','count cutoff','every fence equals actual final block key','sidecar unchanged','service PID unchanged'],
    'index_sha256':hashlib.sha256(index).hexdigest(),
    'sidecar_sha256':hashlib.sha256(sidecar).hexdigest(),
    'live_binary_sha256':hashlib.sha256((live/'counts').read_bytes()).hexdigest(),
    'elapsed_seconds':round(time.monotonic()-started,6),
}
print(json.dumps(result,sort_keys=True))
