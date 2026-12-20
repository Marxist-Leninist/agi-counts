"""Independent NumPy cross-check of every compact row and every selected pair."""
import hashlib
import json
from pathlib import Path
import struct
import numpy as np

KIND = np.dtype([('key','<u8'), ('count','<u4')])


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(root, output, target):
    buckets = root/'buckets'
    sizes = json.loads((buckets/'manifest.json').read_bytes())['bucket_counts']
    expected_bytes = 28 + target*12
    check(output.stat().st_size == expected_bytes, 'length')
    with output.open('rb') as f:
        magic, n, updates, cut = struct.unpack('<8sQQI', f.read(28))
        check(magic == b'SGCT200M' and n == target and updates == sum(sizes) and cut > 0, 'header')
    table = np.memmap(output, dtype=KIND, mode='r', offset=28, shape=(n,))
    above = int(sum(np.count_nonzero(np.fromfile(root/'compact'/f'part-{b}.u64le',
                                                dtype=KIND)['count'] > cut) for b in range(256)))
    check(above < n, 'incorrect cutoff')
    ties = n-above
    selected = distinct = 0
    for b in range(256):
        name = f'part-{b}.u64le'
        raw = np.fromfile(buckets/name, dtype='<u8')
        check(len(raw) == sizes[b], f'event count {b}')
        keys, counts = np.unique(raw, return_counts=True)
        del raw
        rows = np.fromfile(root/'compact'/name, dtype=KIND)
        check(np.array_equal(keys, rows['key']) and np.array_equal(counts, rows['count']),
              f'wrong aggregation in bucket {b}')
        z = keys ^ (keys>>32)
        z ^= z>>16
        check(np.all(keys < 1<<56) and np.all(((z^(z>>8)) & 255) == b), f'wrong bucket {b}')
        keep = counts > cut
        use = np.flatnonzero(counts == cut)[:ties]
        keep[use] = True
        ties -= len(use)
        wanted = rows[keep]
        check(np.array_equal(table[selected:selected+len(wanted)], wanted), f'wrong selection {b}')
        selected += len(wanted)
        distinct += len(keys)
    check(ties == 0 and selected == target, 'shortfall')
    with output.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    return dict(status='verified', entries=selected, distinct_candidates=distinct, all_updates=updates,
                min_count=cut, above_threshold=above, tie_rows=target-above, bytes=expected_bytes,
                sha256=digest)


if __name__ == '__main__':
    root = Path(__file__).resolve().parent/'production-200m'
    result = verify(root, root/'verified/200m.ckpt', 200_000_000)
    saved = json.loads((root/'verified/checkpoint.json').read_bytes())
    check(all(saved[k] == v for k,v in result.items()), 'receipt mismatch')
    print('REVERIFIED', json.dumps(result, sort_keys=True))
