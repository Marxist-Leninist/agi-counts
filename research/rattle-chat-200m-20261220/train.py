"""The native Rattle binaries count, compact and rank. This driver manages I/O and recovery."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
from runtime import executable
import sys
import tempfile

HERE = Path(__file__).resolve().parent
PART = HERE / 'partition' / 'partition'
MERGE = HERE / 'merge' / 'resumable'
TARGET = 200_000_000
BODY = 300_000_000
CAP = 360_000_000
RESERVE = 3 << 30


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def receipt(path, data):
    with path.open('x') as f:
        json.dump(data, f, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())


def commit(stage, final):
    require(not final.exists(), f'unexpected existing path {final}')
    os.rename(stage, final)
    fd = os.open(final.parent, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def room(root, need, reserve):
    avail = shutil.disk_usage(root).free
    require(avail >= need + reserve, f'free bytes {avail}, need {need + reserve} including reserve')


def fresh(root, name):
    return Path(tempfile.mkdtemp(dir=root, prefix=name + '-pending-'))


def feed(root):
    ready = root / 'tokenized'
    if not ready.exists():
        room(root, 1_600_000_000 + 32 * CAP + 28 + 12 * TARGET, RESERVE)
        staged = fresh(root, 'tokenized')
        subprocess.run([sys.executable, HERE/'feeder.py', str(BODY), staged/'train.pack'],
                       cwd=HERE, check=True)
        commit(staged, ready)
    return ready


def run(root, target=TARGET, body=BODY, reserve=RESERVE):
    data = root/'tokenized'
    pack = data/'train.pack'
    train = json.loads((data/'train.json').read_bytes())
    total = train['template_inclusive_tokens']
    actual = train['generated_content_tokens']
    require(body <= actual <= total <= CAP and actual < body + 65536, 'token budget or shortfall')
    require(pack.stat().st_size == train['binary_bytes'] == 4 * (total + train['train_docs'])
            and sha(pack) == train['partition_input_sha256'], 'input mismatch')
    binding = dict(train=sha(data/'train.json'), partition=sha(PART), merge=sha(MERGE),
                   entries=target, body=body)
    if not (root/'plan.json').exists():
        receipt(root/'plan.json', binding)
    require(binding == json.loads((root/'plan.json').read_bytes()), 'changed input or executable')
    final_size = 28 + 12*target
    buckets = root/'buckets'
    if not buckets.exists():
        room(root, 32*total + final_size, reserve)
        work = fresh(root, 'partition')
        staged = work/'buckets'
        subprocess.run([*executable(PART), pack, staged, str(total)], check=True)
        stats = json.loads((staged/'manifest.json').read_bytes())
        require((stats['tokens'], stats['body_tokens'], stats['docs']) ==
                (total, actual, train['train_docs']), 'partial partition')
        hashes = [sha(staged/f'part-{b}.u64le') for b in range(256)]
        receipt(staged/'hashes.json', hashes)
        commit(staged, buckets)
    ledger = json.loads((buckets/'manifest.json').read_bytes())
    sizes = ledger['bucket_counts']
    hashes = json.loads((buckets/'hashes.json').read_bytes())
    require((ledger['tokens'], ledger['body_tokens'], ledger['docs']) ==
            (total, actual, train['train_docs']) and ledger['tag_counts'][0] == total and
            len(sizes) == len(hashes) == 256 and sum(sizes) == sum(ledger['tag_counts'])
            <= total*4, 'partition ledger mismatch')
    compact = root/'compact'
    compact.mkdir(exist_ok=True)
    distinct = 0
    for b, events in enumerate(sizes):
        name = f'part-{b}.u64le'
        raw = buckets/name
        path = compact/name
        meta = compact/f'part-{b}.json'
        require(raw.stat().st_size == 8*events <= (512 << 20) and sha(raw) == hashes[b],
                f'bad raw bucket {b}')
        if not meta.exists():
            room(root, 12*events + final_size, reserve)
            staged = fresh(root, f'part-{b}')
            output = staged/name
            subprocess.run([*executable(MERGE), 'compact', raw, output], check=True, stdout=subprocess.PIPE)
            require(output.stat().st_size % 12 == 0, f'short compact bucket {b}')
            row = dict(rows=output.stat().st_size//12, digest=sha(output), raw=hashes[b])
            receipt(staged/'receipt.json', row)
            if path.exists():
                require(sha(path) == row['digest'], 'unreceipted output differs')
            else:
                commit(output, path)
            commit(staged/'receipt.json', meta)
        saved = json.loads(meta.read_bytes())
        require(saved['raw'] == hashes[b] and path.stat().st_size == 12*saved['rows']
                and sha(path) == saved['digest'], f'bad compact bucket {b}')
        distinct += saved['rows']
        if b%16 == 15:
            print('DURABLE_BUCKETS', b+1, distinct, flush=True)
    require(distinct >= target, f'only {distinct} distinct entries of {target}, no padding')
    dest = root/'verified'
    if dest.exists():
        status = json.loads((dest/'checkpoint.json').read_bytes())
        require(status['plan'] == binding and status['sha256'] == sha(dest/'200m.ckpt')
                and status['entries'] == target, 'saved result mismatch')
        return status
    room(root, final_size, reserve)
    staged = fresh(root, 'rank')
    result = staged/'200m.ckpt'
    subprocess.run([*executable(MERGE), 'rank', compact, str(target), result], check=True)
    from verify import verify
    status = verify(root, result, target)
    require(status['distinct_candidates'] == distinct, 'distinct counts mismatch')
    status.update(plan=binding, generated_content_tokens=actual, template_inclusive_tokens=total)
    receipt(staged/'checkpoint.json', status)
    commit(staged, dest)
    return status


def main():
    if not __debug__:
        raise RuntimeError('run without Python optimisation')
    require(sys.argv[1:] in ([], ['--prepare-only']), 'usage: train.py [--prepare-only]')
    os.umask(0o077)
    os.environ.setdefault('RAYON_NUM_THREADS', '2')
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    require(soft < 0 or soft >= 272, 'open file limit below 272')
    root = HERE / 'production-200m'
    root.mkdir(exist_ok=True)
    with (root/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepared = feed(root)
        if sys.argv[1:]:
            meta = json.loads((prepared/'train.json').read_bytes())
            require(meta['generated_content_tokens'] >= BODY and
                    meta['template_inclusive_tokens'] <= CAP and
                    sha(prepared/'train.pack') == meta['partition_input_sha256'],
                    'invalid prepared token pack')
            print('PREPARED', meta['generated_content_tokens'], meta['template_inclusive_tokens'])
            return
        print('VERIFIED_200M', json.dumps(run(root), sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
