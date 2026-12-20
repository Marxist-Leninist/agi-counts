#!/usr/bin/env python3
"""Reversible deployment of the tested native binary; no service restart."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import urllib.request

STAGE = Path('/var/tmp/sg-counts-cache-20261220-0403/checked-block')
LIVE = Path('/srv/sg-rattle-counts-100m-v2')
OLD = '1523a5e946c795bbfa94f4b6a4b0212f6d652bbc9203d001d997f2465a49c5dd'
NEW = 'b302b41ccf8c3aa0102b90381c9737b4c44bea4ee3668a33e786c540d12b802c'
INDEX = '124ec2f2ae9228f46a1458a80d465509cb16de101316365b655d6ccaa09d6bd8'
SOURCE = STAGE/'block-checked'
DEST = LIVE/'counts'
BACKUP = LIVE/'counts.before-checked-block-20261220-0403'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def service_pid():
    return int(subprocess.check_output(['systemctl', 'show',
        'sg-rattle-counts-100m-release.service', '--property=MainPID', '--value']))


def post(prompt, seed, tokens):
    request = urllib.request.Request('http://127.0.0.1:18992/chat',
        data=json.dumps({'turns': [prompt], 'seed': seed,
                         'output_tokens': tokens}).encode(),
        headers={'Content-Type': 'application/json'}, method='POST')
    start = time.perf_counter_ns()
    with urllib.request.urlopen(request, timeout=25) as response:
        value = json.load(response)
        status = response.status
    seconds = (time.perf_counter_ns() - start) / 1e9
    ids = value['raw']['token_ids']
    assert status == 200 and len(ids) == tokens and value['tokens'] == tokens
    assert value['output'] == value['raw']['decoded_text']
    digest = hashlib.sha256(''.join(f'{token}\n' for token in ids).encode()).hexdigest()
    return {'status': status, 'tokens': tokens, 'elapsed_seconds': seconds,
            'complete_request_tokens_per_second': tokens/seconds,
            'output_sha256': digest}


def main():
    receipt_path = STAGE/'deployment.json'
    assert not receipt_path.exists(), 'Deployment already has a receipt; inspect it instead of retrying'
    receipt = {'schema': 'counts-checked-block-deployment-v1', 'state': 'preflight',
               'previous_sha256': OLD, 'candidate_sha256': NEW,
               'started_utc_epoch': time.time(), 'service_restarted': False}
    with (LIVE/'.counts-deployment.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert sha(SOURCE) == NEW and sha(DEST) == OLD
        assert sha(LIVE/'buckets.idx.blocks') == INDEX
        predecessor = DEST.stat()
        pid = service_pid()
        assert pid == 4077347
        evidence = json.loads((STAGE/'benchmark-receipt.json').read_text())
        assert evidence['all_token_parity_passed']
        assert evidence['binary_sha256']['block_checked'] == NEW
        assert evidence['summary']['block_checked']['median_seconds'] <= 1.1 * evidence['summary']['block_reference']['median_seconds']
        if BACKUP.exists():
            assert sha(BACKUP) == OLD
        else:
            with BACKUP.open('xb') as out, DEST.open('rb') as original:
                shutil.copyfileobj(original, out)
                out.flush()
                os.fsync(out.fileno())
            BACKUP.chmod(predecessor.st_mode & 0o777)
        assert sha(BACKUP) == OLD
        staged = LIVE/'.counts.checked-block-20261220-0403.tmp'
        with staged.open('xb') as out, SOURCE.open('rb') as candidate:
            shutil.copyfileobj(candidate, out)
            out.flush()
            os.fsync(out.fileno())
        staged.chmod(predecessor.st_mode & 0o777)
        assert sha(staged) == NEW
        now = DEST.stat()
        assert (now.st_dev, now.st_ino, now.st_mtime_ns) == (predecessor.st_dev, predecessor.st_ino, predecessor.st_mtime_ns)
        assert sha(DEST) == OLD and service_pid() == pid
        try:
            os.replace(staged, DEST)
            sync_dir(LIVE)
            receipt['state'] = 'installed'
            receipt_path.write_text(json.dumps(receipt, indent=2)+'\n')
            assert sha(DEST) == NEW and service_pid() == pid
            test = post('Why is snow bright at night?', 77, 256)
            expected = next(row['output_sha256'] for row in evidence['records']
                if row['variant'] == 'block_checked' and row['prompt'] == 'Why is snow bright at night?'
                and row['length'] == 256 and row['seed'] == 77 and not row['traced'])
            assert test['output_sha256'] == expected
            with urllib.request.urlopen('http://127.0.0.1:18992/health', timeout=5) as response:
                health = json.load(response)
            assert health['ready'] and health['entries'] == 100_000_000
            assert service_pid() == pid and sha(DEST) == NEW
            receipt.update(state='active_verified', service_pid=pid, live_test=test,
                           health=health, rollback_path=str(BACKUP),
                           finished_utc_epoch=time.time())
        except BaseException as error:
            receipt['error'] = repr(error)
            if sha(DEST) == NEW and sha(BACKUP) == OLD:
                restore = LIVE/'.counts.rollback-checked-block-20261220-0403.tmp'
                with restore.open('xb') as out, BACKUP.open('rb') as original:
                    shutil.copyfileobj(original, out)
                    out.flush()
                    os.fsync(out.fileno())
                restore.chmod(predecessor.st_mode & 0o777)
                os.replace(restore, DEST)
                sync_dir(LIVE)
                receipt['state'] = 'rolled_back'
            elif sha(DEST) == OLD:
                receipt['state'] = 'predecessor_preserved'
            else:
                receipt['state'] = 'verification_failed_concurrent_change_preserved'
            receipt_path.write_text(json.dumps(receipt, indent=2)+'\n')
            raise
        receipt_path.write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
