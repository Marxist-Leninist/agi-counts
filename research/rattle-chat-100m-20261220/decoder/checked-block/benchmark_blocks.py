#!/usr/bin/env python3
"""Compare native decoders on the same sealed live Counts checkpoint.

This is a measured complete native process call, including process startup and
output collection. HTTP, prompt tokenization and browser rendering are outside
these timings. No private user prompts are read or recorded.
"""
import fcntl
import hashlib
import json
import os
import pathlib
import platform
import statistics
import subprocess
import time
import urllib.request

from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent
LIVE = pathlib.Path('/srv/sg-rattle-counts-100m-v2')
TABLE_SHA = '85cfe9de9897490157c2daf6a051649d4fca932103207be9fe2cc0f609ff7316'
TOKEN_SHA = 'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def borrowed_checkpoint():
    pid = int(subprocess.check_output(['systemctl', 'show',
        'sg-rattle-counts-100m-release.service', '--property=MainPID', '--value']))
    for name in os.listdir(f'/proc/{pid}/fd'):
        path = f'/proc/{pid}/fd/{name}'
        if 'memfd:counts-100m-readonly' not in os.readlink(path):
            continue
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        required = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL
        assert fcntl.fcntl(fd, fcntl.F_GET_SEALS) & required == required
        assert os.fstat(fd).st_size == 1_200_000_028
        with os.fdopen(os.dup(fd), 'rb') as data:
            assert hashlib.file_digest(data, 'sha256').hexdigest() == TABLE_SHA
        os.lseek(fd, 0, os.SEEK_SET)
        return fd, pid
    raise RuntimeError('No verified sealed checkpoint in current live service')


def main():
    fd, parent = borrowed_checkpoint()
    raw = urllib.request.urlopen(
        'https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct/resolve/main/tokenizer.json',
        timeout=30).read(10_000_001)
    assert len(raw) <= 10_000_000 and hashlib.sha256(raw).hexdigest() == TOKEN_SHA
    tokenizer = Tokenizer.from_str(raw.decode())
    enc = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    ids = lambda values: ','.join(map(str, values))
    affinity = sorted(os.sched_getaffinity(0))
    cpu = affinity[-1]
    binaries = {'live': LIVE/'counts', 'block_reference': ROOT/'block-reference',
                'block_checked': ROOT/'block-checked'}
    binary_hashes = {name: sha(path) for name, path in binaries.items()}
    records = []
    outputs = {}
    started = time.time()
    prompts = ['Why is snow bright at night?',
               'Explain why a copper wire conducts electricity.']

    def run(name, prompt, length, seed, prior=True, trace=False):
        templated = '<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n'
        templated += prompt + '<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'
        args = [str(binaries[name]), f'/proc/self/fd/{fd}', str(LIVE/'buckets.idx'),
                '100000000', ids(enc(prompt)), ids(enc(templated)), str(length), str(seed), '4']
        if prior:
            args.append(str(LIVE/'reply-start-prior.bin'))
        timefile = ROOT/f'measure-{len(records):03d}.json'
        command = ['/usr/bin/time', '-f', '{"user_s":%U,"system_s":%S,"max_rss_kib":%M}',
                   '-o', str(timefile), *args]
        if trace:
            command = ['strace', '-qq', '-c', '-e', 'trace=pread64',
                       '-o', str(ROOT/f'{name}-pread-summary.txt'), *command]
        begin = time.perf_counter_ns()
        result = subprocess.run(command, pass_fds=(fd,), capture_output=True,
                                text=True, timeout=90,
                                preexec_fn=lambda: os.sched_setaffinity(0, {cpu}))
        elapsed = (time.perf_counter_ns() - begin) / 1e9
        assert result.returncode == 0, (name, result.stderr)
        tokens = [int(x) for x in result.stdout.split()]
        assert len(tokens) == length
        identity = (prompt, length, seed, prior)
        if identity in outputs:
            assert tokens == outputs[identity], (name, identity, 'TOKEN_MISMATCH')
        else:
            outputs[identity] = tokens
        stats = json.loads(timefile.read_text())
        record = {'variant': name, 'prompt': prompt, 'length': length, 'seed': seed,
                  'opening_prior': prior, 'traced': trace, 'elapsed_seconds': elapsed,
                  'tokens_per_second': length / elapsed,
                  'output_sha256': hashlib.sha256(result.stdout.encode()).hexdigest(), **stats}
        records.append(record)
        (ROOT/'benchmark-progress.json').write_text(json.dumps(records, indent=2)+'\n')
        print(json.dumps(record), flush=True)

    # Finite parity checks against both deployed and locally built controls.
    for prompt, seed, prior in [(prompts[0], 0, False), (prompts[0], 77, True),
                                (prompts[1], 12345, True)]:
        for name in ('live', 'block_reference', 'block_checked'):
            run(name, prompt, 32, seed, prior)
    # Interleaved ABBA comparisons: same CPU, checkpoint, seed and prior.
    for prompt, seed in zip(prompts, [77, 12345]):
        for name in ('block_reference', 'block_checked', 'block_checked', 'block_reference',
                     'block_checked', 'block_reference', 'block_reference', 'block_checked'):
            run(name, prompt, 256, seed)
    # Separate syscall observation; its timings are excluded from ranking.
    for name in ('block_reference', 'block_checked'):
        run(name, prompts[0], 8, 77, True, trace=True)
    summary = {}
    for name in ('block_reference', 'block_checked'):
        subset = [row for row in records if row['variant'] == name
                  and row['length'] == 256 and not row['traced']]
        summary[name] = {'runs': len(subset),
                         'median_seconds': statistics.median(row['elapsed_seconds'] for row in subset),
                         'min_seconds': min(row['elapsed_seconds'] for row in subset),
                         'max_seconds': max(row['elapsed_seconds'] for row in subset),
                         'max_rss_kib': max(row['max_rss_kib'] for row in subset)}
    speedup = summary['block_reference']['median_seconds'] / summary['block_checked']['median_seconds']
    receipt = {'schema': 'counts-record-cache-native-benchmark-v1',
               'started_utc_epoch': started, 'finished_utc_epoch': time.time(),
               'host': platform.node(), 'kernel': platform.release(),
               'affinity_cpu': cpu, 'live_parent_pid': parent,
               'table_sha256': TABLE_SHA, 'table_bytes': 1_200_000_028,
               'binary_sha256': binary_hashes, 'all_token_parity_passed': True,
               'summary': summary, 'measured_speedup': speedup,
               'hardware_time_guarantee': False, 'records': records,
               'timing_boundary': 'before spawning native process through complete output collection; excludes HTTP/tokenization/browser'}
    (ROOT/'benchmark-receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print('COMPLETE', json.dumps(summary), 'SPEEDUP', speedup, flush=True)


if __name__ == '__main__':
    main()
