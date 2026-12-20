#!/usr/bin/env python3
"""Check the actual fence helper MIR and typing, given pinned core contracts.

The decoder, the cache's complete array invariant, pread, Linux, and compiler
correctness are outside this check. No wall-clock or quality claim is proved.
Uses the matching Rattle repository's lifecycle verifier only for validating
reused dependency provenance and assembling the standard logic arguments.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import time


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--compiler', required=True, type=Path)
    p.add_argument('--source-root', required=True, type=Path)
    p.add_argument('--checked-logic', required=True, type=Path)
    p.add_argument('--core-artifacts', required=True, type=Path)
    p.add_argument('--reuse-receipt', required=True, type=Path)
    p.add_argument('--dependency-verifier', type=Path,
                   help='Pinned lifecycle verifier, if the source snapshot omits it')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--step-timeout', type=int, default=180)
    a = p.parse_args()
    here = Path(__file__).resolve().parent
    src = a.source_root.resolve()
    work = a.output.resolve()
    work.mkdir(parents=True, exist_ok=False)
    dep_verifier = (a.dependency_verifier.resolve() if a.dependency_verifier else
                    src / 'rattle/library/child_process/verification/rattle_lifecycle/verify.py')
    spec = importlib.util.spec_from_file_location('dependency_verifier', dep_verifier)
    dep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dep)
    prior, prior_sha = dep.load_reuse_receipt(a.reuse_receipt)
    logic = dep.make_logic(src, work)
    logic_hash = digest(work / 'logic.hashes')
    logic_sources = dep.logic_inputs(logic, work / 'logic.hashes')
    core = src / 'rattle/library/core'
    def core_source_fingerprints():
        return {name: (dep.tree_fingerprint(core / name) if (core / name).exists()
                       or (core / name).is_symlink() else {'missing': True})
                for name in ('src', 'specs', 'lemmas', 'proofs')}

    core_sources = core_source_fingerprints()
    core_names = ('core.rti', 'core.rtc', 'core.contracts',
                  'core.contracts.below', 'core.contracts.layouts', 'core.contracts.records')
    core_hashes = {name: digest(a.core_artifacts / name) for name in core_names}
    checked_hash = dep.tree_fingerprint(a.checked_logic)
    compiler_hash = digest(a.compiler)
    dep.check_reuse(prior, compiler=compiler_hash, manifest=logic_hash,
                    checked_logic=checked_hash, core_artifacts=core_hashes,
                    core_sources=core_sources)
    logic += ['--checked-logic', str(a.checked_logic.resolve())]
    source = (here / 'fence_helpers.rt').read_bytes()
    rules = (here / 'Lib.antt').read_bytes()
    record = {
        'status': 'running',
        'scope': 'actual_fence_helper_mir_theorem_and_typing_given_core_contracts',
        'compiler_sha256': compiler_hash,
        'source_sha256': hashlib.sha256(source).hexdigest(),
        'proof_sha256': hashlib.sha256(rules).hexdigest(),
        'verifier_sha256': digest(__file__),
        'dependency_verifier_sha256': digest(dep_verifier),
        'logic_hashes_sha256': logic_hash,
        'reuse_receipt_sha256': prior_sha,
        'dependency_provenance': {'checked_logic': checked_hash,
                                  'core_artifacts': core_hashes,
                                  'core_sources': core_sources},
        'core_theorem_rebuilt': False,
        'whole_decoder_proved': False,
        'block_search_invariant_proved': False,
        'filesystem_or_immutability_proved': False,
        'linked_executable_verdict': False,
        'hardware_time_bound_proved': False,
        'steps': [],
    }

    def save():
        (work / 'receipt.json').write_text(json.dumps(record, indent=2) + '\n')

    def run(name, args, expected_goal=None):
        cmd = [str(a.compiler.resolve()), *map(str, args)]
        start = time.monotonic()
        log = work / (name + '.log')
        with log.open('w') as stream:
            process = subprocess.Popen(cmd, cwd=work, stdout=stream, stderr=subprocess.STDOUT)
            try:
                rc = process.wait(timeout=a.step_timeout)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                rc = 'timeout'
        text = log.read_text()
        ok = rc == 0 if expected_goal is None else (
            rc == 1 and expected_goal in text
            and "has goals that its tactic doesn't prove" in text)
        step = {'name': name, 'returncode': rc, 'accepted': ok,
                'expected_rejection': expected_goal is not None,
                'seconds': round(time.monotonic() - start, 4),
                'command': cmd, 'log': log.name, 'log_sha256': digest(log)}
        record['steps'].append(step)
        save()
        print(json.dumps({k: step[k] for k in ('name', 'returncode', 'accepted', 'seconds')}), flush=True)
        if not ok:
            raise RuntimeError('Unexpected result: ' + str(log))

    common = ['--crate-name', 'counts_fence', '--library-crates', 'core', '--threads', '1',
              '--interface', str(a.core_artifacts.resolve() / 'core.rti'),
              '--codegen-interface', str(a.core_artifacts.resolve() / 'core.rtc'),
              '--contracts', str(a.core_artifacts.resolve() / 'core.contracts'), *logic]
    theorem = work / 'helpers.theorem'
    typing = work / 'helpers.typing'
    proof_args = ['--antt', 'Lib.antt=' + str(here / 'Lib.antt')]
    run('helper_theorem', ['theorem', *common, '--output', theorem, *proof_args, here / 'fence_helpers.rt'])
    run('helper_typing', ['typing', *common, '--output', typing, theorem])
    mutations = [
        ('broken_row_cap', 'if end - at > 128 { 128usize }', 'if end - at > 128 { 129usize }', 'guarded_window'),
        ('broken_origin', 'let start = at - guard as u64;', 'let start = at;', 'guarded_window'),
        ('broken_guard_length', 'let bytes = 12 * (rows + guard);', 'let bytes = 12 * rows;', 'guarded_window'),
        ('broken_offset', '(28 + 12 * start) as usize', '(29 + 12 * start) as usize', 'record_byte_offset'),
        ('broken_guard_admission', '(guard == 0 || previous_key < first) && final_key >= first',
         '(guard == 0 || previous_key <= first) && final_key >= first', 'window_admitted'),
        ('broken_final_admission', 'final_key >= first', 'final_key <= first', 'window_admitted'),
    ]
    for name, old, new, goal in mutations:
        text = source.decode()
        if text.count(old) != 1:
            raise RuntimeError('Mutation does not match once: ' + name)
        folder = work / name
        folder.mkdir()
        variant = folder / 'fence_helpers.rt'
        variant.write_text(text.replace(old, new))
        run(name, ['theorem', *common, '--output', folder / 'rejected.theorem',
                   *proof_args, variant], expected_goal=goal)

    if (here / 'fence_helpers.rt').read_bytes() != source or (here / 'Lib.antt').read_bytes() != rules:
        raise RuntimeError('Proof input changed during checking')
    dep.require_same('compiler', compiler_hash, digest(a.compiler))
    dep.require_same('logic sources', logic_sources, dep.logic_inputs(logic, work / 'logic.hashes'))
    dep.require_same('checked logic', checked_hash, dep.tree_fingerprint(a.checked_logic))
    dep.require_same('core artifacts', core_hashes, {name: digest(a.core_artifacts / name) for name in core_names})
    dep.require_same('core sources', core_sources, core_source_fingerprints())
    dep.require_same('reuse receipt', prior_sha, digest(a.reuse_receipt))
    record.update(status='passed', proof_inputs_unchanged=True,
                  theorem_sha256=digest(theorem), typing_sha256=digest(typing))
    save()
    print(json.dumps({'status': 'passed', 'receipt': str(work / 'receipt.json')}), flush=True)


if __name__ == '__main__':
    main()
