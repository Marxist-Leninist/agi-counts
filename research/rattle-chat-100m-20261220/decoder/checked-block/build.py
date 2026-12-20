#!/usr/bin/env python3
"""Build the selected native decoder with a pinned Rattle compiler.

The full native application is unproved. The separately checked helper bodies
are linked from the exact source whose proof receipt accompanies this package.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiler', type=Path, required=True)
    parser.add_argument('--library', type=Path, required=True,
                        help='Rattle library directory with core/os/access/heap/global/alloc/std')
    parser.add_argument('--core-source', type=Path,
                        help='Optional proof-matched core src/lib.rt override')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    compiler = args.compiler.resolve()
    assert sha(compiler) == '31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a'
    here = Path(__file__).resolve().parent
    helpers = here/'proof/fence/fence_helpers.rt'
    assert sha(helpers) == '09e57723cf5e83a8ff449e629d72e614c2d42ee508a8c22ab369b3b2aef337e4'
    source = here/'checked_block_decoder.rt'
    assert sha(source) == '7b03e95502ba55ac50c8357161cf2fe161004b2a5781b9eb5fca71aa08eacad6'
    command = [str(compiler), 'build', '--unproved', '-O3', '--whole-program',
               '--threads', '1', '--crate-name', 'agrank', '--output', str(args.output.resolve()),
               '--library-crates', 'core,os,access,heap,global,alloc,std']
    deps = [('core', ''), ('os', 'core'), ('access', 'core,os'),
            ('heap', 'core,access,os'), ('global', 'core,access,os'),
            ('alloc', 'core,global'), ('std', 'core,access,alloc,global,heap,os')]
    for name, dependencies in deps:
        file = args.core_source.resolve() if name == 'core' and args.core_source else args.library.resolve()/name/'src/lib.rt'
        command.append(name+'='+str(file)+(','+dependencies if dependencies else ''))
    command += ['counts_fence='+str(helpers)+',core',
                'agrank='+str(source)+',core,std,counts_fence']
    subprocess.run(command, check=True)
    result = {'compiler_sha256': sha(compiler), 'source_sha256': sha(source),
              'helpers_sha256': sha(helpers), 'binary_sha256': sha(args.output.resolve()),
              'whole_application_proved': False, 'command': command}
    args.output.with_suffix(args.output.suffix+'.build.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
