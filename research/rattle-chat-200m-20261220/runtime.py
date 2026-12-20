"""Select direct execution or an explicitly requested QEMU user-mode CPU."""
import os
from pathlib import Path
import shutil


def executable(path):
    qemu = os.getenv('COUNTS_QEMU')
    if not qemu:
        return [path]
    binary = shutil.which(qemu)
    if not binary or Path(binary).name not in ('qemu-x86_64', 'qemu-x86_64-static'):
        raise RuntimeError('COUNTS_QEMU must name an installed x86-64 QEMU user executable')
    return [binary, '-cpu', 'max', path]
