"""Build a derived, local last-key directory. Never store checkpoint data in Git."""
import hashlib
import pathlib
import struct
import sys

def build(checkpoint, index, output):
    directory = pathlib.Path(index).read_bytes()
    if len(directory) != 2096 or directory[:8] != b'SGIDX100':
        raise ValueError('invalid bucket header')
    stops = struct.unpack_from('<257Q', directory, 40)
    if stops[0] or list(stops) != sorted(stops) or stops[-1] > 100_000_000:
        raise ValueError('invalid stops')
    digest = hashlib.sha256()
    fences = bytearray(b'SGBLK128' + directory[8:40])
    with open(checkpoint, 'rb') as source:
        header = source.read(28)
        if header[:8] != b'SGCT100M' or struct.unpack_from('<Q', header, 8)[0] != stops[-1]:
            raise ValueError('checkpoint does not match index')
        digest.update(header)
        for start, end in zip(stops, stops[1:]):
            # Bounded chunks containing a multiple of 128 rows, except at bucket end.
            for at in range(start, end, 128*512):
                count = min(128*512, end-at)
                buf = source.read(count*12)
                if len(buf) != count*12:
                    raise ValueError('truncated checkpoint')
                digest.update(buf)
                for last in range(128, count+128, 128):
                    offset = 12*(min(last, count)-1)
                    fences.extend(buf[offset:offset+8])
        if source.read(1) or digest.digest() != directory[8:40]:
            raise ValueError('size or SHA-256 mismatch')
    with open(output, 'xb') as target:
        target.write(fences)
    print(digest.hexdigest(), len(fences), hashlib.sha256(fences).hexdigest())

if __name__ == '__main__':
    build(*sys.argv[1:])
