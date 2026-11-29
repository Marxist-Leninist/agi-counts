"""Prepare the training corpus: strip Project Gutenberg header/footer from
each downloaded book, record an inventory, and concatenate into corpus.bin.

Excluded works (frozen eval sources) are hard-refused by title check:
Pride and Prejudice / Origin of Species / Adventures of Sherlock Holmes /
Alice's Adventures in Wonderland / Frankenstein.
"""
import glob, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CDIR = os.path.join(ROOT, 'corpus')

BANNED_TITLE_FRAGS = ['pride and prejudice', 'origin of species',
                      'adventures of sherlock holmes',
                      "alice's adventures in wonderland", 'frankenstein']

def strip_gutenberg(raw: bytes) -> bytes:
    if raw.startswith(b'\xef\xbb\xbf'):
        raw = raw[3:]
    s = raw.find(b'START OF THE PROJECT GUTENBERG')
    if s >= 0:
        nl = raw.find(b'\n', s)
        raw = raw[nl + 1:] if nl >= 0 else raw[s:]
    e = raw.find(b'*** END OF THE PROJECT GUTENBERG')
    if e < 0:
        e = raw.find(b'END OF THE PROJECT GUTENBERG')
    if e >= 0:
        # back up to the start of that line
        ls = raw.rfind(b'\n', 0, e)
        raw = raw[:ls + 1] if ls >= 0 else raw[:e]
    return raw.strip(b'\r\n') + b'\n'

def title_of(raw: bytes) -> str:
    head = raw[:4000].decode('utf-8', 'replace')
    m = re.search(r'The Project Gutenberg eBook of (.+)', head)
    if m:
        return m.group(1).strip()
    m = re.search(r'^Title:\s*(.+)$', head, re.M)
    return m.group(1).strip() if m else '(unknown)'

def main():
    files = sorted(glob.glob(os.path.join(CDIR, 'pg*.txt')))
    inv = []
    chunks = []
    total = 0
    for f in files:
        raw = open(f, 'rb').read()
        title = title_of(raw)
        low = title.lower()
        for frag in BANNED_TITLE_FRAGS:
            if frag in low:
                print(f'REFUSING banned eval work: {f} "{title}"', file=sys.stderr)
                sys.exit(2)
        body = strip_gutenberg(raw)
        gid = re.search(r'pg(\d+)\.txt', os.path.basename(f)).group(1)
        inv.append({'gutenberg_id': int(gid), 'file': os.path.basename(f),
                    'title': title, 'raw_bytes': len(raw),
                    'body_bytes': len(body)})
        chunks.append(body)
        total += len(body)
        print(f'{gid:>6}  {len(body):>9}  {title}')
    corpus = b'\n'.join(chunks)
    assert len(corpus) == total + len(chunks) - 1
    out = os.path.join(ROOT, 'corpus.bin')
    open(out, 'wb').write(corpus)
    json.dump({'books': inv, 'total_body_bytes': total,
               'corpus_bytes_with_separators': len(corpus)},
              open(os.path.join(ROOT, 'corpus_inventory.json'), 'w'), indent=1)
    print(f'\n{len(inv)} books, corpus = {len(corpus)} bytes -> {out}')

if __name__ == '__main__':
    main()
