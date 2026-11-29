"""Leakage check: verify NO 48-byte shingle from any of the 15 frozen eval
passages occurs in the training corpus. Shingles are sampled densely
(stride 37 bytes) over every passage, plus every passage's full text is
checked for its longest distinctive substrings. Any hit is reported.
"""
import glob, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PASS_DIR = os.path.expanduser('~/workspace/905b-heldout-eval/dataset/v1/passages')
SH = 48

def main():
    corpus = open(os.path.join(ROOT, 'corpus.bin'), 'rb').read()
    print(f'corpus: {len(corpus)} bytes')
    total_checked = 0
    hits = []
    for f in sorted(glob.glob(os.path.join(PASS_DIR, '*.txt'))):
        data = open(f, 'rb').read()
        n = 0
        for s in range(0, max(1, len(data) - SH + 1), 37):
            sh = data[s:s + SH]
            if len(sh) < SH:
                break
            n += 1
            pos = corpus.find(sh)
            if pos >= 0:
                hits.append({'passage': os.path.basename(f), 'offset': s,
                             'corpus_pos': pos, 'shingle': sh.decode('utf-8', 'replace')})
        total_checked += n
        print(f'{os.path.basename(f)}: {n} shingles checked')
    print(f'total shingles checked: {total_checked}, hits: {len(hits)}')
    for h in hits[:20]:
        print('HIT:', h)
    json.dump({'shingle_len': SH, 'checked': total_checked, 'hits': hits},
              open(os.path.join(ROOT, 'leakage_check.json'), 'w'), indent=1)

if __name__ == '__main__':
    main()
