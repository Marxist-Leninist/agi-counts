"""Privacy audit for the AGI Counts release staging area.

Scans every file in ~/workspace/agi-counts-release/ (except this tool's own
output) for: email addresses, API keys / tokens / private keys, password
assignments, UK mobile numbers, card-like digit runs, and Scott-specific
personal / health terms. Binary checkpoints and the corpus are scanned via
printable-string extraction (their payload is byte n-gram contexts drawn
from the training text, so string scanning covers the textual content).

Writes tools/privacy_audit_results.json and prints a summary. Exit code 1
if any HARD finding (credential-shaped string or personal/health term)
is found in a data file (corpus / checkpoints).
"""
import json, os, re, sys

REL = os.path.expanduser('~/workspace/agi-counts-release')
SKIP = {'privacy_audit_results.json'}

PATTERNS = {
    'email': re.compile(rb'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'),
    'credential': re.compile(
        rb'(sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}'
        rb'|AKIA[0-9A-Z]{16}|hf_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]+'
        rb'|-----BEGIN [A-Z ]*PRIVATE KEY-----'
        rb'|Bearer\s+[A-Za-z0-9._-]{16,})'),
    'password_assign': re.compile(rb'(?i)password\s*[:=]\s*["\']?\S{4,}'),
    'uk_mobile': re.compile(rb'\b07\d{9}\b'),
    'card_like': re.compile(rb'\b(?:\d[ -]?){13,16}\b'),
}
PERSONAL = [b'scott bisset', b'bisset', b'gayla', b'tutanota', b'wakix',
            b'sunosi', b'suso', b'retatrutide', b'narcolepsy', b'tamworth',
            b'b77 2ez', b'saxenda', b'marxistleninist', b'marxist-leninist',
            b'doxx.lat', b'scagi']
STRINGS = re.compile(rb'[\x20-\x7e]{6,}')


def strings_of(path):
    if path.endswith('.npz'):
        # Compressed archive: raw-byte string extraction yields artefacts
        # from the compressed stream. Scan the decompressed payload instead
        # (uint8 arrays are the model's context/entry bytes = corpus text).
        import numpy as np
        z = np.load(path)
        parts = []
        for k in z.files:
            a = z[k]
            if a.dtype == np.uint8:
                parts.append(a.tobytes())
            elif a.dtype.kind in 'iu':
                parts.append(a.astype('<i8').tobytes())
            else:
                parts.append(str(a).encode())
        return b'\n'.join(parts)
    data = open(path, 'rb').read()
    return b'\n'.join(STRINGS.findall(data))


results = {}
hard = []
for root, _dirs, files in os.walk(REL):
    for fn in files:
        if fn in SKIP:
            continue
        path = os.path.join(root, fn)
        rel = os.path.relpath(path, REL)
        text = strings_of(path)
        low = text.lower()
        hits = {}
        for name, pat in PATTERNS.items():
            found = pat.findall(text)
            if found:
                hits[name] = [f.decode('ascii', 'replace')[:80]
                              for f in found[:5]]
        terms = [t.decode() for t in PERSONAL if t in low]
        if terms:
            hits['personal_terms'] = terms
        if hits:
            results[rel] = hits
            if rel.startswith(('corpus/', 'checkpoints/')) and (
                    'credential' in hits or 'personal_terms' in hits
                    or 'email' in hits or 'uk_mobile' in hits):
                hard.append(rel)

json.dump({'files_with_hits': results, 'hard_findings': hard},
          open(os.path.join(REL, 'tools', 'privacy_audit_results.json'), 'w'),
          indent=1)
for rel, hits in sorted(results.items()):
    print(rel)
    for k, v in hits.items():
        print(f'   {k}: {v}')
print('HARD findings in data files:', hard or 'none')
sys.exit(1 if hard else 0)
