"""AGI Counts + causal retrieval (duplication of Dot's 'Counts retrieval' idea).

Base model: the exact predict() logic of the AGI Counts HTML page
(CNT1 blob, orders 0-8, alpha=[256,256,0.125*7], beta=4), reimplemented
following ~/workspace/agi-counts-eval/score.py.

Retrieval variant: when predicting byte i of a passage, search the already
seen prefix (strictly causal, current passage only) for earlier occurrences
of suffixes of the context with length L in [min_len, max_len] (i.e. well
beyond the base model's 8 bytes). Take the longest L that occurs, count the
bytes that followed those occurrences, and interpolate that distribution
with the base distribution:

    lam_eff = lam * N / (N + kappa)      (N = retrieved occurrence count)
    p       = (1 - lam_eff) * p_base + lam_eff * p_retrieval

Optionally, counts from the second-longest match (L-1) are added with a
discount weight. All hyperparameters are tuned on a development split only
(first halves of the public-domain passages); the frozen held-out set is
used for final scoring only.
"""
import base64, gzip, struct, math, os, re

SRC_HTML = os.path.expanduser('~/workspace/user/files/pasted-text_0_juvo.txt')
# Release packaging: prefer the shipped CNT1 checkpoint sitting next to this
# code (../checkpoints/counts-original.cnt1); fall back to extracting the
# blob from the original AGI Counts HTML page.
CNT1_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         '..', 'checkpoints', 'counts-original.cnt1')
ALPHA = [256.0, 256.0] + [0.125] * 7
BETA = 4.0

_tables = None


def load_tables():
    global _tables
    if _tables is not None:
        return _tables
    if os.path.exists(CNT1_PATH):
        raw = open(CNT1_PATH, 'rb').read()
    else:
        html = open(SRC_HTML, encoding='utf-8').read()
        m = re.search(r'<script id="blob"[^>]*>(.*?)</script>', html, re.S)
        raw = gzip.decompress(base64.b64decode(m.group(1).strip()))
    magic = raw[:4]
    assert magic == b'CNT1', magic
    count = struct.unpack('<I', raw[4:8])[0]
    tables = [dict() for _ in range(9)]
    o = 8
    for _ in range(count):
        d = raw[o]
        k = struct.unpack('<Q', raw[o + 1:o + 9])[0]
        tot = struct.unpack('<I', raw[o + 9:o + 13])[0]
        n = struct.unpack('<H', raw[o + 13:o + 15])[0]
        entries = []
        at = o + 15
        for j in range(n):
            entries.append((raw[at + 5 * j],
                            struct.unpack('<I', raw[at + 5 * j + 1:at + 5 * j + 5])[0]))
        tables[d][k] = (tot, n, entries)
        o += 15 + 5 * n
    assert o == len(raw)
    _tables = tables
    return tables


def predict_base(tail):
    """Exact port of the page's predict(): tail = preceding bytes (any length,
    only the last 8 are used). Returns a list of 256 probabilities."""
    tables = load_tables()
    p = [1.0 / 256.0] * 256
    L = len(tail)
    k = 0
    for d in range(0, min(8, L) + 1):
        if d:
            k |= tail[L - d] << (8 * (d - 1))
        z = tables[d].get(k)
        if z is None:
            continue
        tot, n, entries = z
        a = ALPHA[d] + BETA * n
        den = tot + a
        f = a / den
        p = [x * f for x in p]
        for (b, c) in entries:
            p[b] += c / den
    return p


def retrieval_counts(data, i, max_len=32, min_len=9, second_weight=0.0):
    """Search data[:i] (strictly causal) for earlier occurrences of suffixes
    of data[:i]. An occurrence at position s of a length-L suffix counts only
    if its following byte data[s+L] is already seen, i.e. s+L < i (guaranteed
    by searching with end=i-1 in bytes.find).

    Returns (counts_dict_byte->weight, total_weight, L_star) or None.
    """
    if i < min_len + 1:
        return None
    Lmax = min(max_len, i - 1)
    for L in range(Lmax, min_len - 1, -1):
        pat = data[i - L:i]
        counts = {}
        total = 0.0
        s = data.find(pat, 0, i - 1)
        while s != -1:
            b = data[s + L]
            counts[b] = counts.get(b, 0.0) + 1.0
            total += 1.0
            s = data.find(pat, s + 1, i - 1)
        if total > 0:
            if second_weight and L - 1 >= min_len:
                L2 = L - 1
                pat2 = data[i - L2:i]
                s = data.find(pat2, 0, i - 1)
                while s != -1:
                    b = data[s + L2]
                    counts[b] = counts.get(b, 0.0) + second_weight
                    total += second_weight
                    s = data.find(pat2, s + 1, i - 1)
            return counts, total, L
    return None


DEFAULT_PARAMS = dict(max_len=32, min_len=9, second_weight=0.0, lam=0.5, kappa=3.0)


def predict_at(data, i, params=DEFAULT_PARAMS, base_p=None):
    """Predict byte at position i of data, using data[:i] as context.
    Returns (p, info) where info describes the retrieval contribution."""
    if base_p is None:
        base_p = predict_base(data[max(0, i - 8):i])
    rc = retrieval_counts(data, i, params['max_len'], params['min_len'],
                          params['second_weight'])
    if rc is None:
        return base_p, {'retrieval': False}
    counts, total, L = rc
    lam_eff = params['lam'] * total / (total + params['kappa'])
    p = [(1.0 - lam_eff) * base_p[b] + lam_eff * (counts.get(b, 0.0) / total)
         for b in range(256)]
    return p, {'retrieval': True, 'L': L, 'N': total, 'lam_eff': lam_eff}


def score_bytes(data, params=None):
    """Score one passage causally; context resets at the passage start.
    params=None scores the base model. Returns (bits, nbytes)."""
    bits = 0.0
    for i, byte in enumerate(data):
        if params is None:
            p = predict_base(data[max(0, i - 8):i])
        else:
            p, _ = predict_at(data, i, params)
        bits += -math.log2(p[byte])
    return bits, len(data)


# ===========================================================================
# Round 2: v2 retrieval — aggregate matches, word-level and fact retrieval.
# All parameters are tuned ONLY on the Round 1 dev split (first halves of
# the public-domain passages). See tune_round2.py / RESULTS.md Round 2.
# ===========================================================================

def agg_retrieval_counts(data, i, max_len=48, min_len=9, len_gamma=1.0,
                         pos_rho=1.0, pos_scale=500.0):
    """Aggregate retrieval: instead of only the single longest match
    (Round 1), collect EVERY end position e where the min_len suffix of
    the context also ends, extend each match backwards to its maximal
    length M(e) (binary search on slice equality), and let the occurrence
    contribute to every level L in [min_len, M(e)] with weight
    len_gamma ** (M(e) - L) (the longest level gets weight 1) times a
    position discount pos_rho ** ((i - e) / pos_scale) that downweights
    occurrences far back in the passage. All levels of one occurrence
    share the same following byte, data[e]. Strictly causal: e <= i - 1,
    so the following byte is always already seen.

    Returns (counts, total, Mmax) or None.
    """
    if i < min_len + 1:
        return None
    pat = data[i - min_len:i]
    counts = {}
    total = 0.0
    mmax = 0
    s = data.find(pat, 0, i - 1)
    while s != -1:
        e = s + min_len
        hi = min(max_len, e)
        lo = min_len
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if data[e - mid:e] == data[i - mid:i]:
                lo = mid
            else:
                hi = mid - 1
        m = lo
        if m > mmax:
            mmax = m
        k = m - min_len
        if len_gamma == 1.0:
            wsum = float(k + 1)
        else:
            wsum = (1.0 - len_gamma ** (k + 1)) / (1.0 - len_gamma)
        if pos_rho != 1.0:
            wsum *= pos_rho ** ((i - e) / pos_scale)
        b = data[e]
        counts[b] = counts.get(b, 0.0) + wsum
        total += wsum
        s = data.find(pat, s + 1, i - 1)
    if total == 0.0:
        return None
    return counts, total, mmax


def _last_sep(data, i):
    return max(data.rfind(b' ', 0, i), data.rfind(b'\n', 0, i),
               data.rfind(b'\t', 0, i))


def word_retrieval_counts(data, i):
    """Word-level retrieval: retrieve on words, not byte suffixes.
    - If a partial word is in progress (length >= 2), find earlier
      word-start occurrences of that prefix (' ' + partial), and earlier
      occurrences of (' ' + previous word + ' ' + partial); count the
      byte that followed each.
    - If the context ends at a word boundary, find earlier occurrences
      of (' ' + previous word + ' ') and count the first byte of the
      word that followed.
    Returns (counts, total) or None.
    """
    j = _last_sep(data, i)
    if j < 0:
        return None
    partial = data[j + 1:i]
    counts = {}
    total = 0.0

    def harvest(pat):
        nonlocal total
        if not pat:
            return
        s = data.find(pat, 0, i - len(pat) + 1)
        while s != -1:
            fb = s + len(pat)
            if fb < i:
                b = data[fb]
                counts[b] = counts.get(b, 0.0) + 1.0
                total += 1.0
            s = data.find(pat, s + 1, i - len(pat) + 1)

    prev = b''
    if j >= 1:
        k = _last_sep(data, j)
        prev = data[k + 1:j] if k >= 0 else data[:j]
    if len(partial) >= 2:
        harvest(b' ' + partial)
        if len(prev) >= 2:
            harvest(b' ' + prev + b' ' + partial)
    elif len(partial) == 0 and len(prev) >= 2:
        harvest(b' ' + prev + b' ')
    if total == 0.0:
        return None
    return counts, total


import re as _re

_FACT_RES = [
    _re.compile(rb"(.+?)'s ([a-z ]+?) is "),
    _re.compile(rb"(.+?)'s ([a-z ]+?) was "),
    _re.compile(rb"(.+?) (?:is|was) "),
    _re.compile(rb"(.+?) plays the "),
    _re.compile(rb"(.+?) lives in "),
    _re.compile(rb"(.+?) chose the "),
    _re.compile(rb"(.+?) ordered the "),
    _re.compile(rb"(.+?) buys a bowl of "),
]


def fact_retrieval_counts(data, i):
    """Fact retrieval: if the current sentence stem has the form
    '<entity> ... <copula> ' (e.g. "Priya's favourite kind of cheese is "),
    find earlier occurrences of that exact stem in the passage and count
    the byte that followed each — the first byte of the established
    value. Returns (counts, total) or None.
    """
    ss = max(data.rfind(b'. ', 0, i), data.rfind(b'\n', 0, i))
    if ss < 0:
        start = 0
    elif data[ss:ss + 1] == b'.':
        start = ss + 2
    else:
        start = ss + 1
    stem = data[start:i]
    if len(stem) < 10:
        return None
    for rx in _FACT_RES:
        if rx.fullmatch(stem):
            counts = {}
            total = 0.0
            s = data.find(stem, 0, i - 1)
            while s != -1:
                fb = s + len(stem)
                if fb < i:
                    b = data[fb]
                    counts[b] = counts.get(b, 0.0) + 1.0
                    total += 1.0
                s = data.find(stem, s + 1, i - 1)
            return (counts, total) if total > 0 else None
    return None


V2_DEFAULT = dict(max_len=48, min_len=9, len_gamma=1.0, pos_rho=1.0,
                  pos_scale=500.0, lam=0.8, kappa=1.0, w_word=0.0,
                  w_fact=0.0, lam_len_boost=0.0)


def v2_components(data, i, params):
    """Return list of (counts, total, weight) retrieval components plus
    the aggregate match's Mmax (0 if no aggregate match)."""
    comps = []
    mmax = 0
    agg = agg_retrieval_counts(data, i, params['max_len'], params['min_len'],
                               params['len_gamma'], params['pos_rho'],
                               params['pos_scale'])
    if agg is not None:
        counts, total, mmax = agg
        comps.append((counts, total, 1.0))
    if params.get('w_word'):
        w = word_retrieval_counts(data, i)
        if w is not None:
            comps.append((w[0], w[1], params['w_word']))
    if params.get('w_fact'):
        f = fact_retrieval_counts(data, i)
        if f is not None:
            comps.append((f[0], f[1], params['w_fact']))
    return comps, mmax


def predict_v2(data, i, params, base_p=None):
    """Predict byte at position i of data with the v2 model.
    Returns (p, info)."""
    if base_p is None:
        base_p = predict_base(data[max(0, i - 8):i])
    comps, mmax = v2_components(data, i, params)
    if not comps:
        return base_p, {'retrieval': False}
    total_eff = 0.0
    mix = [0.0] * 256
    for counts, total, w in comps:
        total_eff += w * total
        for b, c in counts.items():
            mix[b] += w * c
    if total_eff == 0.0:
        return base_p, {'retrieval': False}
    lam_eff = params['lam'] * total_eff / (total_eff + params['kappa'])
    boost = params.get('lam_len_boost', 0.0)
    if boost and params['max_len']:
        lam_eff *= (1.0 - boost) + boost * (mmax / params['max_len'])
    p = [(1.0 - lam_eff) * base_p[b] + lam_eff * (mix[b] / total_eff)
         for b in range(256)]
    return p, {'retrieval': True, 'Mmax': mmax, 'N_eff': total_eff,
               'lam_eff': lam_eff}


def score_bytes_v2(data, params):
    """Score one passage causally with the v2 model. Returns (bits, n)."""
    bits = 0.0
    for i, byte in enumerate(data):
        p, _ = predict_v2(data, i, params)
        bits += -math.log2(p[byte])
    return bits, len(data)


# ===========================================================================
# Round 3: field-aligned copy component ("slot copy") + v3 predictor.
#
# Motivation: Rounds 1-2 retrieval matches suffixes of the *context*, but
# in the meds-log prompt the values to write (item, amount) never appear
# in the entry prefix's suffix -- they sit in the request line, and the
# entry's already-written fields (date, time) differ from every example
# record, so no long suffix matches. This component aligns on the record
# STRUCTURE instead:
#   * complete records in the context define the schema: the field count,
#     each field's shape (amount-shaped / alphabetic / constant);
#   * the "source line" is the non-record line that mentions all the
#     already-written field values (the request);
#   * for the field being written it copies, from the source line, the
#     content tokens not already consumed by earlier fields -- amount
#     tokens for an amount-shaped field, the remaining content words
#     (minus a generic stopword list) for an alphabetic field, with the
#     examples' capitalisation;
#   * a field that is constant across all complete records is copied
#     from the records themselves.
# It returns a (counts, total) component in the same style as the
# retrieval components and is mixed by predict_v3; generation remains
# byte-by-byte through the model. Values are copied from the prompt at
# run time -- nothing about any specific item/amount is built in.
# ===========================================================================

# A small generic English stopword / imperative-verb list -- a standard
# mechanism hyperparameter (like a stopword list in information
# retrieval), fixed a priori, not fit to any test set.
COPY_FUNCTION_WORDS = frozenset({
    'log', 'add', 'record', 'note', 'enter', 'take', 'taken', 'please',
    'kindly', 'could', 'would', 'you', 'request', 'entry', 'at', 'on',
    'of', 'the', 'a', 'an', 'for', 'me', 'my', 'in',
})

_TOKEN_STRIP_CHARS = ',().;:'
_LINE_WINDOW = 400  # records are short; bound the per-position scan


def _extract_record(line):
    """Record part of a line: text after the last ': ' label preceding
    the first ' | ' separator ('Entry: 2026-.. | ..' -> '2026-.. | ..').
    Unlabelled lines are returned unchanged."""
    idx = line.find(' | ')
    if idx < 0:
        return line
    lab = line.rfind(': ', 0, idx)
    return line[lab + 2:] if lab >= 0 else line


def _field_shape(vals):
    if not vals:
        return 'other'
    if all(v[:1].isdigit() for v in vals):
        return 'amount'
    if all(_re.fullmatch(r'[A-Za-z][A-Za-z ]*', v) for v in vals):
        return 'alpha'
    return 'other'


def _source_tokens(line):
    s = _re.sub(r'^[A-Za-z ]+:\s*', '', line.strip())
    toks = []
    for raw in s.split():
        t = raw.strip(_TOKEN_STRIP_CHARS)
        if t:
            toks.append(t)
    return toks


def _amount_span(toks, consumed_lower):
    """Index span of the amount tokens: the first digit-bearing token
    not already consumed, plus a following alphabetic unit token."""
    for j, t in enumerate(toks):
        if any(ch.isdigit() for ch in t) and t.lower() not in consumed_lower:
            if (j + 1 < len(toks) and toks[j + 1].isalpha()
                    and toks[j + 1].lower() not in COPY_FUNCTION_WORDS):
                return j, j + 2
            return j, j + 1
    return None


def _extract_amount(toks, consumed_lower):
    span = _amount_span(toks, consumed_lower)
    if span is None:
        return None
    return ' '.join(toks[span[0]:span[1]])


def _extract_item(toks, consumed_lower):
    span = _amount_span(toks, consumed_lower)
    words = []
    for j, t in enumerate(toks):
        if span is not None and span[0] <= j < span[1]:
            continue
        if t.lower() in consumed_lower:
            continue
        if t.lower() in COPY_FUNCTION_WORDS:
            continue
        if _re.fullmatch(r'[A-Za-z]+', t):
            words.append(t)
    if not words:
        return None
    return ' '.join(words)


def copy_component_counts(data, i, cfg):
    """Field-aligned copy component. Returns (counts, total) or None.
    cfg keys: use_const, use_request, ex_fallback, w_copy."""
    ctx = data[:i]
    nl = ctx.rfind(b'\n')
    line = ctx[nl + 1:].decode('latin-1')
    if len(line) > _LINE_WINDOW:
        line = line[-_LINE_WINDOW:]
    if ' | ' not in line:
        return None
    prev = ctx[:nl].decode('latin-1') if nl >= 0 else ''
    prev_lines = prev.split('\n') if prev else []
    records = [_extract_record(ln) for ln in prev_lines if ' | ' in ln]
    if len(records) < 2:
        return None
    from collections import Counter
    modal_sep = Counter(r.count(' | ') for r in records).most_common(1)[0][0]
    complete = [r for r in records if r.count(' | ') == modal_sep]
    if len(complete) < 2:
        return None
    n_fields = modal_sep + 1
    rec_fields = [r.split(' | ') for r in complete]
    fields = _extract_record(line).split(' | ')
    k = len(fields) - 1
    if k >= n_fields:
        return None
    partial = fields[-1]
    completed = fields[:-1]
    vals = [rf[k] for rf in rec_fields if len(rf) > k]
    if not vals:
        return None
    target = None
    if cfg.get('use_const') and all(v == vals[0] for v in vals):
        target = vals[0]
    elif cfg.get('use_request'):
        shape = _field_shape(vals)
        if shape in ('amount', 'alpha'):
            src = None
            comp_lower = [c.lower() for c in completed]
            amap = None
            forms = None
            if cfg.get('use_alias'):
                # A completed field may have been WRITTEN under its
                # canonical name while the source line names it by its
                # alias (that is the whole point of alias resolution);
                # when locating the source line, accept any surface
                # form the context equates with the written value.
                amap = _learn_aliases(prev_lines, rec_fields,
                                      cfg.get('alias_pairs', True),
                                      cfg.get('alias_list', True))
                forms = []
                for c in comp_lower:
                    alts = {c}
                    for a, canon in amap.items():
                        if canon.lower() == c:
                            alts.add(a)
                    forms.append(alts)
            for ln in reversed(prev_lines):
                if ' | ' in ln or not ln.strip():
                    continue
                low = ln.lower()
                if forms is not None:
                    ok = all(any(a in low for a in alts)
                             for alts in forms)
                else:
                    ok = all(c in low for c in comp_lower)
                if ok:
                    src = ln
                    break
            if src is not None:
                toks = _source_tokens(src)
                consumed = {c.lower() for c in completed}
                if shape == 'amount':
                    target = _extract_amount(toks, consumed)
                else:
                    item = _extract_item(toks, consumed)
                    if item:
                        target = item[0].upper() + item[1:]
                        if amap:
                            canon = amap.get(_norm_alias_key(item))
                            if canon:
                                target = canon
        if target is None and cfg.get('ex_fallback'):
            target = Counter(vals).most_common(1)[0][0]
    elif cfg.get('ex_fallback'):
        target = Counter(vals).most_common(1)[0][0]
    if target is None:
        return None
    full = target + (' | ' if k < n_fields - 1 else '\n')
    if not full.startswith(partial) or len(partial) >= len(full):
        return None
    b = full[len(partial)].encode('latin-1')[0]
    w = cfg.get('w_copy', 10.0)
    return {b: w}, w


V3_COPY_DEFAULT = dict(use_const=True, use_request=True, ex_fallback=False,
                       w_copy=10.0, lam_copy=0.95, kappa_copy=1.0)


def predict_v3(data, i, params, base_p=None):
    """v2 prediction + field-aligned copy component. params = the v2
    parameter dict plus the copy keys (see V3_COPY_DEFAULT)."""
    p, info = predict_v2(data, i, params, base_p)
    cc = copy_component_counts(data, i, params)
    if cc is None:
        return p, info
    counts, total = cc
    lam_eff = (params.get('lam_copy', 0.95) * total
               / (total + params.get('kappa_copy', 1.0)))
    p = [(1.0 - lam_eff) * p[b] + lam_eff * (counts.get(b, 0.0) / total)
         for b in range(256)]
    info = dict(info)
    info['copy'] = True
    info['copy_lam_eff'] = lam_eff
    return p, info


def score_bytes_v3(data, params):
    """Score one passage causally with the v3 model. Returns (bits, n)."""
    bits = 0.0
    for i, byte in enumerate(data):
        p, _ = predict_v3(data, i, params)
        bits += -math.log2(p[byte])
    return bits, len(data)


# ===========================================================================
# Round 5: alias learning for the copy component.
#
# Scott's shorthand problem: he writes "log suso 150 mg", and v3 dutifully
# copies the item token it finds -- "Suso" -- although his name for the
# med is Sunosi. v4 learns alias -> canonical mappings FROM THE PROMPT
# CONTEXT, the same way slot copy learns the record schema, and applies
# them while writing an alphabetic (item) field:
#
#   (B) explicit alias lists: a line "Aliases: suso = Sunosi,
#       para = Paracetamol" contributes both pairs;
#   (A) paired examples: a request line followed (within two lines) by
#       a complete record whose two leading fields (date, time in this
#       format) both appear in the request AND whose amount field
#       equals the amount extracted from the request contributes
#       extracted-request-item -> that record's item field, where the
#       item field is the schema's unique non-constant alphabetic
#       field.
#
# Nothing about any specific alias or med is built in: the map is
# rebuilt from the context lines at every position, keys are the
# normalised (lower-cased, whitespace-collapsed) item phrases extracted
# from requests, and values are the canonical names exactly as written
# in the evidence. If the context carries no alias evidence the map is
# empty and v4 is byte-for-byte v3. The lookup happens only inside the
# copy component's alphabetic-field branch, so it can only engage in
# record-shaped contexts at all.
#
# One interaction is load-bearing: once the item field has been written
# under its canonical name, the NEXT field's source-line search would
# fail, because the request line names the item by its alias. The
# source search therefore accepts, for each already-written value, any
# surface form the learned map equates with it (the value itself plus
# every alias that resolves to it).
# ===========================================================================

_ALIAS_LABEL_RE = _re.compile(r'^\s*alias(?:es)?\s*:\s*(.+)$',
                              _re.IGNORECASE)


def _norm_alias_key(s):
    return ' '.join(s.lower().split())


def _learn_aliases(prev_lines, rec_fields, use_pairs=True, use_list=True):
    """Learn alias -> canonical item mappings from the context lines.
    Returns a dict {normalised alias phrase: canonical item string}."""
    amap = {}
    if use_list:
        for ln in prev_lines:
            m = _ALIAS_LABEL_RE.match(ln)
            if not m:
                continue
            for part in _re.split(r'[;,]', m.group(1)):
                if '=' not in part:
                    continue
                a, c = part.split('=', 1)
                a = a.strip().strip(_TOKEN_STRIP_CHARS)
                c = c.strip().strip(_TOKEN_STRIP_CHARS)
                if a and c:
                    amap[_norm_alias_key(a)] = c
    if use_pairs and rec_fields:
        n_fields = len(rec_fields[0])
        item_idx = None
        ambiguous = False
        for k in range(n_fields):
            vals = [rf[k] for rf in rec_fields if len(rf) > k]
            if (len(vals) == len(rec_fields)
                    and _field_shape(vals) == 'alpha'
                    and len(set(vals)) > 1):
                if item_idx is not None:
                    ambiguous = True
                item_idx = k
        if item_idx is not None and not ambiguous:
            for j, ln in enumerate(prev_lines):
                if ' | ' in ln or not ln.strip():
                    continue
                for ln2 in prev_lines[j + 1:j + 3]:
                    rec = _extract_record(ln2)
                    if ' | ' not in rec:
                        continue
                    rf = rec.split(' | ')
                    if len(rf) != n_fields:
                        continue
                    low = ln.lower()
                    if (rf[0].lower() not in low
                            or rf[1].lower() not in low):
                        continue
                    toks = _source_tokens(ln)
                    consumed = {rf[0].lower(), rf[1].lower()}
                    amount = _extract_amount(toks, consumed)
                    if amount is None or amount not in rf:
                        continue
                    item = _extract_item(toks, consumed)
                    if (item and _norm_alias_key(item)
                            != _norm_alias_key(rf[item_idx])):
                        amap[_norm_alias_key(item)] = rf[item_idx]
                    break
    return amap


V4_ALIAS_DEFAULT = dict(use_alias=True, alias_pairs=True, alias_list=True)


def predict_v4(data, i, params, base_p=None):
    """v3 prediction + alias learning (Round 5). The alias layer is on
    unless params explicitly sets use_alias=False; all other parameters
    are the frozen v3 ones."""
    p2 = dict(params)
    for k, v in V4_ALIAS_DEFAULT.items():
        p2.setdefault(k, v)
    return predict_v3(data, i, p2, base_p)


def score_bytes_v4(data, params):
    """Score one passage causally with the v4 model. Returns (bits, n)."""
    bits = 0.0
    for i, byte in enumerate(data):
        p, _ = predict_v4(data, i, params)
        bits += -math.log2(p[byte])
    return bits, len(data)
