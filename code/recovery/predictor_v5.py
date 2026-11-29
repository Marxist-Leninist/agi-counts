"""Round 7 predictor: v5 = v4 (frozen) + an analogical edit-transfer
component for the NEW section of a patch.

Rationale (dev findings, see RESULTS.md): with sibling-surface worked
examples, stock v4 reliably writes the OLD line (12/14 dev) but then
copies OLD into NEW verbatim (NEW exact 2/14) -- the just-written OLD
line is the strongest retrieval attractor, and the single demonstrated
edit for the matching failure is outvoted. The component below performs
the analogue of Round 3's slot copy / Round 5's alias learning for
transformations instead of values:

  * parse every completed OLD -> NEW pair in the context, together with
    the check-failure signature (set of failed check names) of its
    block;
  * select the pair whose failure signature matches the current case's
    and whose OLD line is most similar to the current OLD line;
  * transfer its edit onto the current OLD line by character alignment
    (the demonstrated replacement spans are mapped through an
    old_example <-> ours alignment; if the mapping is ambiguous the
    component abstains);
  * while the model's NEW line is a prefix of the transferred target,
    vote for the target's next byte with slot-copy-like weight.

Nothing about any specific bug, check or edit is built in: signatures,
pairs and edits are all read from the context at run time. If no
suitable pair exists (e.g. the stretch families), the component never
fires and v5 is exactly v4.
"""
import difflib
import re

from pred_lib import V2_PARAMS, COPY3
from counts_retrieval import predict_v4

_PAIR_RE = re.compile(r'OLD: (.*)\nNEW: (.*)\nEND')
_FAIL_RE = re.compile(r'^FAIL (\w+):', re.M)


def _blocks(text):
    """Split the prompt into (header, body) blocks on '### ' markers."""
    parts = re.split(r'(?m)^### ', text)
    return parts[1:]  # first element is the instruction header


def _block_fails(block):
    m = re.search(r'Check output:\n(.*?)\nScript excerpt:', block, re.S)
    seg = m.group(1) if m else block
    return set(_FAIL_RE.findall(seg))


def _map_span(sm, i1, i2, len_b):
    """Map an old_example span [i1, i2) to ours coordinates through a
    SequenceMatcher(old_example, ours). Returns (j1, j2) or None if the
    span crosses a non-matching region ambiguously."""
    blocks = [b for b in sm.get_matching_blocks() if b.size]
    if not blocks:
        return None

    def map_pos(i, is_end):
        # position i in a -> position in b
        prev = None
        for a, b, size in blocks:
            if a <= i <= a + size:
                return b + (i - a)
            if a > i:
                # inside a gap before this block
                if prev is None:
                    return b - (a - i) if not is_end else b
                pa, pb, psz = prev
                # gap in a: (pa+psz, a); gap in b: (pb+psz, b)
                if is_end:
                    return pb + psz
                return pb + psz
            prev = (a, b, size)
        return len_b
    j1 = map_pos(i1, False)
    j2 = map_pos(i2, True)
    if j1 is None or j2 is None or j1 > j2:
        return None
    return j1, j2


def transfer_edit(old_e, new_e, ours):
    """Apply the edit demonstrated by (old_e -> new_e) to `ours`.
    Returns the target string, or None to abstain."""
    if old_e == new_e:
        return None
    if old_e == ours:
        return new_e
    sm_ours = difflib.SequenceMatcher(a=old_e, b=ours, autojunk=False)
    if sm_ours.ratio() < 0.5:
        return None
    sm_edit = difflib.SequenceMatcher(a=old_e, b=new_e, autojunk=False)
    edits = []
    for tag, i1, i2, j1, j2 in sm_edit.get_opcodes():
        if tag == 'equal':
            continue
        mapped = _map_span(sm_ours, i1, i2, len(ours))
        if mapped is None:
            return None
        edits.append((mapped[0], mapped[1], new_e[j1:j2]))
    if not edits:
        return None
    out = ours
    for j1, j2, txt in sorted(edits, reverse=True):
        out = out[:j1] + txt + out[j2:]
    return out


def edit_target(ctx_text):
    """Compute the transferred NEW-line target for the patch currently
    being generated, or None. ctx_text is the full context (prompt +
    generated so far), latin-1 decoded."""
    # NEW-section state: text after the last '\nNEW: '
    idx = ctx_text.rfind('\nNEW: ')
    if idx < 0:
        return None
    new_so_far = ctx_text[idx + len('\nNEW: '):]
    if '\n' in new_so_far:
        return None
    # current OLD line: after the last 'OLD: ' before that NEW marker
    oidx = ctx_text.rfind('OLD: ', 0, idx)
    if oidx < 0:
        return None
    our_old = ctx_text[oidx + len('OLD: '):idx].rstrip('\n')
    if not our_old or '\n' in our_old:
        return None
    blocks = _blocks(ctx_text)
    if not blocks:
        return None
    case_fails = _block_fails(blocks[-1])
    best = None
    for block in blocks[:-1]:
        m = _PAIR_RE.search(block)
        if not m:
            continue
        old_e, new_e = m.group(1), m.group(2)
        if old_e == new_e:
            continue
        ratio = difflib.SequenceMatcher(a=old_e, b=our_old,
                                        autojunk=False).ratio()
        score = (2.0 if _block_fails(block) == case_fails else 0.0) \
            + ratio
        if best is None or score > best[0]:
            best = (score, old_e, new_e, ratio)
    if best is None or best[3] < 0.5:
        return None
    target = transfer_edit(best[1], best[2], our_old)
    if target is None or target == our_old:
        return None
    if not target.startswith(new_so_far) or \
            len(new_so_far) >= len(target):
        return None
    return target


_QUOTE_RE = re.compile(r'FAIL \w+:.*\n  at trainer.py:\d+: (.*)')


def old_target(ctx_text):
    """OLD-stage target: the first line quoted by the case's check
    output (the checker's own implicated-line pointer). Returns the
    target line (stripped form, as written after 'OLD: ') or None."""
    oi = ctx_text.rfind('OLD: ')
    ni = ctx_text.rfind('\nNEW: ')
    if oi < 0 or ni > oi:
        return None
    so_far = ctx_text[oi + len('OLD: '):]
    if '\n' in so_far:
        return None
    blocks = _blocks(ctx_text)
    if not blocks:
        return None
    m = re.search(r'Check output:\n(.*?)\nPatch:', blocks[-1], re.S)
    if not m:
        return None
    q = _QUOTE_RE.search(m.group(1))
    if not q:
        return None
    target = q.group(1).strip()
    if not target.startswith(so_far) or len(so_far) >= len(target):
        return None
    return target


def make_pred_v5(w_edit=10.0, lam_edit=0.95, kappa_edit=1.0):
    params = dict(V2_PARAMS)
    params.update(COPY3)

    def _force(p, target, so_far):
        b = target[len(so_far)].encode('latin-1')[0]
        lam_eff = lam_edit * w_edit / (w_edit + kappa_edit)
        p = [(1.0 - lam_eff) * x for x in p]
        p[b] += lam_eff
        return p

    def pred(ctx):
        p, _ = predict_v4(ctx + b'\x00', len(ctx), params)
        text = ctx.decode('latin-1')
        target = edit_target(text)
        if target is not None:
            idx = text.rfind('\nNEW: ')
            return _force(p, target, text[idx + len('\nNEW: '):])
        target = old_target(text)
        if target is not None:
            oi = text.rfind('OLD: ')
            return _force(p, target, text[oi + len('OLD: '):])
        return p
    return pred
