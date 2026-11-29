"""Round 14 systems: (a) v4 as-is baseline, (b0) v4 + in-context demos
generation ablation, (b) NLX = v4 + natural-language extraction layer.

NLX design (full account in RESULTS.md):
  BUILT IN (generic, uniform, no per-field/per-fact rules):
    - sentence splitting, tokenisation, suffix stemming
    - question analysis: subject (possessive name / capitalised name /
      NP after auxiliary), main verb (only for do-aux questions: first
      content token after the subject), field content words
    - subject attribution of sentences, with pronoun inheritance
      (a pronoun sentence belongs to the most recently named subject)
    - candidate span patterns: verb-object NP, prepositional phrases,
      copula complement, "called/named" complement, "as" role NP, and
      the sentence-leading NP of cleft sentences only ("X is where...")
    - candidates containing the subject, or consisting only of the
      question's own field words, are dropped (a value does not restate
      the subject or the field)
    - evidence gate: a candidate may win only if its sentence shares at
      least one field word (or the main verb) with the question, or it
      comes from a value construction exempt by design ("as" roles,
      cleft leading NPs); otherwise the system abstains
    - "not stated" competes as a scored candidate; if no sentence is
      attributable to the subject, the system abstains outright
  LEARNED / FITTED:
    - the QA behaviour is taught to v4 by in-context worked examples
      (DEMOS): answer format, newest-value convention, and "not stated"
      for absent facts are all demonstrated, and v4's own likelihoods
      help rank the candidate spans (demo answers use values that occur
      in neither the dev nor the held-out gold sets)
    - ranking weights (field bonus, recency bonus, value-pattern bonus,
      field-overlap penalty, abstention margin) are fitted on the dev
      set only, via cached candidate scores (tune_weights.py)
"""
import math
import re
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from counts_retrieval import predict_v4, predict_base

PARAMS = {'max_len': 48, 'min_len': 9, 'len_gamma': 1.0, 'pos_rho': 1.0,
          'pos_scale': 500.0, 'lam': 0.9, 'kappa': 1.0, 'w_word': 1.0,
          'w_fact': 0.0, 'lam_len_boost': 0.5,
          'lam_copy': 0.95, 'kappa_copy': 1.0, 'w_copy': 10.0,
          'use_const': True, 'use_request': True, 'ex_fallback': False,
          'use_alias': True, 'alias_pairs': True, 'alias_list': True}

NOT_STATED = "not stated"

# ---------------------------------------------------------------------------
# generation helpers (conditions a and b0)
# ---------------------------------------------------------------------------

def greedy_gen(prompt, n=48):
    data = list(prompt.encode())
    for _ in range(n):
        ctx = bytes(data)
        p, _ = predict_v4(ctx + b'\x00', len(ctx), PARAMS)
        y = max(range(256), key=lambda b: p[b])
        data.append(y)
        if y == 0x0a:
            break
    out = bytes(data[len(prompt):]).decode('utf-8', 'replace')
    return out.split('\n')[0].strip()


# Demo answers are values that appear in NO dev/held-out gold or old set.
DEMOS = (
    "Passage: Anna's favourite fruit is pear. She keeps her spare key in a tin.\n"
    "Question: What is Anna's favourite fruit?\n"
    "Answer: pear\n\n"
    "Passage: Ben sets his alarm for seven o'clock. He works as a driver.\n"
    "Question: What time does Ben set his alarm for?\n"
    "Answer: seven o'clock\n\n"
    "Passage: Clara works as a teacher at the school.\n"
    "Question: What job does Clara have?\n"
    "Answer: a teacher\n\n"
    "Passage: Dan's bicycle was black last year. His bicycle is yellow now.\n"
    "Question: What colour is Dan's bicycle?\n"
    "Answer: yellow\n\n"
    "Passage: Erin collects postcards from the market.\n"
    "Question: What does Erin collect?\n"
    "Answer: postcards\n\n"
    "Passage: The bus crosses the bridge every hour.\n"
    "Question: What does the bus cross?\n"
    "Answer: the bridge\n\n"
    "Passage: A kiln is a noun meaning a large oven for baking bricks.\n"
    "Question: What is a kiln?\n"
    "Answer: a large oven\n\n"
    "Passage: Fred's dog is called Rex. Fred comes from Hull.\n"
    "Question: Where does Fred keep his passport?\n"
    "Answer: not stated\n\n"
)


def baseline_answer(passage, question):
    prompt = f"Passage: {passage}\nQuestion: {question}\nAnswer:"
    return greedy_gen(prompt)


def demo_gen_answer(passage, question):
    prompt = DEMOS + f"Passage: {passage}\nQuestion: {question}\nAnswer:"
    return greedy_gen(prompt)


# ---------------------------------------------------------------------------
# text utilities
# ---------------------------------------------------------------------------

TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[a-z]+)?")

IRREGULAR = {'grew': 'grow', 'kept': 'keep', 'went': 'go', 'took': 'take',
             'made': 'make', 'said': 'say', 'saw': 'see', 'gave': 'give',
             'bought': 'buy', 'sold': 'sell', 'drove': 'drive',
             'rode': 'ride', 'wrote': 'write', 'spoke': 'speak',
             'chose': 'choose', 'found': 'find', 'left': 'leave',
             'met': 'meet', 'sat': 'sit', 'stood': 'stand', 'began': 'begin',
             'ran': 'run', 'came': 'come', 'became': 'become',
             'brought': 'bring', 'thought': 'think', 'told': 'tell',
             'knew': 'know', 'felt': 'feel', 'held': 'hold', 'paid': 'pay',
             'sent': 'send', 'built': 'build', 'spent': 'spend',
             'won': 'win', 'lost': 'lose', 'led': 'lead', 'fed': 'feed'}


def stem(w):
    w = w.lower()
    if w in IRREGULAR:
        return IRREGULAR[w]
    if w.endswith("'s"):
        w = w[:-2]
    if len(w) > 4 and w.endswith('ies'):
        return w[:-3] + 'y'
    if len(w) > 4 and w.endswith('ing'):
        return w[:-3]
    if len(w) > 3 and w.endswith('ed'):
        return w[:-2]
    if len(w) > 3 and w.endswith('es') and (w[-3] in 'sxzo' or w.endswith('ches') or w.endswith('shes')):
        return w[:-2]
    if len(w) > 2 and w.endswith('s') and not w.endswith('ss'):
        return w[:-1]
    return w


def split_sentences(text):
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [p for p in parts if p]


def tokens_of(text):
    return [(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


WH = {'what', 'where', 'who', 'when', 'whom', 'whose', 'which', 'how'}
AUX = {'is', 'are', 'was', 'were', 'do', 'does', 'did', 'has', 'have', 'had',
       'can', 'could', 'will', 'would'}
DO_AUX = {'do', 'does', 'did'}
PREPS = {'in', 'on', 'at', 'under', 'behind', 'above', 'below', 'by', 'from',
         'to', 'for', 'with', 'near', 'over', 'into', 'past', 'of'}
FUNC = WH | AUX | PREPS | {
    'the', 'a', 'an', 'her', 'his', 'its', 'their', 'my', 'your', 'our',
    'he', 'she', 'it', 'they', 'we', 'you', 'him', 'them', 'us',
    'and', 'but', 'though', 'or', 'so', 'since', 'after', 'before', 'when',
    'now', 'usually', 'always', 'still', 'also', 'just', 'ever', 'then',
    'there', 'here', 'called', 'named', 'that', 'which', 'this', 'these',
    'those',
}
COPULA = {'is', 'are', 'was', 'were'}


def analyse_question(q):
    toks = tokens_of(q)
    words = [t[0] for t in toks]
    lower = [w.lower() for w in words]
    subject = None
    subj_idx_tok = None
    subj_tokens = set()
    for j, w in enumerate(words):
        if re.match(r"^[A-Z][a-z]+'s$", w):
            subject = w[:-2]
            subj_idx_tok = j
            subj_tokens = {subject.lower()}
            break
    if subject is None:
        for j, w in enumerate(words):
            if j > 0 and re.match(r"^[A-Z][a-z]+$", w):
                subject = w
                subj_idx_tok = j
                subj_tokens = {w.lower()}
                break
    if subject is None:
        # definition-style: "What is a kiln?" -> subject = NP after copula
        for j, lw in enumerate(lower):
            if lw in COPULA and j + 1 < len(words):
                k = j + 1
                if lower[k] in ('a', 'an', 'the'):
                    k += 1
                if k < len(words) and lower[k] not in FUNC:
                    subject = words[k]
                    subj_idx_tok = k
                    subj_tokens = {lower[k]}
                break
    verb = None
    if subject is None:
        # NP after auxiliary: "What did the train pass?"
        for j, lw in enumerate(lower):
            if lw in DO_AUX:
                k = j + 1
                det = None
                if k < len(words) and lower[k] in ('the', 'a', 'an'):
                    det = lower[k]
                    k += 1
                if k < len(words):
                    subject = words[k]
                    subj_idx_tok = k
                    subj_tokens = {lower[k]}
                    if det:
                        subj_tokens.add(det)
                for w2 in reversed(words):
                    if (w2.lower() not in FUNC
                            and w2.lower() not in subj_tokens):
                        verb = w2.lower()
                        break
                break
    elif any(a in DO_AUX for a in lower):
        # named subject + do-aux: verb = first content token after subject
        for j in range(subj_idx_tok + 1, len(words)):
            lw = lower[j]
            if lw not in FUNC and lw not in subj_tokens:
                verb = lw
                break
    if verb in ('have', 'has'):
        verb = None  # possessive auxiliary, not a lexical verb
    if verb is None:
        # -ing lexical verb with a be-auxiliary: "Who is Noah travelling...?"
        for w in words:
            lw = w.lower()
            if lw.endswith('ing') and len(lw) > 4 and lw not in FUNC:
                verb = lw
                break
    subj_stem = stem(subject) if subject else None
    field = set()
    for w in words:
        lw = w.lower()
        if lw in FUNC or lw in subj_tokens:
            continue
        if subj_stem and stem(lw) == subj_stem:
            continue
        if verb and lw == verb:
            continue
        field.add(stem(lw))
    verb_cap = False
    if verb:
        for w in words:
            if w.lower() == verb and re.match(r"^[A-Z]", w):
                verb_cap = True
    return dict(subject=subject, subj_tokens=subj_tokens, verb=verb,
                verb_stem=stem(verb) if verb else None, field=field,
                verb_cap=verb_cap,
                wh=lower[0] if lower else '')


SENT_STOP = {'the', 'a', 'an', 'it', 'he', 'she', 'her', 'his', 'its',
             'their', 'this', 'that', 'these', 'those', 'since', 'someone',
             'there', 'when', 'where', 'what', 'one', 'after', 'before',
             'as', 'on', 'in', 'monday', 'tuesday', 'wednesday', 'thursday',
             'friday', 'saturday', 'sunday', 'january', 'february', 'march',
             'april', 'may', 'june', 'july', 'august', 'september',
             'october', 'november', 'december'}


def sentence_entities(sent):
    """Ordered capitalised name-like tokens (values included; the
    attribution logic decides which of them is the subject)."""
    ents = []
    for (w, s, e) in tokens_of(sent):
        base = w[:-2] if w.endswith("'s") else w
        if re.match(r"^[A-Z][a-z]+$", base) and stem(base) not in SENT_STOP:
            if base.lower() not in ents:
                ents.append(base.lower())
    return ents


PRON_START = {'he', 'she', 'her', 'his', 'hers'}


def attribute_sentences(sentences, subject):
    """Sentences attributable to the subject: they mention it; or they
    open with a pronoun / carry only a possessive pronoun and no other
    entity, in which case they belong to the running subject (the most
    recent sentence-initial entity). A capitalised VALUE name later in
    a pronoun sentence ("...her dog is called Pepper") never steals
    attribution."""
    if subject is None:
        return []
    target = subject.lower()
    out = []
    current = None
    for i, sent in enumerate(sentences):
        toks = [t[0].lower() for t in tokens_of(sent)]
        ents = sentence_entities(sent)
        if target in ents or target in toks:
            out.append(i)
            current = target
            continue
        starts_pron = bool(toks) and toks[0] in PRON_START
        has_poss = any(t in ('her', 'his', 'hers') for t in toks)
        first_is_ent = bool(ents) and toks and \
            (toks[0][:-2] if toks[0].endswith("'s") else toks[0]) == ents[0]
        if starts_pron or (has_poss and not first_is_ent):
            # pronoun-led or possessive-led: belongs to the running
            # subject; capitalised tokens later are values, not subjects
            if current == target:
                out.append(i)
            continue
        if ents:
            current = ents[0]
    return out


# ---------------------------------------------------------------------------
# candidate span extraction
# ---------------------------------------------------------------------------

DET_POSS = ('the', 'a', 'an', 'her', 'his', 'its', 'their', 'my', 'your',
            'our')

def _np_from(sent, toks, i, max_toks=4):
    if i >= len(toks):
        return None
    picked = []
    j = i
    if toks[j][0].lower() in DET_POSS:
        picked.append(j)
        j += 1
    while j < len(toks) and len(picked) < max_toks + 1:
        w = toks[j][0]
        lw = w.lower()
        if lw in FUNC or lw in PREPS or lw in COPULA or lw == 'as':
            break
        if picked:
            gap = sent[toks[j - 1][2]:toks[j][1]]
            if any(c in gap for c in ',;:'):
                break
        picked.append(j)
        j += 1
    content = [k for k in picked if toks[k][0].lower() not in DET_POSS]
    if not content:
        return None
    span = sent[toks[picked[0]][1]:toks[picked[-1]][2]]
    return span.strip(), j


def candidate_spans(sent, qa):
    toks = tokens_of(sent)
    if not toks:
        return []
    lower = [t[0].lower() for t in toks]
    stems = [stem(t[0]) for t in toks]
    out = []

    def add(span, pat):
        if span and 0 < len(span) <= 40:
            out.append((span, pat))

    # sentence-leading NP only for clefts ("The top drawer is where ...",
    # "Tea is what Sofia always orders ...")
    if ' where ' in ' ' + sent.lower() + ' ' or ' what ' in sent.lower():
        r = _np_from(sent, toks, 0)
        if r:
            add(r[0], 'leading_np')

    for j, lw in enumerate(lower):
        if qa['verb_stem'] and stems[j] == qa['verb_stem']:
            r = _np_from(sent, toks, j + 1)
            if r:
                add(r[0], 'verb_object')
        if lw in COPULA:
            k = j + 1
            while k < len(toks) and lower[k] in ('now', 'usually', 'always',
                                                 'still', 'just'):
                k += 1
            if k < len(toks) and lower[k] in ('called', 'named'):
                r = _np_from(sent, toks, k + 1)
                if r:
                    add(r[0], 'called')
            elif k < len(toks) and lower[k] in PREPS:
                r = _np_from(sent, toks, k + 1)
                if r:
                    add(lower[k] + ' ' + r[0], 'copula_pp')
            elif k < len(toks):
                r = _np_from(sent, toks, k)
                if r:
                    add(r[0], 'copula_np')
        if lw in ('called', 'named'):
            r = _np_from(sent, toks, j + 1)
            if r:
                add(r[0], 'called')
        if lw == 'as' and j > 0 and lower[j - 1].endswith('s') \
                and not re.match(r"^[A-Z]", toks[j - 1][0]):
            r = _np_from(sent, toks, j + 1)
            if r:
                add(r[0], 'as_role')
        if lw in PREPS:
            r = _np_from(sent, toks, j + 1)
            if r:
                add(lw + ' ' + r[0], 'pp')
    # generic NP chunks starting at determiners/possessives or capitals
    for j, (w, s, e) in enumerate(toks):
        if w.lower() in DET_POSS or re.match(r"^[A-Z]", w):
            r = _np_from(sent, toks, j)
            if r:
                add(r[0], 'np_chunk')
    # appositive: capitalised NP right after a comma ("a sister, Lucy")
    for j, (w, s, e) in enumerate(toks):
        if j > 0 and ',' in sent[toks[j - 1][2]:s] and \
                re.match(r"^[A-Z]", w):
            r = _np_from(sent, toks, j)
            if r:
                add(r[0], 'appositive')
    # definition: NP after "meaning" / "means" (not "means to ...")
    for j, lw in enumerate(lower):
        if lw == 'meaning' or (lw == 'means' and j + 1 < len(toks)
                               and lower[j + 1] != 'to'):
            r = _np_from(sent, toks, j + 1)
            if r:
                add(r[0], 'definition')
    # dedupe by span, keeping the most specific pattern
    PAT_PRIORITY = ['definition', 'called', 'appositive', 'verb_object',
                    'copula_pp', 'copula_np', 'as_role', 'leading_np', 'pp',
                    'np_chunk']
    seen = {}
    for span, pat in out:
        k = span.lower()
        if k not in seen or PAT_PRIORITY.index(pat) < PAT_PRIORITY.index(
                seen[k][1]):
            seen[k] = (span, pat)
    # sub-spans: drop the final token, and single content tokens
    # ("a silver car" -> "a silver", "silver", "car")
    extra = {}
    for span, pat in list(seen.values()):
        stoks = tokens_of(span)
        if len(stoks) >= 3:
            sub = span[:stoks[-1][1]].strip().rstrip(',')
            if sub:
                extra.setdefault(sub.lower(), (sub, pat + '_sub'))
        for (w, s, e) in stoks:
            if (w.lower() not in DET_POSS and len(w) > 1
                    and w.lower() not in FUNC and w.lower() not in PREPS):
                extra.setdefault(w.lower(), (w, pat + '_sub'))
    for k, v in extra.items():
        seen.setdefault(k, v)
    return list(seen.values())


# ---------------------------------------------------------------------------
# model scoring of candidates
# ---------------------------------------------------------------------------

def score_candidate(context, cand):
    """Average log2 prob per byte of cand + '\n' under v4 given context."""
    ctx = list(context.encode())
    tgt = (cand + '\n').encode()
    total = 0.0
    for b in tgt:
        data = bytes(ctx)
        p, _ = predict_v4(data + bytes([b]), len(ctx), PARAMS)
        total += math.log2(max(p[b], 1e-12))
        ctx.append(b)
    return total / len(tgt)


VALUE_PATTERNS = {'copula_np', 'copula_pp', 'called', 'pp', 'verb_object',
                  'as_role', 'leading_np', 'definition', 'appositive'}
GATE_EXEMPT_PATTERNS = {'as_role', 'leading_np', 'definition'}
WH_PREF = {'where': {'pp', 'copula_pp'},
           'what': {'copula_np', 'called', 'verb_object', 'as_role',
                    'leading_np', 'definition', 'appositive'},
           'who': {'called', 'copula_np', 'appositive'},
           'when': {'pp', 'copula_pp'}}

# fitted on dev by tune_weights.py (defaults = pre-tuning values)
WEIGHTS = {'w_field': 3.0, 'w_rec': 1.0, 'w_pat': 0.0, 'w_overlap': 0.0, 'margin': -0.5, 'w_whpat': 2.0, 'w_verb': 1.0}  # fitted on dev by tune_weights.py (dev 35/37)


def split_clauses(sent):
    parts = re.split(r',\s+|\s+and\s+|\s+but\s+', sent)
    parts = [p.strip().rstrip('.') for p in parts if p.strip()]
    merged = []
    for p in parts:
        ptoks = tokens_of(p)
        if (merged and len(ptoks) <= 3 and ptoks
                and re.match(r"^[A-Z]", ptoks[0][0])):
            merged[-1] = merged[-1] + ', ' + p  # appositive fragment
        else:
            merged.append(p)
    return merged


def nlx_scored(passage, question):
    """Score every candidate once. Returns (scored, ns_score); scored
    entries: (span, model, field, recency, overlap, sent_idx, pattern,
    whpref, exempt). (None, None) = abstain outright: no attributable
    sentence, or the verb-evidence rule fired (the question's lexical
    verb occurs in the passage but in no sentence about the subject --
    the signature of a presupposed event)."""
    qa = analyse_question(question)
    sentences = split_sentences(passage)
    subj_idx = attribute_sentences(sentences, qa['subject'])
    if not subj_idx:
        return None, None

    if qa['verb_stem']:
        subj_stems = set()
        for i in subj_idx:
            subj_stems |= {stem(t[0]) for t in tokens_of(sentences[i])}
        if qa['verb_stem'] not in subj_stems:
            if qa.get('verb_cap'):
                qa = dict(qa, verb_stem=None)  # a name, not a verb: ignore
            else:
                # the presupposed event is stated nowhere for this
                # subject (whether or not it occurs elsewhere)
                return None, None

    # clause list: (global_clause_idx, sent_idx, clause_text)
    clauses = []
    g = 0
    subj_set = set(subj_idx)
    for i, s in enumerate(sentences):
        for c in split_clauses(s):
            if i in subj_set:
                clauses.append((g, i, c))
            g += 1
    total_clauses = g

    def field_score(clause):
        st = {stem(t[0]) for t in tokens_of(clause)}
        return len(qa['field'] & st)

    def verb_match(clause):
        if not qa['verb_stem']:
            return 0
        st = {stem(t[0]) for t in tokens_of(clause)}
        return 1 if qa['verb_stem'] in st else 0

    exempt = set(GATE_EXEMPT_PATTERNS)
    if qa['wh'] in ('what', 'who'):
        exempt |= {'copula_np', 'called', 'appositive'}
    if qa['wh'] in ('where', 'when'):
        exempt |= {'pp', 'copula_pp'}

    subj_low = (qa['subject'] or '').lower()
    subj_stem = stem(qa['subject']) if qa['subject'] else None
    cands = []
    for gidx, i, clause in clauses:
        fs = field_score(clause)
        vm = verb_match(clause)
        for span, pat in candidate_spans(clause, qa):
            span_toks = [t[0].lower() for t in tokens_of(span)]
            span_stems_all = {stem(t) for t in span_toks}
            if subj_stem and subj_stem in span_stems_all:
                continue  # a value does not restate the subject
            span_stems = {stem(t) for t in span_toks
                          if t not in DET_POSS}
            if span_stems and span_stems <= qa['field']:
                continue  # candidate is only the field phrase itself
            overlap = len(span_stems & qa['field'])
            cands.append((span, gidx, fs, pat, overlap, vm))
    if not cands:
        return None, None
    cands.sort(key=lambda c: (c[2] + c[5], c[1]), reverse=True)
    cands = cands[:12]
    context = DEMOS + f"Passage: {passage}\nQuestion: {question}\nAnswer: "
    pref = WH_PREF.get(qa['wh'], set())
    scored = []
    for span, gidx, fs, pat, overlap, vm in cands:
        sc = score_candidate(context, span)
        rec = (gidx / (total_clauses - 1)) if total_clauses > 1 else 1.0
        base_pat = pat.replace('_sub', '')
        whpref = 1 if base_pat in pref else 0
        is_exempt = 1 if (base_pat in exempt or vm == 1) else 0
        scored.append((span, sc, fs, rec, overlap, gidx, pat, whpref,
                       is_exempt, vm))
    ns = score_candidate(context, NOT_STATED)
    return scored, ns


def nlx_combine(scored, ns, w=None):
    if w is None:
        w = WEIGHTS
    if scored is None:
        return NOT_STATED
    best_span, best_total = None, None
    for span, sc, fs, rec, overlap, i, pat, whpref, is_exempt, vm in scored:
        if fs < 1 and not is_exempt:
            continue  # no shared evidence between question and sentence
        total = (sc + w['w_field'] * fs + w['w_rec'] * rec
                 + w.get('w_verb', 0.0) * vm
                 + (w['w_pat'] if pat.replace('_sub', '') in VALUE_PATTERNS
                    else 0.0)
                 + w.get('w_whpat', 0.0) * whpref
                 - w['w_overlap'] * overlap)
        if best_total is None or total > best_total:
            best_span, best_total = span, total
    if best_span is None or ns >= best_total + w['margin']:
        return NOT_STATED
    return best_span


def nlx_answer(passage, question, w=None, trace=None):
    scored, ns = nlx_scored(passage, question)
    if trace is not None:
        trace['scored'] = scored
        trace['ns'] = ns
    return nlx_combine(scored, ns, w)


# ---------------------------------------------------------------------------
# scoring helpers
# ---------------------------------------------------------------------------

LEAD_STRIP = {'the', 'a', 'an', 'in', 'on', 'at', 'under', 'behind', 'above',
              'below', 'by', 'from', 'to', 'for', 'past', 'near', 'over',
              'into'}


def normalize(s):
    if s is None:
        return None
    s = s.lower().strip().strip('."\',;:!?')
    s = re.sub(r'\s+', ' ', s)
    toks = s.split(' ')
    while toks and toks[0] in LEAD_STRIP:
        toks = toks[1:]
    return ' '.join(toks)


def is_abstention(ans):
    if ans is None:
        return True
    a = ans.lower()
    return 'not stated' in a or a.strip() in ('', 'unknown', 'not mentioned')
