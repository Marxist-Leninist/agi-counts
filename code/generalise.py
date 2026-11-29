"""AGI Counts Round 16 -- a generalisation layer in the Counts spirit.

The counting core (v4) memorises which bytes follow which bytes.  This
layer adds the two things the core cannot do, using only counting-era
machinery -- template alignment over worked examples, a fact store, and
graph search over that store.  No gradient training, and nothing about
any specific fact or relation is written into this code: every relation,
every surface wording and every composition rule is learned at run time
from the teaching text in teach.py.

MECHANISM (precise enough to reimplement)
-----------------------------------------
1. LEMMATISATION.  A small generic English lemmatiser (irregular map +
   -ies/-es/-ed/-s rules) maps inflected tokens to a common form, so
   frames learned from "passes" also match "passed", and "is/was" both
   become "be".  This is declared generic machinery, like a stopword
   list in classical IR.

2. FRAME LEARNING.  Each teaching GROUP states one fact several ways
   and names its canonical triple (S | relation | O).  For every variant
   sentence the learner locates the S and O fillers (whole-token or
   possessive-stem match) and converts the sentence into a FRAME: the
   token sequence with the fillers replaced by slots, determiners
   replaced by a DET element (which also matches possessive forms like
   "her" or "Nora's"), and any other capitalised name replaced by a
   WILDCARD slot (agents such as "Mia put ...").  Frames from all groups
   sharing a canonical relation phrase are POOLED under that relation.
   Pooling is the generalisation step: a frame learned from
   train/harbour applies to bus/lighthouse, because the fillers are
   slots, not literals.  Question ("ask:") lines become question frames
   the same way: the mentioned filler becomes a KNOWN slot, the other
   filler is the answer role.

3. EXTRACTION.  A passage sentence is matched against every learned
   statement frame (most literal frames first) by a backtracking
   matcher over lemmatised tokens; slots capture 1-4 raw tokens.  A
   successful match yields a fact (subject, canonical relation, object)
   plus its source sentence and position.  Possessive determiners are
   resolved against the most recent named person ("her bag" after a
   sentence about Nora -> key "nora's bag"), and a later bare mention
   ("the bag") unifies with the unique owned entity of that head noun.
   Facts keep their position; for a given (subject, relation) the
   NEWEST fact wins (changed-fact rule).

4. QUESTION ANSWERING.  The question is matched against the learned
   question frames (the mentioned entity, found by scanning the
   question for known entity strings, is replaced by the KNOWN slot).
   If no frame matches and the question contains a possessive relation
   expression ("Carl's brother"), that expression is resolved through
   the fact store -- the relation noun is one the learner saw after a
   possessive slot in some frame -- and matching is retried with the
   resolved entity substituted.  With (relation, entity, known-role)
   established, the answer is found in the store:
     - direct fact (newest), or
     - a CHAIN: a path of facts subject->object of length <= 3 whose
       relation sequence reduces to the asked relation under the
       learned composition rules (adjacent-pair rewriting).  For
       "where" questions the sequence must reduce to a relation the
       learner has seen answer a where-question (its location set).
       Where-questions prefer the DEEPEST valid path (the outermost
       location); other questions prefer the shallowest.
   Composition rules and the location set are learned from the CHAIN
   teaching blocks: the path from the asked entity to the stated answer
   is found in the example's own fact graph, and its adjacent relation
   pairs are recorded as composing to the question's relation (for
   where-questions, to the path's final relation).

5. HONESTY.  No frame match, no fact, no valid path -> abstain
   (answer None).  Chained answers carry both source sentences as
   provenance and are flagged inferred=True.
"""

import re
from collections import defaultdict

# ---------------------------------------------------------------------------
# generic English machinery (declared, fixed a priori -- not fit to any test)
# ---------------------------------------------------------------------------

DETS = {"the", "a", "an", "this", "that", "these", "those"}
POSS_DETS = {"her", "his", "their", "my", "your", "our", "its"}
PRON_POSS = POSS_DETS  # determiners that are pronouns (owner = a person)

IRREG = {
    "is": "be", "are": "be", "was": "be", "were": "be", "am": "be",
    "been": "be", "goes": "go", "does": "do", "did": "do", "has": "have",
    "lies": "lie", "sits": "sit", "sat": "sit", "took": "take", "put": "put",
}

TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+|[^\sA-Za-z\d]")


def tokenize(text):
    toks = TOKEN_RE.findall(text)
    while toks and toks[-1] in (".", "?", "!"):
        toks.pop()
    return toks


def lem(tok):
    t = tok.lower()
    if t in IRREG:
        return IRREG[t]
    if len(t) > 3 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 3 and t.endswith("es") and (t[-3] in "sxz"
                                           or t[-4:-2] in ("ch", "sh")):
        return t[:-2]
    if len(t) > 3 and t.endswith("ed"):
        base = t[:-2]
        # undouble only consonant doubles that inflection creates
        # (stopped -> stop); genuine doubles stay (passed -> pass,
        # filled -> fill)
        if base[-2:] in ("pp", "tt", "nn", "mm", "bb", "gg", "rr", "dd",
                         "zz"):
            base = base[:-1]
        return base
    if len(t) > 2 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def stem_of(tok):
    """Token with a possessive 's stripped, lowercased."""
    t = tok.lower()
    if t.endswith("'s"):
        t = t[:-2]
    return t


def is_det(tok):
    return tok.lower() in DETS or tok.lower() in POSS_DETS


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


# ---------------------------------------------------------------------------
# frames
# ---------------------------------------------------------------------------
# element forms:
#   ('lit', lemma)      literal lemmatised token
#   ('det',)            determiner slot (records possessive owner if any)
#   ('slot', role)      filler slot, role 'S' or 'O' (statements)
#   ('slotposs', role)  filler inside a possessive token ("Carl's")
#   ('known', role)     mentioned-entity slot (questions)
#   ('knownposs', role) mentioned entity inside a possessive token
#   ('wild',)           any other name-like NP (agents)

class Frame:
    __slots__ = ("elements", "relation", "kind", "known_role",
                 "answer_role", "wh", "n_lit", "src")

    def __init__(self, elements, relation, kind, known_role=None,
                 answer_role=None, wh=None, src=""):
        self.elements = elements
        self.relation = relation
        self.kind = kind
        self.known_role = known_role
        self.answer_role = answer_role
        self.wh = wh
        self.n_lit = sum(1 for e in elements if e[0] == "lit")
        self.src = src

    def __repr__(self):
        return f"<Frame {self.kind} {self.relation} {self.elements}>"


def _locate(toks, filler):
    """Index of the token realising `filler` (exact or possessive stem)."""
    for i, t in enumerate(toks):
        if stem_of(t) == filler or lem(t) == filler:
            return i
    return None


def build_frame(sentence, s_fill, o_fill, relation, kind,
                known_role=None, answer_role=None):
    toks = tokenize(sentence)
    i_s = _locate(toks, s_fill) if s_fill else None
    i_o = _locate(toks, o_fill) if o_fill else None
    if kind == "stmt" and (i_s is None or i_o is None or i_s == i_o):
        return None
    elements = []
    for i, t in enumerate(toks):
        low = t.lower()
        if kind == "stmt" and i == i_s:
            elements.append(("slotposs", "S") if t.endswith("'s")
                            else ("slot", "S"))
        elif kind == "stmt" and i == i_o:
            elements.append(("slotposs", "O") if t.endswith("'s")
                            else ("slot", "O"))
        elif kind == "ask" and (i == i_s or i == i_o):
            role = "S" if i == i_s else "O"
            elements.append(("knownposs", role) if t.endswith("'s")
                            else ("known", role))
        elif is_det(t):
            elements.append(("det",))
        elif t[:1].isupper() and low not in (s_fill, o_fill) \
                and kind == "stmt":
            # a capitalised non-filler name: an agent ("Mia put ...",
            # "... by Mia") -- a wildcard slot.  (Questions never get
            # wildcards: a sentence-initial "What" is a literal.)
            elements.append(("wild",))
        else:
            # literals carry both the lemma (normalised matching) and
            # the raw lowercased form (canonical-only ablation matching)
            elements.append(("lit", lem(t), t.lower()))
    wh = lem(toks[0]) if kind == "ask" and toks else None
    return Frame(elements, relation, kind, known_role=known_role,
                 answer_role=answer_role, wh=wh, src=sentence)


# ---------------------------------------------------------------------------
# the learner / system
# ---------------------------------------------------------------------------

class Generaliser:
    def __init__(self, teaching_text, ablate_norm=False, ablate_chain=False):
        self.ablate_norm = ablate_norm
        self.ablate_chain = ablate_chain
        self.stmt_frames = []          # all statement frames
        self.ask_frames = []           # all question frames
        self.rules = {}                # (r1, r2) -> rout, learned from chains
        self.location_relations = set()
        self.relation_nouns = {}       # noun lemma -> relation (possessives)
        self.chain_log = []
        self._learn(teaching_text)

    # -- learning -----------------------------------------------------------

    def _learn(self, text):
        blocks = [b.strip() for b in text.strip().split("\n\n") if b.strip()]
        chains = []
        for block in blocks:
            lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            head = lines[0]
            if head == "GROUP":
                self._learn_group(lines[1:])
            elif head == "CHAIN":
                chains.append(lines[1:])
        # frames must exist before chains can be processed.  Chain
        # teaching always uses the FULL frame set (composition rules are
        # chaining knowledge); the normalisation ablation restricts only
        # the frames used at QA time.
        self._collect_relation_nouns()
        if self.ablate_norm:
            self._restrict_to_canonical()
        self.stmt_frames.sort(key=lambda f: -f.n_lit)
        self.ask_frames.sort(key=lambda f: -f.n_lit)
        if self.ablate_norm:
            self.stmt_frames_qa.sort(key=lambda f: -f.n_lit)
            self.ask_frames_qa.sort(key=lambda f: -f.n_lit)
        for lines in chains:
            self._learn_chain(lines)

    def _learn_group(self, lines):
        means = None
        says, asks = [], []
        for ln in lines:
            if ln.startswith("means:"):
                parts = [p.strip().lower()
                         for p in ln[len("means:"):].split("|")]
                means = (parts[0], parts[1], parts[2])
            elif ln.startswith("say:"):
                says.append(ln[len("say:"):].strip())
            elif ln.startswith("ask:"):
                asks.append(ln[len("ask:"):].strip())
        if means is None:
            return
        s_fill, relation, o_fill = means
        for s in says:
            f = build_frame(s, s_fill, o_fill, relation, "stmt")
            if f is not None:
                f.src = s
                self.stmt_frames.append(f)
        for q in asks:
            toks = tokenize(q)
            i_s, i_o = _locate(toks, s_fill), _locate(toks, o_fill)
            if (i_s is None) == (i_o is None):
                continue  # exactly one filler must be mentioned
            known_role = "S" if i_s is not None else "O"
            answer_role = "O" if known_role == "S" else "S"
            f = build_frame(q, s_fill, o_fill, relation, "ask",
                            known_role=known_role, answer_role=answer_role)
            if f is not None:
                self.ask_frames.append(f)
                # A relation joins the location set only if it is asked
                # about with the bare copula frame ("Where is the X?")
                # -- not merely because some where-question exists for
                # it ("Where does Owen work?" does not make Owen's job
                # a location of Owen in the containment sense).
                content = [e[1] for e in f.elements if e[0] == "lit"]
                if f.wh == "where" and set(content) <= {"where", "be"}:
                    self.location_relations.add(relation)

    def _collect_relation_nouns(self):
        """Nouns that appear right after a possessive slot in any frame
        ("Carl's *brother*") -- used to resolve possessive expressions
        in questions.  Learned from the frames, not listed by hand."""
        for f in self.stmt_frames + self.ask_frames:
            els = f.elements
            for j, e in enumerate(els[:-1]):
                if e[0] in ("slotposs", "knownposs") and els[j + 1][0] == "lit":
                    self.relation_nouns[els[j + 1][1]] = f.relation

    def _restrict_to_canonical(self):
        """Ablation: the QA-time frame sets keep only the FIRST frame of
        each relation in teaching order (the canonical wording), and
        matching at QA time uses no lemmatisation.  The full sets are
        kept for chain teaching."""
        seen, keep = set(), []
        for f in self.stmt_frames:
            if f.relation not in seen:
                seen.add(f.relation)
                keep.append(f)
        self.stmt_frames_qa = keep
        seen, keep = set(), []
        for f in self.ask_frames:
            if f.relation not in seen:
                seen.add(f.relation)
                keep.append(f)
        self.ask_frames_qa = keep

    def _qa_frames(self, kind, full=False):
        if full or not self.ablate_norm:
            return self.stmt_frames if kind == "stmt" else self.ask_frames
        return self.stmt_frames_qa if kind == "stmt" else self.ask_frames_qa

    # -- frame matching ------------------------------------------------------

    def _lem_tok(self, tok, full=False):
        if self.ablate_norm and not full:
            return tok.lower()
        return lem(tok)

    def _match(self, frame, toks, full=False):
        """Backtracking match of a statement frame against raw tokens.
        Returns a list of captures [(role, span_tokens, poss_owner)] or
        None.  poss_owner: None, ('pron',) for a possessive pronoun
        determiner, or ('name', stem) for "Nora's"."""
        raw_mode = self.ablate_norm and not full
        lems = [t.lower() if raw_mode else lem(t) for t in toks]
        els = frame.elements
        n = len(toks)

        def rec(ei, ti, caps, poss):
            if ei == len(els):
                return caps if ti == n else None
            e = els[ei]
            kind = e[0]
            if kind == "lit":
                want = e[2] if raw_mode else e[1]
                if ti < n and lems[ti] == want:
                    return rec(ei + 1, ti + 1, caps, poss)
                return None
            if kind == "det":
                if ti < n:
                    low = toks[ti].lower()
                    if low in DETS:
                        return rec(ei + 1, ti + 1, caps, None)
                    if low in POSS_DETS:
                        return rec(ei + 1, ti + 1, caps, ("pron", low))
                    if toks[ti].endswith("'s"):
                        return rec(ei + 1, ti + 1, caps,
                                   ("name", stem_of(toks[ti])))
                return None
            if kind in ("slot", "known"):
                for L in range(1, 5):
                    if ti + L > n:
                        break
                    span = toks[ti:ti + L]
                    if any(not t.isalpha() for t in span):
                        continue
                    if L > 1 and any(is_det(t) for t in span):
                        continue
                    r = rec(ei + 1, ti + L,
                            caps + [(e[1], span, poss)], poss)
                    if r is not None:
                        return r
                return None
            if kind in ("slotposs", "knownposs"):
                if ti < n and toks[ti].endswith("'s"):
                    stem = stem_of(toks[ti])
                    return rec(ei + 1, ti + 1,
                               caps + [(e[1], [stem], None)], poss)
                return None
            if kind == "wild":
                for L in range(1, 4):
                    if ti + L > n:
                        break
                    span = toks[ti:ti + L]
                    if not span[0][:1].isupper():
                        break
                    r = rec(ei + 1, ti + L,
                            caps + [("wild", span, None)], poss)
                    if r is not None:
                        return r
                return None
            return None

        return rec(0, 0, [], None)

    # -- extraction -----------------------------------------------------------

    def extract(self, passage, full=False):
        """Returns a FactStore for the passage."""
        store = FactStore()
        last_person = None
        for pos, sent in enumerate(split_sentences(passage)):
            toks = tokenize(sent)
            if not toks:
                continue
            for frame in self._qa_frames("stmt", full):
                caps = self._match(frame, toks, full)
                if caps is None:
                    continue
                got = {}
                for role, span, poss in caps:
                    if role == "wild":
                        if len(span) == 1 and span[0][:1].isupper():
                            last_person = span[0].lower()
                        continue
                    key, disp = store.normalise_entity(
                        span, poss, last_person)
                    got[role] = (key, disp)
                    if len(span) == 1 and span[0][:1].isupper():
                        last_person = span[0].lower()
                if "S" in got and "O" in got:
                    store.add(got["S"], frame.relation, got["O"],
                              sent, pos)
                break  # one frame per sentence
        return store

    # -- question parsing ------------------------------------------------------

    def _entity_mentions(self, toks, store):
        """Yield (start, end, key) for known entities mentioned in toks."""
        lems = [t.lower() for t in toks]
        out = []
        for key, disp in store.entities.items():
            dtoks = [t.lower() for t in tokenize(disp)]
            for i in range(len(toks) - len(dtoks) + 1):
                if lems[i:i + len(dtoks)] == dtoks:
                    out.append((i, i + len(dtoks), key))
            # possessive-stem mention of a person ("Carl's" -> carl)
            if " " not in key and "'" not in key:
                for i, t in enumerate(toks):
                    if stem_of(t) == key and t.endswith("'s"):
                        out.append((i, i + 1, key))
        out.sort(key=lambda m: (-(m[1] - m[0]), m[0]))
        return out

    def _match_question(self, toks, store, full=False):
        """Try the learned question frames.  Returns
        (frame, entity_key) or None."""
        mentions = self._entity_mentions(toks, store)
        tried = set()
        for (a, b, key) in mentions:
            if (a, b) in tried:
                continue
            tried.add((a, b))
            for frame in self._qa_frames("ask", full):
                els = frame.elements
                kpos = [j for j, e in enumerate(els)
                        if e[0] in ("known", "knownposs")]
                if len(kpos) != 1:
                    continue
                k = kpos[0]
                if len(els) - 1 != len(toks) - (b - a):
                    continue
                ok = True
                ti = 0
                for j, e in enumerate(els):
                    if j == k:
                        if ti != a:
                            ok = False
                            break
                        if e[0] == "knownposs":
                            if not (b - a == 1 and toks[a].endswith("'s")
                                    and stem_of(toks[a]) == key):
                                ok = False
                                break
                        ti = b
                        continue
                    if ti >= len(toks) or (a <= ti < b):
                        ok = False
                        break
                    if e[0] == "lit":
                        if self.ablate_norm and not full:
                            have, want = toks[ti].lower(), e[2]
                        else:
                            have, want = lem(toks[ti]), e[1]
                        if have != want:
                            ok = False
                            break
                    elif e[0] == "det":
                        if not is_det(toks[ti]) and \
                                not toks[ti].endswith("'s"):
                            ok = False
                            break
                    else:
                        ok = False
                        break
                    ti += 1
                if ok and ti == len(toks):
                    return frame, key
        return None

    def _resolve_possessive(self, toks, store, full=False):
        """Replace an "X's <relation-noun>" expression with the entity it
        refers to.  Returns (new_toks, provenance_fact) or (None, None)."""
        for i in range(len(toks) - 1):
            if not toks[i].endswith("'s"):
                continue
            noun = self._lem_tok(toks[i + 1], full)
            rel = self.relation_nouns.get(noun)
            if rel is None:
                continue
            possessor = stem_of(toks[i])
            fact = store.lookup(possessor, rel, "S")
            if fact is None:
                continue
            disp = store.entities[fact["o"]]
            new = toks[:i] + tokenize(disp) + toks[i + 2:]
            return new, fact
        return None, None

    # -- chaining ---------------------------------------------------------------

    def _reduce(self, seq, target):
        """Can the relation sequence reduce to `target` under the learned
        adjacent-pair composition rules?"""
        seq = list(seq)
        seen = set()
        while len(seq) > 1:
            state = tuple(seq)
            if state in seen:
                return False
            seen.add(state)
            for i in range(len(seq) - 1):
                r = self.rules.get((seq[i], seq[i + 1]))
                if r is not None:
                    seq = seq[:i] + [r] + seq[i + 2:]
                    break
            else:
                return False
        return seq == [target]

    def _find_path(self, store, start_key, relation, wh):
        """Search fact paths from start_key.  Returns (answer_fact,
        path_facts) or None."""
        edges = store.newest_edges()
        adj = defaultdict(list)
        for f in edges:
            adj[f["s"]].append(f)
        if wh == "where":
            targets = self.location_relations
        else:
            targets = {relation}
        best = None  # (depth, end_pos, end_fact, path)
        # DFS over paths up to length 3
        stack = [(start_key, [])]
        while stack:
            node, path = stack.pop()
            if path:
                seq = [f["r"] for f in path]
                for tgt in targets:
                    if self._reduce(seq, tgt):
                        depth = len(path)
                        cand = (depth, path[-1]["pos"], path[-1], path)
                        if best is None:
                            best = cand
                        else:
                            if wh == "where":
                                # outermost location: deepest, then newest
                                if (depth, cand[1]) > (best[0], best[1]):
                                    best = cand
                            else:
                                if depth < best[0]:
                                    best = cand
                        break
            if len(path) >= 3:
                continue
            for f in adj.get(node, []):
                if any(f is p for p in path):
                    continue
                stack.append((f["o"], path + [f]))
        if best is None:
            return None
        return best[2], best[3]

    # -- main QA ------------------------------------------------------------------

    def answer(self, passage, question):
        """Returns dict(answer, display, provenance, inferred) --
        answer None means abstain."""
        store = self.extract(passage)
        toks = tokenize(question)
        prov_extra = []
        m = self._match_question(toks, store)
        if m is None and not self.ablate_chain:
            new_toks, fact = self._resolve_possessive(toks, store)
            if new_toks is not None:
                prov_extra = [fact]
                m = self._match_question(new_toks, store)
        if m is None:
            return {"answer": None, "provenance": [], "inferred": False}
        frame, key = m
        rel = frame.relation
        if frame.answer_role == "O":
            # entity is the subject; answer is an object
            if not self.ablate_chain:
                found = self._find_path(store, key, rel, frame.wh)
                if found is not None:
                    end_fact, path = found
                    return {"answer": end_fact["o"],
                            "provenance": prov_extra + path,
                            "inferred": len(path) > 1}
            fact = store.lookup(key, rel, "S")
            if fact is not None:
                return {"answer": fact["o"],
                        "provenance": prov_extra + [fact],
                        "inferred": False}
            return {"answer": None, "provenance": [], "inferred": False}
        else:
            # entity is the object; answer is a subject (direct only)
            fact = store.lookup(key, rel, "O")
            if fact is not None:
                return {"answer": fact["s"],
                        "provenance": prov_extra + [fact],
                        "inferred": False}
            return {"answer": None, "provenance": [], "inferred": False}

    # -- chain teaching -----------------------------------------------------------

    def _learn_chain(self, lines):
        facts_text, ask, answer = [], None, None
        for ln in lines:
            if ln.startswith("facts:"):
                facts_text.append(ln[len("facts:"):].strip())
            elif ln.startswith("ask:"):
                ask = ln[len("ask:"):].strip()
            elif ln.startswith("answer:"):
                answer = ln[len("answer:"):].strip().lower()
        if not facts_text or ask is None or answer is None:
            return
        store = self.extract(" ".join(facts_text), full=True)
        toks = tokenize(ask)
        m = self._match_question(toks, store, full=True)
        prov = []
        if m is None:
            new_toks, fact = self._resolve_possessive(toks, store, full=True)
            if new_toks is not None:
                prov = [fact]
                m = self._match_question(new_toks, store, full=True)
        if m is None:
            self.chain_log.append(f"CHAIN not parsed: {ask}")
            return
        frame, key = m
        # find the answer entity key
        ans_key = None
        for k, disp in store.entities.items():
            if disp.lower() == answer or k == answer:
                ans_key = k
                break
        if ans_key is None or frame.answer_role != "O":
            self.chain_log.append(f"CHAIN no path target: {ask}")
            return
        # BFS for a path key -> ans_key over this example's facts
        edges = store.newest_edges()
        adj = defaultdict(list)
        for f in edges:
            adj[f["s"]].append(f)
        found_path = None
        stack = [(key, [])]
        while stack:
            node, path = stack.pop()
            if node == ans_key and path:
                if found_path is None or len(path) < len(found_path):
                    found_path = path
            if len(path) >= 3:
                continue
            for f in adj.get(node, []):
                if any(f is p for p in path):
                    continue
                stack.append((f["o"], path + [f]))
        if found_path is None:
            self.chain_log.append(f"CHAIN no path: {ask}")
            return
        if frame.wh == "where":
            target = found_path[-1]["r"]
            # only a BARE where frame ("Where is the X?") certifies the
            # final relation as a location relation (cf. _learn_group)
            content = [e[1] for e in frame.elements if e[0] == "lit"]
            if set(content) <= {"where", "be"}:
                self.location_relations.add(target)
        else:
            target = frame.relation
        seq = [f["r"] for f in found_path]
        for i in range(len(seq) - 1):
            self.rules[(seq[i], seq[i + 1])] = target
        self.chain_log.append(
            f"CHAIN ok: {ask} -> {answer} via {[f['r'] for f in found_path]}")


# ---------------------------------------------------------------------------
# fact store
# ---------------------------------------------------------------------------

class FactStore:
    def __init__(self):
        self.facts = []
        self.entities = {}       # key -> display
        self._head_index = {}    # head noun -> possessive key (unique owner)

    def normalise_entity(self, span, poss, last_person):
        """Map a captured span to (key, display), resolving possessives."""
        toks = [t for t in span]
        owner = None
        if poss is not None:
            if poss[0] == "pron":
                owner = last_person
            elif poss[0] == "name":
                owner = poss[1]
        # span may itself start with a possessive pronoun ("her bag"
        # captured whole if no DET element preceded it)
        if toks and toks[0].lower() in PRON_POSS:
            owner = last_person
            toks = toks[1:]
        if toks and toks[0].endswith("'s"):
            owner = stem_of(toks[0])
            toks = toks[1:]
        if toks and toks[0].lower() in DETS:
            toks = toks[1:]
        if not toks:
            toks = list(span)
        text = " ".join(toks)
        head = toks[-1].lower()
        if owner:
            key = f"{owner}'s {head}"
            disp = f"{owner.capitalize()}'s {text}"
            self._head_index[head] = key
        elif len(toks) == 1 and toks[0][:1].isupper():
            key = toks[0].lower()
            disp = toks[0]
        else:
            key = text.lower()
            disp = text
            # unify a bare mention with a unique owned entity of this head
            if head in self._head_index and " " not in key:
                key = self._head_index[head]
                disp = self.entities.get(key, disp)
        self.entities.setdefault(key, disp)
        return key, self.entities[key]

    def add(self, s, r, o, sent, pos):
        self.facts.append({"s": s[0], "r": r, "o": o[0],
                           "s_disp": s[1], "o_disp": o[1],
                           "sent": sent, "pos": pos})

    def lookup(self, key, relation, role):
        """Newest fact with subject/object `key` in the given role."""
        best = None
        for f in self.facts:
            if f["r"] != relation:
                continue
            if role == "S" and f["s"] == key:
                if best is None or f["pos"] >= best["pos"]:
                    best = f
            if role == "O" and f["o"] == key:
                if best is None or f["pos"] >= best["pos"]:
                    best = f
        return best

    def newest_edges(self):
        """One edge per (subject, relation): the newest statement."""
        best = {}
        for f in self.facts:
            k = (f["s"], f["r"])
            if k not in best or f["pos"] >= best[k]["pos"]:
                best[k] = f
        return list(best.values())
