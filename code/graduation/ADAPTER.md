# Graduation Battery — Candidate Adapter Interface

The scorer (`score.py`) grades any candidate system that exposes the
interface below. Rounds 16 and 17 outputs, the scaled models, and the
stock v4 baseline all plug in through this same interface.

## Loading

An adapter is a single Python file. The scorer loads it by path:

```
python3 score.py --adapter path/to/adapter.py --scale original \
    --out results/scorecard_<name>_<scale>.json
```

The file must define:

```python
def make_system(scale="original"):
    """Return a system object. `scale` is "original" or "scaled":
    the SAME battery items are administered either way, so a later
    pass can be attributed to mechanism rather than corpus size
    (scale-separation control). A system that exists at only one
    scale accepts the argument and ignores it."""
    ...
```

## System methods

```python
class System:
    def answer(self, context: str, question: str) -> str:
        """Batteries 1, 3 and the QA half of 5.
        `context` contains the ordinary teaching examples (fixed,
        frozen) followed by the test passage. Return the answer as a
        short string. For a question whose answer is not in the
        passage, return an abstention (e.g. "not stated") — see the
        abstention markers in score.py."""

    def generate(self, prompt: str, max_bytes: int = 512,
                 stop_at_newline: bool = False) -> str:
        """Free continuation of `prompt`.
        Battery 2 calls this with the teaching+task prompt
        (max_bytes=1200, stop_at_newline=False) and treats the
        continuation as the program text: it is cut at the next
        "\\nTask:" if present, stripped of markdown fences, saved as
        prog.py in a sandbox with the task's files, and run.
        The meds battery calls this with each frozen case prompt
        (max_bytes=36, stop_at_newline=True), exactly as Rounds 3/5
        administered it (greedy continuation, stop at newline)."""

    def bpb(self, passages: dict[str, bytes]) -> dict:
        """OPTIONAL. Battery 5 BPB control. Score each passage
        causally, byte by byte, under the 905B held-out protocol and
        return {"overall": float, "per_passage": {name: bpb}}.
        A system without this method records the BPB control as
        not_runnable, which fails the integrity battery for
        graduation purposes."""
```

## Scoring rules (summary; score.py is authoritative)

- QA answers are normalised (case, punctuation, leading articles and
  prepositions stripped) and compared against each item's accepted
  list.
- Abstention items are correct iff the response carries an
  abstention marker (see `ABSTAIN_MARKERS` in score.py) and does not
  contain the item's distractor value.
- Changed-fact items are correct iff the normalised response equals
  the newest value; answering with the old value is flagged `stale`.
- Battery 2: solved = program runs (10 s timeout) and stdout matches
  the expected stdout exactly (trailing whitespace ignored).
  Substitution-correct = for every critical value in the item, at
  least one of its needles appears in the generated code.
- Meds: exact / right-item / right-amount / valid-format, with the
  original Round 3 regex for the original 20 and the extended-units
  regex for the held-out sets, exactly as Rounds 3/5 scored them.
- No candidate may be tuned on the battery items. Development must
  use separate material; the battery is an acceptance test, not a
  training set.
