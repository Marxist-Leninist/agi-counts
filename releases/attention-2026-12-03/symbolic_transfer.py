#!/usr/bin/env python3
"""Exact two-stage compositional test; Python 3.11+ standard library.

This controlled fixture compares a rigid grammar parser with a two-template
symbolic parser. Neither learns or sees a hidden answer when parsing.
The latent interpreter generates ground truth from structured input separately.
"""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import re

ALPHABET = "abcd"
CANONICAL = re.compile(
    r"A\[([abcd]),([abcd]),([abcd]),([abcd])\]; "
    r"B\[SHIFT \+([0-3])\]; QUERY\[B\(A\(([abcd])\)\)\]"
)
PARAPHRASE = re.compile(
    r"First replace a, b, c, and d respectively by ([abcd]), ([abcd]), ([abcd]), and ([abcd])\. "
    r"Then move forward ([0-3]) places around the ring a, b, c, d, wrapping after d\. "
    r"You start at ([abcd])\. Where do you end up\?"
)


def latent_interpreter(permutation, shift, query):
    """Structured-data oracle. Never called by either parser."""
    return ALPHABET[(permutation[query] + shift) % len(ALPHABET)]


def prompt_pair(permutation, shift, query):
    a, b, c, d = (ALPHABET[i] for i in permutation)
    x = ALPHABET[query]
    return (
        f"A[{a},{b},{c},{d}]; B[SHIFT +{shift}]; QUERY[B(A({x}))]",
        f"First replace a, b, c, and d respectively by {a}, {b}, {c}, and {d}. "
        f"Then move forward {shift} places around the ring a, b, c, d, wrapping after d. "
        f"You start at {x}. Where do you end up?",
    )


def execute_from_text(prompt, grammars):
    """Parse and execute the given text; no structured case or label is passed."""
    for grammar in grammars:
        match = grammar.fullmatch(prompt)
        if match is None:
            continue
        a, b, c, d, shift, query = match.groups()
        substitutions = dict(zip(ALPHABET, (a, b, c, d)))
        if len(set(substitutions.values())) != len(ALPHABET):
            return None
        value = substitutions[query]
        ring = ALPHABET + ALPHABET
        return ring[ring.index(value) + int(shift)]
    return None


def grade(cases, grammar, prompt_index):
    predictions = [execute_from_text(row[prompt_index], grammar) for row in cases]
    parsed = sum(result is not None for result in predictions)
    exact = sum(result == row[2] for result, row in zip(predictions, cases))
    return {
        "n": len(cases),
        "parsed": parsed,
        "parse_failures": len(cases) - parsed,
        "exact": exact,
        "wrong_among_parsed": parsed - exact,
        "exact_rate_all": exact / len(cases),
        "exact_rate_given_parsed": exact / parsed if parsed else None,
    }


def run():
    cases = []
    changed_by_next_shift = 0
    changed_by_reversed_order = 0
    for p in permutations(range(len(ALPHABET))):
        for shift in range(len(ALPHABET)):
            for query in range(len(ALPHABET)):
                expected = latent_interpreter(p, shift, query)
                rotated_input = (query + shift) % len(ALPHABET)
                changed_by_reversed_order += expected != ALPHABET[p[rotated_input]]
                changed_by_next_shift += expected != latent_interpreter(
                    p, (shift + 1) % len(ALPHABET), query
                )
                cases.append((*prompt_pair(p, shift, query), expected))
    assert len(cases) == 384
    assert len({c[0] for c in cases}) == len({c[1] for c in cases}) == 384
    assert len({c[i] for c in cases for i in (0, 1)}) == 768
    assert Counter(c[2] for c in cases) == dict.fromkeys(ALPHABET, 96)
    assert changed_by_next_shift == 384
    assert changed_by_reversed_order == 192
    assert execute_from_text("A[a,a,a,a]; B[SHIFT +1]; QUERY[B(A(a))]", (CANONICAL,)) is None
    report = {
        "protocol": "24 permutations × 4 cyclic shifts × 4 queries; no fitting or random draws",
        "scope": "Exhaustive on a four-symbol fixture; not learned reasoning or free-form semantic understanding.",
        "structured_oracle": {
            "source_of_labels": True,
            "scored_as_competing_solver": False,
            "n": 384,
            "label_counts": dict(sorted(Counter(c[2] for c in cases).items())),
        },
        "counterfactuals": {
            "changed_by_incrementing_shift_mod_4": changed_by_next_shift,
            "changed_by_reversing_operation_order": changed_by_reversed_order,
        },
        "solvers": {
            "rigid_symbolic_parser": {
                "canonical": grade(cases, (CANONICAL,), 0),
                "paraphrase": grade(cases, (CANONICAL,), 1),
            },
            "two_template_symbolic_parser": {
                "canonical": grade(cases, (CANONICAL, PARAPHRASE), 0),
                "paraphrase": grade(cases, (CANONICAL, PARAPHRASE), 1),
            },
        },
        "fixtures_sha256": sha256(json.dumps(cases, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest(),
    }
    assert report["solvers"]["rigid_symbolic_parser"]["canonical"]["exact"] == 384
    assert report["solvers"]["rigid_symbolic_parser"]["paraphrase"]["parsed"] == 0
    assert all(
        v["exact"] == 384 and v["parsed"] == 384
        for v in report["solvers"]["two_template_symbolic_parser"].values()
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="optional path for the deterministic JSON receipt")
    args = parser.parse_args()
    result = json.dumps(run(), indent=2, ensure_ascii=False) + "\n"
    if args.out is None:
        print(result, end="")
    else:
        args.out.write_text(result, encoding="utf-8")
