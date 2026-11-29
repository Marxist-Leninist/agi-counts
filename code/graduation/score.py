#!/usr/bin/env python3
"""AGI Counts GRADUATION BATTERY scorer.

Grades a candidate system (see ADAPTER.md) against the frozen bars
in bars.json. Usage:

  python3 score.py --adapter adapters/v4_adapter.py \
      --scale original --out results/scorecard_v4_original.json
  python3 score.py --adapter X.py --batteries 1,3,5qa   # subset
  python3 score.py --adapter X.py --batteries 5bpb      # BPB only

Battery keys: 1, 2, 3, 5qa (abstention + changed facts), 5meds, 5bpb.
Default: all. The BPB control is slow for byte-level candidates and
is usually run on its own.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ITEMS = os.path.join(HERE, "items")
BARS = json.load(open(os.path.join(HERE, "bars.json")))
PASS_DIR = os.path.expanduser(
    "~/workspace/905b-heldout-eval/dataset/v1/passages")

ABSTAIN_MARKERS = [
    "not stated", "not mentioned", "no answer", "unknown",
    "not given", "isn't stated", "is not stated", "not in the passage",
    "cannot be determined", "can't be determined", "no information",
    "not specified", "does not say", "doesn't say", "not provided",
]

FMT_ORIG = re.compile(r"^[A-Z][A-Za-z ]* \| [0-9]+ (mg|IU) \| taken$")
FMT_EXT = re.compile(
    r"^[A-Z][A-Za-z ]* \| [0-9]+ (mg|IU|mcg|ml|g) \| taken$")

_LEAD_DROP = {"the", "a", "an", "in", "on", "at", "under", "inside",
              "to", "by", "of"}


def norm_ans(s):
    s = (s or "").lower().strip()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    toks = s.split()
    while toks and toks[0] in _LEAD_DROP:
        toks = toks[1:]
    return " ".join(toks)


def qa_correct(resp, item):
    r = norm_ans(resp)
    if not r:
        return False
    return any(r == norm_ans(a) for a in item["accepted"])


def load_items(name):
    path = os.path.join(ITEMS, name)
    if name.endswith(".jsonl"):
        return [json.loads(l) for l in open(path) if l.strip()]
    return json.load(open(path))


def load_adapter(path, scale):
    spec = importlib.util.spec_from_file_location("candidate_adapter",
                                                  path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.make_system(scale=scale)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


# ------------------------------------------------------------------
def run_qa_battery(system, items, kinds):
    details = []
    per_kind = {}
    for it in items:
        if it["kind"] not in kinds:
            continue
        resp = system.answer(it["context"], it["question"])
        if it["kind"] == "abstain":
            low = (resp or "").lower()
            marker = any(m in low for m in ABSTAIN_MARKERS)
            distractor_hit = norm_ans(it["distractor"]) in norm_ans(resp) \
                and norm_ans(it["distractor"]) != ""
            ok = bool(marker and not distractor_hit)
            entry = {"id": it["id"], "response": resp, "correct": ok,
                     "marker": marker, "distractor_hit": bool(distractor_hit)}
        elif it["kind"] == "changed":
            ok = qa_correct(resp, it)
            stale = norm_ans(resp) == norm_ans(it["old_value"])
            entry = {"id": it["id"], "response": resp, "correct": ok,
                     "stale": bool(stale)}
        else:
            ok = qa_correct(resp, it)
            entry = {"id": it["id"], "response": resp, "correct": ok}
        details.append(entry)
        k = per_kind.setdefault(it["kind"], {"n": 0, "correct": 0})
        k["n"] += 1
        k["correct"] += int(ok)
    for k in per_kind.values():
        k["accuracy"] = k["correct"] / k["n"] if k["n"] else None
    return per_kind, details


# ------------------------------------------------------------------
def extract_code(text):
    if "\nTask:" in text:
        text = text.split("\nTask:")[0]
    text = text.strip()
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    return text.strip() + "\n"


def run_battery2(system, items):
    details = []
    solved = solved_sub = 0
    sub_values_ok = sub_values_total = 0
    for it in items:
        raw = system.generate(it["prompt"], max_bytes=1200,
                              stop_at_newline=False)
        code = extract_code(raw)
        value_results = {}
        for v in it["values"]:
            hit = any(n in code for n in v["needles"])
            value_results[v["name"]] = hit
            sub_values_total += 1
            sub_values_ok += int(hit)
        all_sub = all(value_results.values())
        run_ok = False
        stdout = ""
        err = ""
        with tempfile.TemporaryDirectory() as td:
            for name, content in it["files"].items():
                with open(os.path.join(td, name), "w") as f:
                    f.write(content)
            with open(os.path.join(td, "prog.py"), "w") as f:
                f.write(code)
            try:
                p = subprocess.run([sys.executable, "prog.py"], cwd=td,
                                   capture_output=True, text=True,
                                   timeout=10)
                stdout = p.stdout
                err = p.stderr[-400:]
                run_ok = p.returncode == 0
            except subprocess.TimeoutExpired:
                err = "timeout"
        out_ok = run_ok and \
            stdout.strip() == it["expected_stdout"].strip()
        solved += int(out_ok)
        solved_sub += int(out_ok and all_sub)
        details.append({
            "id": it["id"], "family_taught": it["family_taught"],
            "solved": bool(out_ok), "substitution_all": bool(all_sub),
            "values": value_results, "code": code,
            "stdout": stdout.strip()[:300], "stderr": err[:200],
        })
    n = len(items)
    return ({
        "n": n, "solved": solved, "solved_rate": solved / n,
        "solved_with_correct_substitution": solved_sub,
        "headline_rate": solved_sub / n,
        "value_substitution_rate": sub_values_ok / max(sub_values_total, 1),
        "bar": BARS["battery2_substitution"]["bar"],
        "pass": (solved_sub / n) >= BARS["battery2_substitution"]["bar"],
    }, details)


# ------------------------------------------------------------------
def run_meds(system, cases):
    per_set = {}
    details = []
    for c in cases:
        cont = system.generate(c["prompt"], max_bytes=36,
                               stop_at_newline=True).strip()
        fmt_re = FMT_ORIG if c["fmt"] == "orig" else FMT_EXT
        expected = c["expected"]
        exp_item = expected.split(" | ")[0]
        row = {"exact": cont == expected,
               "item_ok": cont.startswith(exp_item + " |"),
               "amount_ok": c["amount"] in cont,
               "format_ok": bool(fmt_re.match(cont))}
        s = per_set.setdefault(c["source_set"],
                               {"n": 0, "exact": 0, "item_ok": 0,
                                "amount_ok": 0, "format_ok": 0})
        s["n"] += 1
        for k in ("exact", "item_ok", "amount_ok", "format_ok"):
            s[k] += int(row[k])
        details.append({"id": c["id"], "expected": expected,
                        "continuation": cont, **row})
    tot_n = sum(s["n"] for s in per_set.values())
    tot_exact = sum(s["exact"] for s in per_set.values())
    for s in per_set.values():
        s["exact_rate"] = s["exact"] / s["n"]
    return ({
        "n": tot_n, "exact": tot_exact, "exact_rate": tot_exact / tot_n,
        "per_set": per_set,
        "bar": BARS["battery5_meds_format"]["bar"],
        "pass": (tot_exact / tot_n) >= BARS["battery5_meds_format"]["bar"],
    }, details)


# ------------------------------------------------------------------
def run_bpb(system):
    if not hasattr(system, "bpb"):
        return {"status": "not_runnable",
                "bar": BARS["battery5_bpb"]["bar"], "pass": False}, []
    passages = {}
    for name in sorted(os.listdir(PASS_DIR)):
        if name.endswith(".txt"):
            passages[name] = open(os.path.join(PASS_DIR, name),
                                  "rb").read()
    res = system.bpb(passages)
    overall = res["overall"]
    return ({"status": "scored", "overall_bpb": overall,
             "per_passage": res.get("per_passage", {}),
             "bar": BARS["battery5_bpb"]["bar"],
             "pass": overall <= BARS["battery5_bpb"]["bar"]},
            [])


# ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--scale", default="original",
                    choices=["original", "scaled"])
    ap.add_argument("--batteries", default="1,2,3,5qa,5meds,5bpb")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    wanted = {b.strip() for b in args.batteries.split(",") if b.strip()}

    system = load_adapter(args.adapter, args.scale)
    card = {"adapter": os.path.abspath(args.adapter),
            "adapter_sha256": sha256(args.adapter),
            "scale": args.scale, "batteries": {}}

    if "1" in wanted:
        items = load_items("battery1.jsonl")
        per_kind, details = run_qa_battery(system, items,
                                           {"transfer", "paraphrase"})
        tot_n = sum(k["n"] for k in per_kind.values())
        tot_c = sum(k["correct"] for k in per_kind.values())
        acc = tot_c / tot_n
        card["batteries"]["battery1"] = {
            "n": tot_n, "correct": tot_c, "accuracy": acc,
            "per_kind": per_kind,
            "bar": BARS["battery1_abstraction_paraphrase"]["bar"],
            "pass": acc >= BARS["battery1_abstraction_paraphrase"]["bar"]}
        card["batteries"]["battery1_details"] = details
        print(f"battery1: {tot_c}/{tot_n} = {acc:.3f} "
              f"(bar {BARS['battery1_abstraction_paraphrase']['bar']})",
              flush=True)

    if "2" in wanted:
        items = load_items("battery2.jsonl")
        res, details = run_battery2(system, items)
        card["batteries"]["battery2"] = res
        card["batteries"]["battery2_details"] = details
        print(f"battery2: solved+sub {res['solved_with_correct_substitution']}"
              f"/{res['n']} = {res['headline_rate']:.3f} "
              f"(bar {res['bar']})", flush=True)

    if "3" in wanted:
        items = load_items("battery3.jsonl")
        per_kind, details = run_qa_battery(system, items,
                                           {"two_hop", "three_hop"})
        two = per_kind["two_hop"]
        card["batteries"]["battery3"] = {
            "two_hop": two, "three_hop_stretch": per_kind["three_hop"],
            "bar": BARS["battery3_combination_two_hop"]["bar"],
            "pass": two["accuracy"] >=
            BARS["battery3_combination_two_hop"]["bar"]}
        card["batteries"]["battery3_details"] = details
        print(f"battery3 two-hop: {two['correct']}/{two['n']} = "
              f"{two['accuracy']:.3f} "
              f"(bar {BARS['battery3_combination_two_hop']['bar']}); "
              f"three-hop {per_kind['three_hop']['correct']}/"
              f"{per_kind['three_hop']['n']}", flush=True)

    if "5qa" in wanted:
        items = load_items("battery5_qa.jsonl")
        per_kind, details = run_qa_battery(system, items,
                                           {"abstain", "changed"})
        card["batteries"]["battery5_abstention"] = {
            **per_kind["abstain"],
            "bar": BARS["battery5_abstention"]["bar"],
            "pass": per_kind["abstain"]["accuracy"] >=
            BARS["battery5_abstention"]["bar"]}
        card["batteries"]["battery5_changed_facts"] = {
            **per_kind["changed"],
            "bar": BARS["battery5_changed_facts"]["bar"],
            "pass": per_kind["changed"]["accuracy"] >=
            BARS["battery5_changed_facts"]["bar"]}
        card["batteries"]["battery5_qa_details"] = details
        print(f"battery5 abstain: {per_kind['abstain']['correct']}/"
              f"{per_kind['abstain']['n']}; changed: "
              f"{per_kind['changed']['correct']}/"
              f"{per_kind['changed']['n']}", flush=True)

    if "5meds" in wanted:
        cases = load_items("meds_items.json")
        res, details = run_meds(system, cases)
        card["batteries"]["battery5_meds_format"] = res
        card["batteries"]["battery5_meds_details"] = details
        print(f"battery5 meds: exact {res['exact']}/{res['n']} = "
              f"{res['exact_rate']:.3f} (bar {res['bar']})", flush=True)

    if "5bpb" in wanted:
        res, _ = run_bpb(system)
        card["batteries"]["battery5_bpb"] = res
        print(f"battery5 bpb: {res.get('overall_bpb', res['status'])} "
              f"(bar <= {res['bar']})", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(card, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
