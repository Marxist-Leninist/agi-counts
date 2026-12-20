#!/usr/bin/env python3
"""Replay the measured ratio arithmetic with trusted Rattle proof inputs."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
here = Path(__file__).resolve().parent
out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=False)
compiler = Path(os.environ["RATTLE_BIN"]).resolve()
deps = Path(os.environ["RATTLE_CORE_DEPS"]).resolve()
checked = Path(os.environ["RATTLE_CHECKED_LOGIC"]).resolve()
source = Path(os.environ["RATTLE_LOGIC_SOURCE"]).resolve()
spec = importlib.util.spec_from_file_location("logic_tools", os.environ["RATTLE_LIFECYCLE_VERIFY"])
tools = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tools)
logic = tools.make_logic(source, out)
common = ["--crate-name", "timing", "--library-crates", "core", "--threads", "1",
          "--checked-logic", checked, "--interface", deps / "core.rti",
          "--codegen-interface", deps / "core.rtc", "--contracts", deps / "core.contracts", *logic]
proof = ["--antt", "Lib.antt=" + str(here / "Lib.antt")]
theorem, typing = out / "timing.theorem", out / "timing.typing"
original = (here / "timing.rt").read_bytes()
from bind import source
if source().encode() != original:
    raise RuntimeError('Rattle source differs from the saved timing rows')
steps = []

def run(name, args, reject=None):
    p = subprocess.run([compiler, *args], cwd=out, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, timeout=100)
    (out / (name + ".log")).write_bytes(p.stdout)
    message = p.stdout.decode(errors="replace")
    if reject:
        ok = p.returncode == 1 and f"{reject} = record" in message and "the goal does not follow" in message
    else:
        ok = p.returncode == 0
    print(name, "passed" if ok else "failed", p.returncode, flush=True)
    if not ok:
        raise SystemExit(message[:3000])
    steps.append(dict(step=name, exit=p.returncode, expected_rejection=reject))

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

inputs = [compiler, here/"bind.py", here.parent/"paired.json", here / "verify.py", deps / "core.rti", deps / "core.rtc", deps / "core.contracts",
          out / "logic.hashes", here / "timing.rt", here / "Lib.antt"]
hashes = {path.name: digest(path) for path in inputs}
logic_binding = tools.tree_fingerprint(checked)
run("theorem", ["theorem", *common, "--output", theorem, *proof, here / "timing.rt"])
run("typing", ["typing", *common, "--output", typing, theorem])
for fn, before, after in [
    ("overstate", b"12130 * result", b"12140 * result"),
    ("understate", b"12135 * result", b"12134 * result"),
]:
    if original.count(before) != 1:
        raise ValueError("Negative control does not identify a unique site")
    bad = out / (fn + ".rt")
    bad.write_bytes(original.replace(before, after))
    run(fn, ["theorem", *common, "--output", out / (fn + ".theorem"), *proof, bad], reject="measured_ratio")
if hashes != {path.name: digest(path) for path in inputs}:
    raise RuntimeError("Proof inputs changed")
if tools.tree_fingerprint(checked) != logic_binding:
    raise RuntimeError("Checked logic changed")
receipt = dict(checked_logic=logic_binding, scope="arithmetic of 13 recorded timing pairs, given core contracts", core_theorem=False,
               whole_decoder=False, timings_proved=False, steps=steps, inputs=hashes,
               outputs={p.name: digest(p) for p in (theorem, typing)})
(out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
