"""The bounded action menu for Round 10, Format P4.

Every assistant turn is ONE structured line. Two shapes:

  action:  ACTION: VERB | A | B | C | D | E | F | G
  done:    <label> | <answer fields...> | DONE

Menu (modelled on a real agentic harness's workflows). Slots are
positional; unused slots carry shape-preserving pads ("none" in
alpha slots, "0" in amount slots):

  LIST_DIR    A=0        B=key being sought
  OPEN_FILE   A=file
  WRITE_FILE  A=file     B=label   D=numeric value / G=alpha value
                         (executor writes the line "B: <value>")
  EDIT_FILE   A=file     B=old     C=new
  RUN         A=script   (executor runs: python3 A)
  SEARCH      A=0        B=pattern (executor greps sandbox files)
  FETCH_VALUE A=file     B=key     (JSON object or 2-column CSV,
                                    chosen by content sniffing)
  LOG         A=logfile  B=item    D=dose  E=date  F=time
                         (executor appends "E | F | B | D | taken")
  CHECK       A=script   (executor runs: python3 A, PASS/FAIL)
  DONE        label line as above; label is the word that introduced
              the deciding RESULT payload (value / code / output /
              check / logged / wrote). For value/code/output the
              answer is the middle fields joined with " "; for
              check/logged/wrote the label is part of the answer.

The executor runs the action inside the task sandbox and returns the
text that becomes the next user turn ("RESULT: ..."). RESULT payload
lines use single-value lines ("value: X", "output: X") so later
fields can copy from them.
"""
import csv, io, json, os

import sandbox

ACTIONS = ["LIST_DIR", "OPEN_FILE", "WRITE_FILE", "EDIT_FILE", "RUN",
           "SEARCH", "FETCH_VALUE", "LOG", "CHECK"]

DONE_LABELS = {"value", "code", "output", "check", "logged", "wrote"}
TRANSPARENT_LABELS = {"value", "code", "output"}


def parse_action(line: str):
    """Parse one assistant line. Returns (name, slots dict) or
    (None, {}) if the line is not a well-formed action/done line.
    For DONE, slots = {"answer": <composed answer>}."""
    s = line.strip()
    if s.startswith("DONE:"):
        rest = s[len("DONE:"):].strip()
        rparts = [p.strip() for p in rest.split(" | ")]
        if len(rparts) >= 2 and rparts[0] in ("value", "code", "output", "check", "logged", "wrote"):
            lab = rparts[0]
            if lab == "check":
                return "DONE", {"answer": "check passed"}
            if lab == "logged":
                return "DONE", {"answer": "logged " + rparts[1]}
            if lab == "wrote":
                return "DONE", {"answer": "wrote " + " ".join(rparts[1:])}
            return "DONE", {"answer": rparts[1]}
        return "DONE", {"answer": rest}
    parts = [p.strip() for p in s.split(" | ")]
    if parts[0] == "DONE" and len(parts) >= 2:
        return "DONE", {"answer": " | ".join(parts[1:])}
    if len(parts) >= 3 and parts[-1] == "DONE" \
            and parts[0] in DONE_LABELS:
        label = parts[0]
        middle = " ".join(parts[1:-1])
        answer = middle if label in TRANSPARENT_LABELS \
            else (label + " " + middle).strip()
        return "DONE", {"answer": answer}
    if not s.startswith("ACTION:"):
        return None, {}
    body = s[len("ACTION:"):].strip()
    parts = [p.strip() for p in body.split(" | ")]
    name = parts[0].upper()
    if name not in ACTIONS:
        return None, {}
    vals = parts[1:] + [""] * (7 - len(parts[1:]))
    slots = dict(zip("ABCDEFG", vals[:7]))
    return name, slots


def _err(msg):
    return f"RESULT: error\n{msg}"


def _ok(payload=""):
    if payload:
        return "RESULT: ok\n" + payload
    return "RESULT: ok"


def _val(slots, key, pad):
    v = slots.get(key, "")
    return "" if v == pad else v


def execute(name, slots, workdir):
    """Execute one action in the sandbox. Returns the RESULT text for
    the next user turn. DONE is handled by the agent loop, not here."""
    if name == "LIST_DIR":
        names = sorted(os.listdir(workdir))
        return _ok("files: " + ", ".join(names) + "\nstatus: listed")

    if name == "OPEN_FILE":
        path = sandbox.safe_path(workdir, slots.get("A", ""))
        if path is None or not os.path.isfile(path):
            return _err("no such file")
        with open(path, encoding="utf-8", errors="replace") as f:
            return _ok(sandbox.truncate(f.read()) + "\nstatus: opened")

    if name == "WRITE_FILE":
        path = sandbox.safe_path(workdir, slots.get("A", ""))
        if path is None:
            return _err("bad path")
        label = _val(slots, "B", "none")
        value = _val(slots, "D", "0") or _val(slots, "G", "none")
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"{label}: {value}\n")
        return _ok(f"wrote {slots.get('A', '')}\nstatus: written")

    if name == "EDIT_FILE":
        path = sandbox.safe_path(workdir, slots.get("A", ""))
        if path is None or not os.path.isfile(path):
            return _err("no such file")
        old, new = slots.get("B", ""), slots.get("C", "")
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        if not old or old not in text:
            return _err("old text not found")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text.replace(old, new, 1))
        return _ok(f"edited {slots.get('A', '')}\nstatus: edited")

    if name in ("RUN", "CHECK"):
        script = slots.get("A", "")
        if sandbox.safe_path(workdir, script) is None:
            return _err("bad path")
        cmd = f"python3 {script}"
        bad = sandbox.denied(cmd)
        if bad is not None:
            return _err("command blocked by sandbox safety rules")
        code, out = sandbox.run_command(cmd, workdir)
        out = out.replace(workdir, ".")
        body = sandbox.truncate_tail(out)
        status = "passed" if code == 0 else "failed"
        if name == "CHECK":
            verdict = "check PASS" if code == 0 else "check FAIL"
            return f"RESULT: {verdict}\n{body}\nstatus: {status}" if body else \
                f"RESULT: {verdict}\nstatus: {status}"
        return f"RESULT: exit {code}\noutput: {body}\nstatus: {status}" if body else \
            f"RESULT: exit {code}\nstatus: {status}"

    if name == "SEARCH":
        pattern = slots.get("B", "")
        hits = []
        for fn in sorted(os.listdir(workdir)):
            fp = os.path.join(workdir, fn)
            if not os.path.isfile(fp):
                continue
            try:
                with open(fp, encoding="utf-8", errors="replace") as f:
                    if pattern and pattern in f.read():
                        hits.append(fn)
            except OSError:
                continue
        if hits:
            return _ok("matches: " + ", ".join(hits) + "\nstatus: found")
        return _ok("matches: none\nstatus: found")

    if name == "FETCH_VALUE":
        path = sandbox.safe_path(workdir, slots.get("A", ""))
        key = slots.get("B", "")
        if path is None or not os.path.isfile(path):
            return _err("no such file")
        with open(path, encoding="utf-8", errors="replace") as f:
            raw = f.read()
        value = None
        if raw.lstrip().startswith("{"):
            try:
                data = json.loads(raw)
                if isinstance(data, dict):
                    if key in data:
                        value = str(data[key])
                    else:
                        for k2, v2 in data.items():
                            if k2.lower() == key.lower():
                                value = str(v2)
                                break
            except json.JSONDecodeError:
                return _err("bad json")
        else:
            rows = [r for r in csv.reader(io.StringIO(raw)) if len(r) >= 2]
            for row in rows:
                if row[0].strip() == key:
                    value = row[1].strip()
                    break
            if value is None:
                for row in rows:
                    if row[0].strip().lower() == key.lower():
                        value = row[1].strip()
                        break
        if value is None:
            return _err("key not found")
        return _ok(f"value: {value}\nstatus: fetched")

    if name == "LOG":
        path = sandbox.safe_path(workdir, slots.get("A", ""))
        if path is None:
            return _err("bad path")
        line = (f"{slots.get('E', '')} | {slots.get('F', '')} | "
                f"{slots.get('B', '')} | {slots.get('D', '')} | taken")
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        return _ok("logged\nstatus: logged")

    return _err("unknown action")
