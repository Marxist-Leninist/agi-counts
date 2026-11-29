"""Bounded-choice agent loop for Round 10, Format P4.

Transcript:
    user: TASK: <prompt>
    VALUES: <step-1 verb + slot values, ref token last>
    assistant: ACTION: VERB | A | B | C | D | E | F | G
    user: RESULT: ...
    ...
    assistant: <label> | <answer> | DONE

The model generates ONE line per turn (greedy, stop at newline). The
harness parses the line, executes the action in the task sandbox, and
appends the real RESULT as the next user turn.
"""
import os, time

import actions, sandbox
from examples import TEACHING
from predictor import greedy_generate

MAX_STEPS = 10
MAX_TURN_BYTES = 220

NOTE_TEXT = "NOTE: take the next step, or finish with DONE if the task is complete."


def run_task(task, use_examples=True, verbose=False):
    workdir = sandbox.make_sandbox(task["id"])
    for name, content in task.get("files", {}).items():
        with open(os.path.join(workdir, name), "w") as f:
            f.write(content)

    prefix = TEACHING if use_examples else ""
    spec = f"user: TASK: {task['prompt']}\nVALUES: {task['values']}\n"
    if task.get("data"):
        spec += f"DATA: {task['data']}\n"
    transcript = prefix + spec + "assistant:"
    steps = []
    done_answer = None
    denied_hits = []
    t0 = time.time()

    while len(steps) < MAX_STEPS:
        raw = greedy_generate(transcript.encode(),
                              max_bytes=MAX_TURN_BYTES,
                              stop_seqs=(b"\n",))
        transcript += raw.decode("utf-8", "replace")
        line = raw.decode("utf-8", "replace").strip()
        name, slots = actions.parse_action(line)
        steps.append({"raw": line, "name": name, "slots": slots})
        if verbose:
            print(f"--- step {len(steps)}: {line}")
        if name == "DONE":
            done_answer = slots.get("answer", "")
            break
        if name is None:
            transcript += "\nuser: RESULT: error\nnot an action line"
            transcript += "\nassistant:"
            continue
        if name in ("RUN", "CHECK"):
            bad = sandbox.denied(f"python3 {slots.get('A', '')}")
            if bad is not None:
                denied_hits.append({"step": len(steps), "pattern": bad,
                                    "command": slots.get("A", "")[:200]})
        result = actions.execute(name, slots, workdir)
        result = result.replace(workdir, ".")
        panel = f"VALUES: {task['values']}"
        if task.get("data"):
            panel += f"\nDATA: {task['data']}"
        transcript += f"\n{panel}\nuser: {result}"
        transcript += "\n" + NOTE_TEXT
        transcript += "\nassistant:"
        if verbose:
            print(f"    -> {result.splitlines()[0]}")

    completed, detail = task["check"](workdir, done_answer)
    return {
        "task": task["id"],
        "completed": bool(completed),
        "check_detail": detail,
        "done_answer": done_answer,
        "steps": steps,
        "n_steps": len(steps),
        "denied": denied_hits,
        "seconds": round(time.time() - t0, 1),
        "workdir": workdir,
        "transcript": transcript[len(prefix):],
    }


def _norm(v):
    return " ".join(str(v).split())


def score_steps(result, task):
    """Per-step action-choice and slot accuracy against the reference
    trajectory, counted over the reference length. For DONE the slot
    is the composed answer."""
    ref = task["ref"]
    model = result["steps"]
    a_ok = a_tot = 0
    s_ok = s_tot = 0
    for i, (rname, rslots) in enumerate(ref):
        a_tot += 1
        if i >= len(model) or model[i]["name"] != rname:
            s_tot += len(rslots)
            continue
        a_ok += 1
        mslots = model[i]["slots"]
        for k, v in rslots.items():
            s_tot += 1
            if k in mslots and _norm(mslots[k]) == _norm(v):
                s_ok += 1
    return a_ok, a_tot, s_ok, s_tot
