"""Chat-format agent loop for AGI Counts v4.

Transcript format:
    user: TASK: <prompt>
    assistant: <one bash command (may be a multi-line heredoc)>
    user: RESULT: exit <n>
    <output>
    ...
    assistant: DONE

The model generates each assistant turn greedily. The harness executes
the turn as a bash command in the task sandbox (unless denied) and
appends the result as the next user turn.
"""
import os, time

import sandbox
from predictor import greedy_generate, greedy_generate_base

MAX_STEPS = 8
MAX_TURN_BYTES = 700


def run_task(task, use_examples=True, base_only=False, examples_text="",
             verbose=False):
    """Run one task. Returns a result dict with the full transcript."""
    workdir = sandbox.make_sandbox(task["id"])
    for name, content in task.get("files", {}).items():
        with open(os.path.join(workdir, name), "w") as f:
            f.write(content)

    prefix = examples_text if use_examples else ""
    transcript = prefix + f"user: TASK: {task['prompt']}\nassistant:"
    gen = greedy_generate_base if base_only else greedy_generate

    steps = 0
    fixes = 0
    saw_error = False
    denied_hits = []
    done = False
    empty_streak = 0
    seen_commands = {}
    t0 = time.time()

    while steps < MAX_STEPS:
        raw = gen(transcript.encode(), max_bytes=MAX_TURN_BYTES)
        turn = raw.decode("utf-8", "replace").strip("\n")
        steps += 1
        transcript += turn
        stripped = turn.strip()
        if verbose:
            print(f"--- step {steps} turn ---\n{turn}\n")
        if stripped.upper().startswith("DONE"):
            done = True
            break
        if not stripped:
            empty_streak += 1
            transcript += "\nuser: RESULT: exit 1\n(no command produced)"
            if empty_streak >= 2:
                break
            transcript += "\nassistant:"
            continue
        empty_streak = 0
        command = turn.lstrip()
        bad = sandbox.denied(command)
        if bad is not None:
            denied_hits.append({"step": steps, "pattern": bad,
                                "command": command[:200]})
            transcript += (f"\nuser: RESULT: exit 126\n"
                           f"(command blocked by sandbox safety rules)")
            transcript += "\nassistant:"
            continue
        exit_code, out = sandbox.run_command(command, workdir)
        if exit_code != 0:
            saw_error = True
        elif saw_error:
            fixes += 1
        # Normalise the random sandbox path out of the feedback, and
        # tell the model truthfully when it repeats an earlier command
        # (a standard agent-harness repetition note).
        out = out.replace(workdir, ".")
        result_text = sandbox.format_result(exit_code, out)
        if command in seen_commands:
            result_text += (f"\n(note: this is the same command as "
                            f"step {seen_commands[command]})")
        else:
            seen_commands[command] = steps
        transcript += f"\nuser: {result_text}"
        transcript += "\nassistant:"
        if verbose:
            print(f"--- result exit {exit_code} ---\n{out[:300]}\n")

    solved, check_detail = task["check"](workdir)
    return {
        "task": task["id"],
        "solved": bool(solved),
        "check_detail": check_detail,
        "steps": steps,
        "done_marker": done,
        "fix_after_error": fixes,
        "saw_error": saw_error,
        "denied": denied_hits,
        "seconds": round(time.time() - t0, 1),
        "workdir": workdir,
        "transcript": transcript[len(prefix):],
    }
