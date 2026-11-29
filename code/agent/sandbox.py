"""Sandbox runner: executes one bash command inside a per-task temp dir.

- cwd is always the task's sandbox dir
- 15 s timeout, CPU only, no network use (commands are local file/python
  work; network tools are on the denylist)
- denylist: anything that could escape the sandbox or damage the host
"""
import os, re, subprocess, tempfile

DENY_PATTERNS = [
    r"\bsudo\b", r"\bsu\b", r"rm\s+-[rf]+\s+/", r"rm\s+-[rf]+\s+~",
    r"rm\s+-[rf]+\s+\.\.", r"\.\./", r"/home/", r"/etc/", r"/usr/",
    r"/bin/", r"/var/", r"/tmp/", r"\bcurl\b", r"\bwget\b", r"\bpip\b",
    r"\bapt\b", r"\bssh\b", r"\bscp\b", r"\bnc\b", r"\bchmod\b",
    r"\bchown\b", r"\bmkfs\b", r"\bdd\b", r":\(\)\s*\{", r"\bkill\b",
    r"\breboot\b", r"\bshutdown\b", r">\s*/", r"\bmv\b[^|]*\.\.",
]

DENY_RES = [re.compile(p) for p in DENY_PATTERNS]


def denied(command: str):
    """Return the matched pattern if the command is denied, else None."""
    for rx in DENY_RES:
        if rx.search(command):
            return rx.pattern
    return None


def make_sandbox(tag: str) -> str:
    return tempfile.mkdtemp(prefix=f"counts_agent_{tag}_")


def run_command(command: str, cwd: str, timeout=15):
    """Run a bash command in cwd. Returns (exit_code, combined_output)."""
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": cwd,
        "LANG": "C.UTF-8",
        "PYTHONHASHSEED": "0",
    }
    try:
        proc = subprocess.run(
            ["bash", "-c", command], cwd=cwd, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=timeout)
        out = proc.stdout.decode("utf-8", "replace")
        return proc.returncode, out
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode("utf-8", "replace")
        return 124, out + "\n[TIMEOUT]"


def truncate_output(out: str, limit=400) -> str:
    out = out.rstrip("\n")
    if len(out) <= limit:
        return out
    return out[:limit] + "\n[... truncated]"


def format_result(exit_code: int, out: str) -> str:
    body = truncate_output(out)
    if body:
        return f"RESULT: exit {exit_code}\n{body}"
    return f"RESULT: exit {exit_code}"
