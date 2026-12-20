"""Artificial Analysis answer extraction / prompt formatting helpers.

Copied from /home/adam.durham/repos/exo-tap/bench/exo_eval.py (the Artificial
Analysis methodology implementation used by the exo quality eval):
  * MC / boxed / code-block extraction and math/code checks: lines 80-211 and 285-295
  * AA instruction strings and format_*_question formatters: lines 395-499

exo_eval.py cannot be imported here because it imports exo_tools (a cluster
client), so the pieces below are copied verbatim where possible.  Behaviour is
kept identical to exo_eval.py.  The only deviation is ``run_humaneval_test``:
the harness interpreter has no ``human_eval`` package, so the same official
check_correctness program construction (prompt + completion + test + check) is
run in a fresh Python subprocess with a hard timeout, a temporary working
directory, network access blocked, and process-group kill on timeout.
"""
from __future__ import annotations

import os
import random
import re
import signal
import subprocess
import sys
import tempfile

# ---------------------------------------------------------------------------
# Answer extraction (verbatim from exo_eval.py)
# ---------------------------------------------------------------------------

# MC answer extraction: 8 fallback regex patterns.
# All patterns are tried; the match at the latest text position wins
# (handles models that self-correct during reasoning).
_MC_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"(?i)[\*\_]{0,2}Answer[\*\_]{0,2}\s*:[\s\*\_]{0,2}\s*([A-Z])(?![a-zA-Z0-9])"
    ),
    re.compile(r"\\boxed\{[^}]*([A-Z])[^}]*\}"),
    re.compile(r"(?i)answer is ([a-zA-Z])"),
    re.compile(r"(?i)answer is \\\(([a-zA-Z])"),
    re.compile(r"([A-Z])\)\s*[^A-Z]*$"),
    re.compile(r"([A-Z])\s+is\s+the\s+correct\s+answer"),
    re.compile(r"([A-Z])\s*$"),
    re.compile(r"([A-Z])\s*\."),
]

# Code extraction: last ```python ... ``` block (AA regex)
_CODE_BLOCK_RE = re.compile(r"```(?:python|Python)?\s*\n(.*?)```", re.DOTALL)


def extract_mc_answer(text: str, valid_letters: str = "ABCD") -> str | None:
    """Extract MC answer. Last match by text position wins."""
    valid_set = set(valid_letters)
    best: tuple[int, str] | None = None
    for pattern in _MC_PATTERNS:
        for m in pattern.finditer(text):
            letter = m.group(1).upper()
            if letter in valid_set:
                pos = m.start()
                if best is None or pos >= best[0]:
                    best = (pos, letter)
    return best[1] if best else None


def extract_boxed_answer(text: str) -> str | None:
    r"""Extract content from the last \boxed{...}."""
    matches: list[str] = []
    idx = 0
    while True:
        pos = text.find("\\boxed{", idx)
        if pos < 0:
            break
        depth = 0
        i = pos + len("\\boxed{")
        start = i
        while i < len(text):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                if depth == 0:
                    matches.append(text[start:i])
                    break
                depth -= 1
            i += 1
        idx = i + 1 if i < len(text) else len(text)
    return matches[-1].strip() if matches else None


def extract_code_block(text: str, preserve_indent: bool = False) -> str | None:
    """Extract the last Python code block from markdown response.

    If preserve_indent is True, only strip trailing whitespace (keeps leading
    indentation intact — needed for HumanEval function-body completions).
    """
    matches = _CODE_BLOCK_RE.findall(text)
    if matches:
        raw = matches[-1]
        return raw.rstrip() if preserve_indent else raw.strip()
    # Fallback: try raw code after last ```
    lines = text.split("\n")
    backtick_lines = [i for i, line in enumerate(lines) if "```" in line]
    if len(backtick_lines) >= 2:
        return "\n".join(lines[backtick_lines[-2] + 1 : backtick_lines[-1]])
    return None


def check_math_latex_answer(extracted: str, gold: str) -> bool:
    """Check if extracted answer matches gold LaTeX expression.

    For MATH-500-style problems where gold is a LaTeX string
    (e.g. r'\\left( 3, \\frac{\\pi}{2} \\right)'). Tries:
    1. exact string equality after whitespace strip
    2. math_verify SymPy-based equivalence (handles equivalent forms)
    """
    extracted_s = extracted.strip()
    gold_s = gold.strip()
    if extracted_s == gold_s:
        return True
    # HARNESS FIX (2026-12-20): math_verify only recognises LaTeX inside delimiters, so the AA call on a BARE string (``parse(gold_s)``) matched plain numbers only and silently scored every other
    # formatting-equivalent answer wrong ((5, \infty) vs (5,\infty), 1, -2 vs -2,1, \dfrac vs \frac, units, degrees ...). Wrap in \boxed{} first; the bare form stays as a second try (never fewer positives
    # than the original). math_verify is a HARD dependency: tasks/math500.py imports it at load time so a missing package stops the run instead of turning into False.
    from math_verify import parse, verify

    for wrap in ("\\boxed{%s}", "%s"):
        try:
            if verify(parse(wrap % gold_s), parse(wrap % extracted_s)):
                return True
        except Exception:
            continue
    return False


# ---------------------------------------------------------------------------
# HumanEval execution (subprocess equivalent of human_eval check_correctness)
# ---------------------------------------------------------------------------

_HUMANEVAL_RUNNER = r'''
import builtins
import os
import socket
import subprocess
import sys

# Bound any accidental file writes; the parent also kills by wall clock timeout.
try:
    import resource

    resource.setrlimit(resource.RLIMIT_FSIZE, (4 * 1024 * 1024, 4 * 1024 * 1024))
except Exception:
    pass


class _BlockedSocket(socket.socket):
    def connect(self, *args, **kwargs):
        raise OSError("network access is disabled")

    def connect_ex(self, *args, **kwargs):
        raise OSError("network access is disabled")


def _blocked(*args, **kwargs):
    raise RuntimeError("operation blocked in HumanEval sandbox")


socket.socket = _BlockedSocket
socket.create_connection = _blocked
socket.getaddrinfo = _blocked

subprocess.Popen = _blocked
for _name in (
    "system",
    "popen",
    "fork",
    "forkpty",
    "kill",
    "killpg",
    "remove",
    "unlink",
    "rmdir",
    "removedirs",
    "rename",
    "renames",
    "replace",
    "truncate",
    "chdir",
    "chmod",
    "chown",
    "fchmod",
    "fchown",
):
    if hasattr(os, _name):
        setattr(os, _name, _blocked)
for _name in ("exit", "quit"):
    if hasattr(builtins, _name):
        setattr(builtins, _name, _blocked)

_program_path = sys.argv[1]
with open(_program_path, "r", encoding="utf-8") as _fh:
    _program = _fh.read()
exec(compile(_program, "<humaneval>", "exec"), {"__name__": "__main__"})
'''


def _kill_process_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=2)
    except Exception:
        pass


def _tail_file(path: str, limit: int = 600) -> str:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 4096))
            data = fh.read().decode("utf-8", "replace").strip()
        return data[-limit:]
    except Exception:
        return ""


def run_humaneval_test(
    problem: dict, completion: str, timeout: float = 10.0
) -> tuple[bool, str]:
    """Run HumanEval evaluation in an isolated subprocess.

    Equivalent to exo_eval.py's ``run_humaneval_test`` (which delegates to
    ``human_eval.execution.check_correctness``): constructs
    ``prompt + completion + "\\n" + test + "\\n\\ncheck(entry_point)"``, runs it
    in a temporary directory, kills the whole process group on timeout, and
    returns ``(passed, diagnostic)``.  Never raises.
    """
    try:
        program = (
            problem["prompt"]
            + completion
            + "\n"
            + problem["test"]
            + "\n\ncheck(%s)\n" % problem["entry_point"]
        )
    except Exception as exc:
        return False, "bad problem/completion: %s" % (exc,)
    try:
        with tempfile.TemporaryDirectory(prefix="dsv41-he-") as tmp:
            prog_path = os.path.join(tmp, "_program.py")
            runner_path = os.path.join(tmp, "_runner.py")
            stdout_path = os.path.join(tmp, "_stdout.txt")
            stderr_path = os.path.join(tmp, "_stderr.txt")
            with open(prog_path, "w", encoding="utf-8") as fh:
                fh.write(program)
            with open(runner_path, "w", encoding="utf-8") as fh:
                fh.write(_HUMANEVAL_RUNNER)
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": tmp,
                "TMPDIR": tmp,
                "LANG": os.environ.get("LANG", "C.UTF-8"),
                "PYTHONIOENCODING": "utf-8",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            with open(stdout_path, "wb") as out_fh, open(stderr_path, "wb") as err_fh:
                proc = subprocess.Popen(
                    [sys.executable, "-B", runner_path, prog_path],
                    cwd=tmp,
                    stdin=subprocess.DEVNULL,
                    stdout=out_fh,
                    stderr=err_fh,
                    env=env,
                    start_new_session=True,
                )
                try:
                    returncode = proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    _kill_process_group(proc)
                    return False, "timeout after %.1fs" % timeout
            if returncode == 0:
                return True, ""
            diag = (
                _tail_file(stderr_path)
                or _tail_file(stdout_path)
                or ("exit code %s" % returncode)
            )
            return False, diag
    except Exception as exc:
        return False, "runner error: %s" % (exc,)


# ---------------------------------------------------------------------------
# AA instruction strings and prompt formatters (verbatim from exo_eval.py)
# ---------------------------------------------------------------------------

_GPQA_INSTRUCTION = (
    "Answer the following multiple choice question. "
    "The last line of your response should be in the following format: "
    "'Answer: A/B/C/D' (e.g. 'Answer: A')."
)

_MMLU_PRO_INSTRUCTION = (
    "Answer the following multiple choice question. "
    "The last line of your response should be in the following format: "
    "'Answer: A/B/C/D/E/F/G/H/I/J' (e.g. 'Answer: A')."
)

_AIME_INSTRUCTION = (
    "Solve the following math problem step by step. "
    "Put your answer inside \\boxed{}.\n"
    "Remember to put your answer inside \\boxed{}."
)

_HUMANEVAL_INSTRUCTION = (
    "Complete the following Python function. Return only the function body "
    "inside a ```python code block. Do not include the function signature."
)


def format_gpqa_question(doc: dict, idx: int) -> tuple[str, str]:
    """Returns (prompt, correct_letter)."""
    correct = doc["Correct Answer"]
    choices = [
        correct,
        doc["Incorrect Answer 1"],
        doc["Incorrect Answer 2"],
        doc["Incorrect Answer 3"],
    ]
    rng = random.Random(idx)
    order = rng.sample(range(4), 4)
    shuffled = [choices[i] for i in order]
    correct_letter = "ABCD"[order.index(0)]
    choices_text = "\n".join(f"{L}) {shuffled[i]}" for i, L in enumerate("ABCD"))
    return f"{_GPQA_INSTRUCTION}\n\n{doc['Question']}\n\n{choices_text}", correct_letter


def format_mmlu_pro_question(doc: dict) -> tuple[str, str]:
    """Returns (prompt, correct_letter)."""
    options = doc["options"]
    letters = "ABCDEFGHIJ"
    choices_text = "\n".join(f"{letters[i]}) {opt}" for i, opt in enumerate(options))
    return f"{_MMLU_PRO_INSTRUCTION}\n\n{doc['question']}\n\n{choices_text}", doc[
        "answer"
    ]


def format_math_500_question(doc: dict) -> tuple[str, str]:
    """Returns (prompt, correct_answer_latex_str).

    MATH-500 uses LaTeX expressions for `answer`, not integers. We pass
    the gold through as a string and rely on math_verify for equivalence.
    """
    return f"{_AIME_INSTRUCTION}\n\n{doc['problem']}", str(doc["answer"])


def format_humaneval_question(doc: dict) -> tuple[str, dict]:
    """Returns (prompt, metadata_for_execution)."""
    prompt = f"{_HUMANEVAL_INSTRUCTION}\n\n```python\n{doc['prompt']}```"
    # Pass the full problem dict — check_correctness needs task_id, prompt,
    # test, entry_point
    meta = {
        "problem": {
            "task_id": doc["task_id"],
            "prompt": doc["prompt"],
            "test": doc["test"],
            "entry_point": doc["entry_point"],
        },
    }
    return prompt, meta
