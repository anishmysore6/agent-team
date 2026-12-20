"""
ENGR-126 · Project 22 — Agent Team: Agentic AI that Plans, Codes, Tests and Fixes
Monroe Park Software (fictional) · VCU College of Engineering

You give a goal, not steps. Four local AI agents (Ollama) work as a team:
  Planner  writes the plan (function name, parameters, what it returns, the steps)
  Coder    writes the Python function from the plan
  Tester   writes test cases from the plan only (it NEVER sees the code)
  Fixer    repairs the code when tests fail, or argues that a test is wrong
           (the Tester then reviews that test and decides)
Plain Python is the manager: it reads the code with ast before running it
(only allowed imports, no files, no eval/exec), runs the tests itself in a
separate process with a time limit, counts the rounds and stops the team.

Run:   python agent_team.py        (Python 3 + tkinter only, no extra packages)
Needs: Ollama running at http://localhost:11434 with at least one chat model,
       e.g.  ollama pull gemma4:e4b   and, for the experiment,  ollama pull qwen3:8b
"""

import ast
import builtins
import copy
import csv
import inspect
import json
import keyword
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from datetime import datetime

import tkinter as tk
from tkinter import messagebox, ttk

# ============================================================================
# SWITCHES — change these
# ============================================================================
OLLAMA_URL = "http://localhost:11434"
MAX_ROUNDS = 4            # how many fix rounds before the manager gives up
TEST_TIMEOUT = 10         # seconds the agents' code may run (stops endless loops)
ALLOWED_IMPORTS = {       # the only modules the agents' code may import
    "math", "re", "datetime", "string", "statistics", "fractions", "decimal",
    "itertools", "functools", "collections", "bisect", "heapq", "cmath", "typing",
}
EXAMPLE_GOALS = [         # the goal menu: add your own one-sentence goals
    "check if an email is a valid VCU email: exactly one @, a name before it with no dots, ending in @vcu.edu",
    "compute the total resistance of resistors in parallel from a list of resistances in ohms "
    "(1 / sum of 1/R), rounded to 2 decimals; return 0.0 for an empty list",
    "turn a numeric score into a letter grade: 90 and up A, 80 B, 70 C, 60 D, below 60 F; "
    "scores below 0 or above 100 return 'invalid'",
    "check if a sentence is a palindrome, ignoring spaces, punctuation and upper/lower case",
    "check if a year is a leap year in the Gregorian calendar",
    "convert an integer from 1 to 3999 into a Roman numeral string",
    "find the second largest distinct number in a list; return None if there is none",
    "convert a temperature from Fahrenheit to Celsius, rounded to 1 decimal place",
]
RESULTS_FOLDER = "agent_results"   # finished, tested functions are saved here
DEFAULT_MODEL = "gemma4:e4b"       # preselected in the four menus if you have it
NUM_TESTS = 6                      # how many tests the Tester writes
MIN_DIFFERENT_INPUTS = 4           # fewer different inputs -> Tester is sent back
TESTER_RETRIES = 3                 # how many times the Tester may be sent back
TEMPERATURE = 0.2
LLM_TIMEOUT = 600                  # seconds to wait for one model answer (big models load slowly)

AGENTS = ["Planner", "Coder", "Tester", "Fixer"]
COLORS = {"Goal": "#b8860b", "Planner": "#7b4fd6", "Coder": "#1f6fd0",
          "Tester": "#d97a00", "Fixer": "#cc3366", "Manager": "#2e7d32"}

# names the agents' code may not use (checked before running, and removed in the sandbox)
BANNED_NAMES = {"open", "exec", "eval", "compile", "input", "__import__", "globals", "locals",
                "vars", "getattr", "setattr", "delattr", "breakpoint", "exit", "quit", "help",
                "memoryview", "dir"}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, RESULTS_FOLDER)


class AgentError(Exception):
    """Something went wrong talking to a model (Ollama down, bad answers...)."""


class Stopped(Exception):
    """The user pressed Stop."""


# ============================================================================
# 1. Agents are prompts with a role and an answer form (JSON schemas)
# ============================================================================
ANY_VALUE = {"type": ["string", "number", "integer", "boolean", "array", "object", "null"]}

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "function_name": {"type": "string"},
        "parameters": {"type": "array", "items": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "type": {"type": "string"},
                           "meaning": {"type": "string"}},
            "required": ["name", "type", "meaning"]}},
        "returns": {"type": "string"},
        "steps": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["function_name", "parameters", "returns", "steps"],
}
CODE_SCHEMA = {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}
TESTS_SCHEMA = {
    "type": "object",
    "properties": {"tests": {"type": "array", "items": {
        "type": "object",
        "properties": {"args": {"type": "array"}, "expected": ANY_VALUE, "why": {"type": "string"}},
        "required": ["args", "expected", "why"]}}},
    "required": ["tests"],
}
FIX_SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string"},
        "wrong_tests": {"type": "array", "items": {
            "type": "object",
            "properties": {"test": {"type": "integer"}, "reason": {"type": "string"}},
            "required": ["test", "reason"]}},
        "code": {"type": "string"},
    },
    "required": ["diagnosis", "wrong_tests", "code"],
}
REVIEW_SCHEMA = {
    "type": "object",
    "properties": {"why": {"type": "string"}, "expected": ANY_VALUE},
    "required": ["why", "expected"],
}

IMPORT_LIST = ", ".join(sorted(ALLOWED_IMPORTS))

PLANNER_ROLE = """You are the PLANNER in a team of AI agents that turns a one-sentence goal into ONE tested Python function.
Write a short, precise plan. Do not write code.
- function_name: snake_case, describes what it does.
- parameters: each with name, Python type (str, int, float, list, ...) and meaning.
- returns: the Python type and what the value means, e.g. "bool: True if ..., otherwise False".
  Use only JSON-friendly results: bool, int, float, str, list, or None.
- steps: 3 to 8 short steps that state every rule of the goal exactly, including edge cases
  (empty input, upper/lower case, boundaries). If the goal is unclear, choose the simplest
  reasonable reading and say so in a step."""

CODER_ROLE = f"""You are the CODER in a team of AI agents.
Write the Python function exactly as the plan says.
- Use exactly the planned function name and parameters, in that order.
- Return the value; do not print it. No input(), no files, no network, no eval/exec.
- You may import only: {IMPORT_LIST}.
- Only imports, helper functions and constants outside the function. No example calls, no tests.
Put only Python code in the "code" field."""

TESTER_ROLE = """You are the TESTER in a team of AI agents.
You have NOT seen the code and you never will: write the tests from the goal and the plan only.
Write exactly {n} test cases, and every test must use a DIFFERENT input.
- args: the list of argument values, in the order of the parameters. A function with one
  parameter still needs a list with one item, e.g. ["john@vcu.edu"]; if that one parameter is
  a list, wrap it: [[10, 20]].
- expected: the exact value the function must return (true/false, a number, a string, a list or null).
- why: one short sentence saying what the test checks.
Cover a normal valid case, the boundaries, and each rule of the goal broken one at a time.
Work out every expected value carefully, step by step against the plan, before you write it."""

FIXER_ROLE = f"""You are the FIXER in a team of AI agents. Some tests of the function failed.
Find the cause. Usually the code is wrong: fix it. But a test can be wrong too. If a test's
expected value contradicts the goal, list it in wrong_tests with its number and your reason;
the Tester will decide. Only question a test when the goal clearly supports you.
- diagnosis: 1 to 3 sentences on what went wrong.
- wrong_tests: the tests you think are wrong (usually an empty list).
- code: the complete corrected function, same name and parameters. You may import only: {IMPORT_LIST}.
  No print, no input(), no files, no example calls."""

REVIEW_ROLE = """You are the TESTER in a team of AI agents. You still have not seen the code.
The Fixer says one of your tests is wrong. Recheck that test against the goal and the plan only,
step by step. Then give the correct expected value: if your original value was right, give
exactly the same value again; if it was wrong, give the corrected value.
why: explain your decision in one or two sentences."""


# ============================================================================
# Talking to Ollama
# ============================================================================
class Ollama:
    def __init__(self, url):
        self.url = url.rstrip("/")

    def models(self):
        """Chat models from /api/tags (embedding models left out)."""
        try:
            with urllib.request.urlopen(self.url + "/api/tags", timeout=5) as r:
                data = json.load(r)
        except Exception as e:
            raise AgentError(f"can't reach Ollama at {self.url} ({e})")
        names = []
        for m in data.get("models", []):
            name = m.get("name") or m.get("model") or ""
            details = m.get("details") or {}
            fams = [details.get("family") or ""] + list(details.get("families") or [])
            fam = " ".join(fams).lower()
            if not name or "embed" in name.lower() or "bert" in fam:
                continue
            names.append(name)
        return sorted(names)

    def _post(self, body):
        req = urllib.request.Request(self.url + "/api/chat", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=LLM_TIMEOUT) as r:
            return json.load(r)

    def chat(self, model, system, user, schema):
        body = {"model": model, "stream": False, "format": schema, "think": False,
                "options": {"temperature": TEMPERATURE},
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}]}
        data = None
        for _ in range(3):
            try:
                data = self._post(body)
                break
            except urllib.error.HTTPError as e:
                msg = e.read().decode("utf-8", "replace")
                if "think" in body:              # model refuses "think": ask again without it
                    body.pop("think")
                elif body["format"] != "json":   # schema refused: ask for plain JSON instead
                    body["format"] = "json"
                else:
                    raise AgentError(f"Ollama refused ({e.code}): {msg[:200]}")
            except urllib.error.URLError as e:
                raise AgentError(f"can't reach Ollama at {self.url} ({e.reason})")
            except TimeoutError:
                raise AgentError(f"{model} took longer than {LLM_TIMEOUT} s to answer")
        if data is None:
            raise AgentError("Ollama gave no answer")
        content = (data.get("message") or {}).get("content", "")
        return parse_json(content)


def parse_json(text):
    """Turn a model's answer into a dict; None if it isn't JSON."""
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    for candidate in (text, text[text.find("{"): text.rfind("}") + 1]):
        try:
            value = json.loads(candidate)
            if isinstance(value, dict):
                return value
        except Exception:
            pass
    return None


# ============================================================================
# Cleaning every answer in Python
# ============================================================================
def safe_identifier(name, default="solve"):
    s = re.sub(r"[^0-9a-zA-Z_]+", "_", str(name or "")).strip("_").lower()
    if not s:
        s = default
    if s[0].isdigit():
        s = "f_" + s
    if keyword.iskeyword(s) or s in vars(builtins):
        s += "_"
    return s


def clean_plan(raw):
    raw = raw or {}
    params, seen = [], set()
    for p in raw.get("parameters") or []:
        if isinstance(p, dict):
            name, ptype, meaning = p.get("name"), p.get("type", ""), p.get("meaning", "")
        else:                                    # "email (str): the address"
            name, ptype, meaning = str(p).split(":")[0].split("(")[0], "", str(p)
        name = safe_identifier(name, "x")
        if name in seen:
            continue
        seen.add(name)
        params.append({"name": name, "type": str(ptype or "").strip(), "meaning": str(meaning or "").strip()})
    steps = [str(s).strip() for s in (raw.get("steps") or []) if str(s).strip()]
    return {"function_name": safe_identifier(raw.get("function_name")),
            "parameters": params,
            "returns": str(raw.get("returns") or "").strip(),
            "steps": steps}


def signature(plan):
    ps = ", ".join(f"{p['name']}: {p['type']}" if p["type"] else p["name"] for p in plan["parameters"])
    ret = plan["returns"].split(":")[0].strip() if plan["returns"] else "?"
    return f"{plan['function_name']}({ps}) -> {ret}"


def plan_text(plan):
    lines = [f"Function: {signature(plan)}", "Parameters:"]
    lines += [f"  - {p['name']} ({p['type'] or '?'}): {p['meaning']}" for p in plan["parameters"]] or ["  (none)"]
    lines.append(f"Returns: {plan['returns']}")
    lines.append("Steps:")
    for i, step in enumerate(plan["steps"], 1):
        step = re.sub(r"^\s*\d+[.)]\s*", "", step)      # the model may number its own steps
        lines.append(f"  {i}. {step}")
    return "\n".join(lines)


def strip_fences(text):
    text = str(text or "")
    m = re.search(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    text = re.sub(r"^```(?:python|py)?|```$", "", text.strip())
    return text.strip("\n").rstrip() + "\n"


def prepare_code(raw_code, fn):
    """Strip fences, remove example calls / __main__ blocks, fix a wrong function name."""
    code = strip_fences(raw_code)
    notes = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code, notes
    lines = code.splitlines()
    drop = set()
    for node in tree.body:
        is_main = isinstance(node, ast.If) and "__name__" in ast.dump(node.test)
        is_call = isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
        if is_main or is_call:
            drop.update(range(node.lineno - 1, node.end_lineno))
    if drop:
        code = "\n".join(l for i, l in enumerate(lines) if i not in drop).rstrip() + "\n"
        notes.append(f"removed {len(drop)} line(s) of example code")
        tree = ast.parse(code)
    defs = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if fn not in defs and len(defs) == 1:
        code = code.rstrip() + f"\n\n{fn} = {defs[0]}  # added by the manager: the planned name\n"
        notes.append(f"the function was called {defs[0]}(); linked it to {fn}()")
    return code, notes


def clean_tests(raw, plan):
    """Keep only well-formed tests; returns (tests, number dropped)."""
    params = plan["parameters"]
    n_params = len(params)
    returns_bool = plan["returns"].lower().startswith("bool")
    tests, dropped = [], 0
    for t in (raw or {}).get("tests") or []:
        if not isinstance(t, dict) or "expected" not in t or not isinstance(t.get("args"), list):
            dropped += 1
            continue
        args = t["args"]
        # one list parameter, but the Tester forgot to wrap it: [10, 20] -> [[10, 20]]
        if n_params == 1 and len(args) != 1 and "list" in params[0]["type"].lower():
            args = [args]
        if n_params and len(args) != n_params:
            dropped += 1
            continue
        expected = t["expected"]
        if returns_bool and isinstance(expected, str) and expected.strip().lower() in ("true", "false"):
            expected = expected.strip().lower() == "true"
        tests.append({"args": args, "expected": expected, "why": str(t.get("why") or "").strip()})
    return tests, dropped


def remove_repeats(tests):
    seen, unique = set(), []
    for t in tests:
        key = json.dumps(t["args"], sort_keys=True)
        if key not in seen:
            seen.add(key)
            unique.append(t)
    return unique


def call_text(fn, args):
    return f"{fn}({', '.join(repr(a) for a in args)})"


# ============================================================================
# 2. Python is the manager, not an AI: the safety check and the sandbox
# ============================================================================
def check_code(code, fn):
    """Read the code before running it. Returns a list of problems (empty = OK)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax error on line {e.lineno}: {e.msg}"]
    problems = []
    for node in ast.walk(tree):
        line = getattr(node, "lineno", "?")
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    problems.append(f"line {line}: import {a.name} is not allowed (allowed: {IMPORT_LIST})")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level or mod.split(".")[0] not in ALLOWED_IMPORTS:
                problems.append(f"line {line}: from {mod} import ... is not allowed (allowed: {IMPORT_LIST})")
        elif isinstance(node, ast.Name) and (node.id in BANNED_NAMES or node.id.startswith("__")):
            problems.append(f"line {line}: '{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            problems.append(f"line {line}: '.{node.attr}' is not allowed")
    defs = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    assigned = [t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)]
    if fn not in defs and fn not in assigned:
        problems.append(f"the function {fn}() is not defined" + (f" (found: {', '.join(defs)})" if defs else ""))
    return list(dict.fromkeys(problems))


def same(got, expected):
    """Careful comparison: True is not 1, floats within a tiny tolerance, lists = tuples by content."""
    if isinstance(got, bool) or isinstance(expected, bool):
        return isinstance(got, bool) and isinstance(expected, bool) and got == expected
    if isinstance(got, (int, float)) and isinstance(expected, (int, float)):
        return math.isclose(got, expected, rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(got, (list, tuple)) and isinstance(expected, (list, tuple)):
        return len(got) == len(expected) and all(same(a, b) for a, b in zip(got, expected))
    if isinstance(got, dict) and isinstance(expected, dict):
        g = {str(k): v for k, v in got.items()}
        e = {str(k): v for k, v in expected.items()}
        return g.keys() == e.keys() and all(same(g[k], e[k]) for k in g)
    if got is None or expected is None:
        return got is None and expected is None
    return got == expected


# The runner is its own little program. It runs in a separate Python process (-I: isolated mode),
# with the dangerous builtins removed and imports limited, and sends one line per test back.
RUNNER = r'''
import builtins, copy, io, json, math, sys, traceback
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))   # 1 GB memory limit (Linux/Mac)
except Exception:
    pass
MARK = "@@AGENT@@"
OUT = sys.stdout
payload = json.loads(sys.stdin.read())
ALLOWED = set(payload["allowed"])
real_import = builtins.__import__

def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in ALLOWED:
        raise ImportError("import of " + name + " is not allowed")
    return real_import(name, globals, locals, fromlist, level)

safe_builtins = {k: v for k, v in vars(builtins).items() if k not in set(payload["banned"])}
safe_builtins["__import__"] = guarded_import

def send(obj):
    OUT.write(MARK + json.dumps(obj) + "\n")
    OUT.flush()

def where(e):
    lines = [f.lineno for f in traceback.extract_tb(e.__traceback__) if f.filename == "agent_code"]
    return f" (line {lines[-1]})" if lines else ""

#SAME#

sys.stdout = io.StringIO()          # prints from the agents' code are swallowed
try:
    namespace = {"__builtins__": safe_builtins, "__name__": "agent_code"}
    exec(compile(payload["code"], "agent_code", "exec"), namespace)
    fn = namespace[payload["fn"]]
except BaseException as e:
    send({"load_error": type(e).__name__ + ": " + str(e)[:300] + where(e)})
    sys.exit(0)

for i, t in enumerate(payload["tests"]):
    try:
        got = fn(*copy.deepcopy(t["args"]))
        r = {"i": i, "got": repr(got)[:300]}
        if "expected" in t:
            r["passed"] = bool(same(got, t["expected"]))
    except BaseException as e:      # one error = one failed test, never a crash
        r = {"i": i, "error": type(e).__name__ + ": " + str(e)[:300] + where(e), "passed": False}
    send(r)
'''.replace("#SAME#", inspect.getsource(same))

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def run_in_sandbox(code, fn, tests):
    """Run the tests in their own process with a time limit.
    Returns one dict per test: {"status": "pass"/"fail"/"ran", "got": str|None, "error": str|None}."""
    payload = {"code": code, "fn": fn, "allowed": sorted(ALLOWED_IMPORTS), "banned": sorted(BANNED_NAMES),
               "tests": [{k: v for k, v in t.items() if k in ("args", "expected")} for t in tests]}
    timed_out, err = False, ""
    try:
        p = subprocess.run([sys.executable, "-I", "-c", RUNNER], input=json.dumps(payload),
                           capture_output=True, text=True, timeout=TEST_TIMEOUT, creationflags=NO_WINDOW)
        out, err = p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        out, timed_out = e.stdout or "", True
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
    by_index, load_error = {}, None
    for line in out.splitlines():
        if line.startswith("@@AGENT@@"):
            try:
                msg = json.loads(line[len("@@AGENT@@"):])
            except Exception:
                continue
            if "load_error" in msg:
                load_error = msg["load_error"]
            else:
                by_index[msg["i"]] = msg
    results, first_missing = [], True
    for i, t in enumerate(tests):
        if load_error:
            results.append({"status": "fail", "got": None, "error": "the code did not load: " + load_error})
        elif i in by_index:
            m = by_index[i]
            if "error" in m:
                status = "fail"
            elif "passed" in m:
                status = "pass" if m["passed"] else "fail"
            else:
                status = "ran"
            results.append({"status": status, "got": m.get("got"), "error": m.get("error")})
        elif timed_out:
            why = (f"timed out after {TEST_TIMEOUT} s (endless loop or far too slow?)" if first_missing
                   else "not run: the sandbox was stopped after the timeout")
            first_missing = False
            results.append({"status": "fail", "got": None, "error": why})
        else:
            last = (err.strip().splitlines() or ["the sandbox stopped without an answer"])[-1]
            results.append({"status": "fail", "got": None, "error": last[:300]})
    return results


def evaluate(code, fn, tests):
    """Check, then run. Unsafe code is not run at all: every test fails with the reason."""
    problems = check_code(code, fn)
    if problems:
        reason = "not run, the manager refused the code: " + "; ".join(problems)
        return [{"status": "fail", "got": None, "error": reason} for _ in tests], problems
    return run_in_sandbox(code, fn, tests), []


def parse_user_input(text, n_params):
    """'Try it yourself': Python values separated by commas; plain text without quotes is text."""
    text = text.strip()
    if not text:
        return [""]
    try:
        args = ast.literal_eval(f"[{text}]")
        args = [list(a) if isinstance(a, (set, frozenset)) else a for a in args]
    except Exception:
        return [text]
    if n_params == 1 and len(args) > 1:     # "100, 200" for a function that takes one list
        args = [args]
    return args


# ============================================================================
# 3. The team: the round loop and the disagreement (runs in a background thread)
# ============================================================================
class TeamRun:
    def __init__(self, goal, models, llm, events, stop_event):
        self.goal, self.models, self.llm = goal, models, llm
        self.q, self.stop_event = events, stop_event
        self.messages = 0
        self.transcript = []
        self.stats = {"sendbacks": 0, "argued": 0, "corrected": 0, "kept": 0, "fix_rounds": 0}
        self.plan = None
        self.tests = []

    # --- little helpers ---------------------------------------------------
    def post(self, *event):
        self.q.put(event)

    def say(self, src, dst, text):
        """One message between two parties: counted, logged, and a dot flies along the line."""
        self.messages += 1
        self.transcript.append(f"[{src} -> {dst}] {text}")
        self.post("msg", src, dst, text, self.messages)

    def note(self, text):
        self.transcript.append(f"[Manager] {text}")
        self.post("note", text)

    def check_stop(self):
        if self.stop_event.is_set():
            raise Stopped()

    def ask(self, agent, role, user, schema):
        self.check_stop()
        model = self.models[agent]
        self.post("agent", agent, "busy")
        try:
            for attempt in (1, 2):
                answer = self.llm.chat(model, role, user, schema)
                self.check_stop()
                if answer is not None:
                    return answer
                if attempt == 1:
                    self.note(f"{agent}'s answer was not valid JSON, asking again")
            raise AgentError(f"{agent} ({model}) did not return valid JSON twice")
        finally:
            self.post("agent", agent, "idle")

    def brief(self):
        return f"Goal: {self.goal}\n\nPlan:\n{plan_text(self.plan)}"

    # --- the run ----------------------------------------------------------
    def run(self):
        self.t0 = time.time()
        try:
            self._run()
        except Stopped:
            self.note("Stopped by the user.")
            self.finish(None, None, "stopped")
        except AgentError as e:
            self.note(f"Problem: {e}")
            self.finish(None, None, f"error: {e}")
        except Exception as e:
            self.note("Unexpected error:\n" + traceback.format_exc())
            self.finish(None, None, f"crash: {e}")

    def _run(self):
        # Planner
        self.say("Goal", "Planner", self.goal)
        self.plan = clean_plan(self.ask("Planner", PLANNER_ROLE, f"Goal: {self.goal}", PLAN_SCHEMA))
        fn = self.plan["function_name"]
        self.post("plan", plan_text(self.plan))
        self.post("signature", signature(self.plan), len(self.plan["parameters"]))

        # Coder
        self.say("Planner", "Coder", f"Plan for {signature(self.plan)} ({len(self.plan['steps'])} steps)")
        raw = self.ask("Coder", CODER_ROLE, self.brief() + "\n\nWrite the function.", CODE_SCHEMA)
        code, notes = prepare_code(raw.get("code"), fn)
        self.post("code", code, "first version")
        self.say("Coder", "Manager", f"Here is {fn}(), {len(code.splitlines())} lines.")
        for n in notes:
            self.note(n)

        # Tester (from the plan only)
        self.tests = self.get_tests()
        self.post("tests", self.tests, fn)

        # Rounds
        fix = 0
        while True:
            self.check_stop()
            self.post("round", fix)
            self.post("agent", "Manager", "busy")
            results, problems = evaluate(code, fn, self.tests)
            self.post("agent", "Manager", "idle")
            self.post("results", results)
            failed = [i for i, r in enumerate(results) if r["status"] != "pass"]
            n = len(self.tests)
            label = "first try" if fix == 0 else f"after fix {fix}"
            if problems:
                self.note(f"Safety check ({label}): refused to run the code: " + "; ".join(problems))
            self.note(f"Round {fix} ({label}): {n - len(failed)} of {n} tests passed.")
            if not failed:
                self.finish(code, fn, "passed")
                return
            if fix >= MAX_ROUNDS:
                self.note(f"Out of rounds ({MAX_ROUNDS} fixes). The manager stops the team.")
                self.finish(code, fn, "unfinished")
                return
            fix += 1
            self.stats["fix_rounds"] = fix
            code = self.fix_round(code, fn, results, failed, fix)

    def get_tests(self):
        extra, tests = "", []
        for attempt in range(TESTER_RETRIES + 1):
            self.say("Planner", "Tester", "The plan (no code). Write the tests." if attempt == 0
                     else "Manager sent the plan back with a note.")
            raw = self.ask("Tester", TESTER_ROLE.format(n=NUM_TESTS),
                           self.brief() + f"\n\nWrite {NUM_TESTS} tests." + extra, TESTS_SCHEMA)
            tests, dropped = clean_tests(raw, self.plan)
            unique = remove_repeats(tests)
            repeats = len(tests) - len(unique)
            self.say("Tester", "Manager", f"{len(tests) + dropped} tests written.")
            if dropped:
                self.note(f"dropped {dropped} badly formed test(s) (args not a list or wrong number of arguments)")
            if repeats:
                self.note(f"removed {repeats} repeated input(s)")
            tests = unique
            if len(tests) >= MIN_DIFFERENT_INPUTS:
                break
            if attempt == TESTER_RETRIES:
                self.note(f"still only {len(tests)} different inputs; going on with them")
                break
            self.stats["sendbacks"] += 1
            extra = (f"\n\nNOTE FROM THE MANAGER: your last tests had only {len(tests)} different inputs "
                     f"(repeated inputs were removed). Write {NUM_TESTS} tests with {NUM_TESTS} DIFFERENT inputs. "
                     "Vary them: a valid case, each rule broken one at a time, boundaries and unusual inputs. "
                     "For example, for a VCU email checker: a valid address, no @, two @, no name before the @, "
                     "a dot in the name, another domain.")
            self.say("Manager", "Tester", f"Only {len(tests)} different inputs. Try again with {NUM_TESTS} different ones.")
        if not tests:
            raise AgentError("the Tester gave no usable tests")
        return tests[:10]

    def results_text(self, fn, results):
        lines = []
        for i, (t, r) in enumerate(zip(self.tests, results), 1):
            outcome = f"got {r['got']}" if r["got"] is not None else f"error: {r['error']}"
            state = "passed" if r["status"] == "pass" else "FAILED"
            lines.append(f"Test {i} {state}: {call_text(fn, t['args'])}  expected {t['expected']!r}, "
                         f"{outcome}   (Tester's reason: {t['why']})")
        return "\n".join(lines)

    def fix_round(self, code, fn, results, failed, fix):
        nums = ", ".join(str(i + 1) for i in failed)
        self.say("Manager", "Fixer", f"{len(failed)} of {len(self.tests)} tests failed (test {nums}). Please fix.")
        user = (self.brief() + f"\n\nCurrent code:\n{code}\n\nTest results:\n{self.results_text(fn, results)}"
                + "\n\nFix the code, or list the tests you think are wrong.")
        try:
            raw = self.ask("Fixer", FIXER_ROLE, user, FIX_SCHEMA)
        except AgentError as e:
            self.note(f"Fixer failed this round ({e}); keeping the old code.")
            return code
        diagnosis = str(raw.get("diagnosis") or "").strip() or "(no diagnosis)"
        new_code = code
        if str(raw.get("code") or "").strip():
            new_code, notes = prepare_code(raw["code"], fn)
            for n in notes:
                self.note(n)
        changed = new_code.strip() != code.strip()
        self.say("Fixer", "Manager", diagnosis + ("" if changed else "  (code unchanged)"))
        self.post("code", new_code, f"after fix {fix}")

        # The disagreement: the Fixer questions tests, the Tester decides
        wrong = []
        for w in raw.get("wrong_tests") or []:
            if isinstance(w, dict):
                num, reason = w.get("test"), str(w.get("reason") or "")
            else:
                num, reason = w, ""
            try:
                num = int(num)
            except (TypeError, ValueError):
                continue
            wrong.append((num, reason))
        for num, reason in wrong:
            i = num - 1
            if not (0 <= i < len(self.tests)):
                continue
            t = self.tests[i]
            if i not in failed:
                self.note(f"Fixer questioned test {num}, but it passed. Ignored.")
                continue
            if t.get("reviewed"):
                self.note(f"Test {num} was already reviewed once; the Tester's decision stands.")
                continue
            t["reviewed"] = True
            self.stats["argued"] += 1
            self.post("argue", i)
            self.say("Fixer", "Tester", f"I think test {num} is wrong: {reason or '(no reason given)'}")
            user = (self.brief() + f"\n\nYour test {num}: {call_text(fn, t['args'])}\n"
                    f"Your expected value: {json.dumps(t['expected'])}\nYour reason: {t['why']}\n\n"
                    f"The Fixer says: {reason}\n\nIs your test right? Give the correct expected value.")
            try:
                review = self.ask("Tester", REVIEW_ROLE, user, REVIEW_SCHEMA)
            except AgentError as e:
                self.note(f"Tester could not review test {num} ({e}); the test stands.")
                continue
            new_expected = review.get("expected", t["expected"])
            if self.plan["returns"].lower().startswith("bool") and isinstance(new_expected, str) \
                    and new_expected.strip().lower() in ("true", "false"):
                new_expected = new_expected.strip().lower() == "true"
            why = str(review.get("why") or "").strip()
            if same(new_expected, t["expected"]):
                self.stats["kept"] += 1
                self.say("Tester", "Fixer", f"Test {num} stands: expected {t['expected']!r}. {why}")
            else:
                self.stats["corrected"] += 1
                self.say("Tester", "Fixer", f"You're right, test {num} was wrong: "
                                            f"expected {t['expected']!r} -> {new_expected!r}. {why}")
                t["expected"], t["why"] = new_expected, (why or t["why"])
                t["corrected"] = True
                self.post("test_update", i, t)
        return new_code

    # --- saving ------------------------------------------------------------
    def finish(self, code, fn, outcome):
        seconds = round(time.time() - self.t0, 1)
        path = None
        if code and fn and outcome in ("passed", "unfinished"):
            try:
                path = self.save(code, fn, outcome, seconds)
            except Exception as e:
                self.note(f"Could not save the result: {e}")
        self.log_csv(fn, outcome, seconds, path)
        info = {"outcome": outcome, "code": code, "fn": fn, "path": path, "seconds": seconds,
                "messages": self.messages, "n_params": len(self.plan["parameters"]) if self.plan else 1,
                "stats": dict(self.stats), "n_tests": len(self.tests)}
        self.post("done", info)

    def save(self, code, fn, outcome, seconds):
        os.makedirs(RESULTS_DIR, exist_ok=True)
        name = fn if outcome == "passed" else fn + "_unfinished"
        path = os.path.join(RESULTS_DIR, name + ".py")
        result = (f"all {len(self.tests)} tests passed" if outcome == "passed"
                  else f"NOT all tests passed after {MAX_ROUNDS} fix rounds")
        header = [
            '"""',
            f"Made by the Agent Team (ENGR-126 Project 22) on {datetime.now():%Y-%m-%d %H:%M}",
            f"Goal: {self.goal}",
            "Models: " + ", ".join(f"{a}={self.models[a]}" for a in AGENTS),
            f"Result: {result}; {self.stats['fix_rounds']} fix round(s), {self.messages} messages, {seconds} s",
            "",
            plan_text(self.plan).replace('"""', "'''"),
            "",
            "Read the code yourself and find one input the tests did not cover!",
            '"""',
            "",
        ]
        tests = "\n".join(f"        ({t['args']!r}, {t['expected']!r}),  # {t['why'][:70]}" for t in self.tests)
        main = (f'\n\nif __name__ == "__main__":\n'
                f"    # The team's tests: run this file to check them again.\n"
                f"    TESTS = [\n{tests}\n    ]\n"
                f"    for args, expected in TESTS:\n"
                f"        got = {fn}(*args)\n"
                f"        print('ok  ' if got == expected else 'FAIL', '{fn}', args, '->', repr(got), '| expected', repr(expected))\n")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(header) + code.rstrip() + "\n" + main)
        with open(os.path.join(RESULTS_DIR, name + "_conversation.txt"), "w", encoding="utf-8") as f:
            f.write("\n\n".join(self.transcript) + "\n")
        return path

    def log_csv(self, fn, outcome, seconds, path):
        """One row per run in agent_results/findings.csv: handy for the findings table."""
        try:
            os.makedirs(RESULTS_DIR, exist_ok=True)
            csv_path = os.path.join(RESULTS_DIR, "findings.csv")
            new = not os.path.exists(csv_path)
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["date", "goal", "planner", "coder", "tester", "fixer", "outcome", "tests",
                                "fix_rounds", "messages", "tester_sent_back", "fixer_argued",
                                "tester_corrected", "tester_kept", "seconds", "file"])
                s = self.stats
                w.writerow([f"{datetime.now():%Y-%m-%d %H:%M}", self.goal] + [self.models[a] for a in AGENTS]
                           + [outcome, len(self.tests), s["fix_rounds"], self.messages, s["sendbacks"],
                              s["argued"], s["corrected"], s["kept"], seconds,
                              os.path.basename(path) if path else ""])
        except Exception:
            pass


# ============================================================================
# 4. The window
# ============================================================================
BOXES = {  # name: (x, y, width, height) on the canvas
    "Goal": (270, 42, 330, 46),
    "Planner": (270, 140, 150, 64),
    "Coder": (95, 268, 150, 64),
    "Tester": (270, 268, 150, 64),
    "Fixer": (445, 268, 150, 64),
    "Manager": (270, 398, 440, 60),
}
LINES = [("Goal", "Planner"), ("Planner", "Coder"), ("Planner", "Tester"), ("Planner", "Fixer"),
         ("Coder", "Manager"), ("Tester", "Manager"), ("Fixer", "Manager"), ("Tester", "Fixer")]


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ENGR-126 Project 22 — Agent Team: plans, codes, tests and fixes")
        self.geometry("1560x920")
        self.minsize(1250, 760)
        self.llm = Ollama(OLLAMA_URL)
        self.q = queue.Queue()
        self.stop_event = threading.Event()
        self.worker = None
        self.finished = None           # info about the last finished run (for "Try it yourself")
        self.busy_since = {}
        self.messages = 0
        self.round = 0
        self.fn = "fn"
        self.mono = ("Consolas", 10) if os.name == "nt" else ("Courier", 10)
        self._build()
        self.refresh_models()
        self.after(50, self.poll)
        self.after(500, self.tick)

    # --- layout -------------------------------------------------------------
    def _build(self):
        style = ttk.Style(self)
        style.configure("Treeview", rowheight=24)

        top = ttk.Frame(self, padding=(8, 8, 8, 4))
        top.pack(fill="x")
        self.model_vars, self.model_boxes = {}, {}
        for i, agent in enumerate(AGENTS):
            tk.Label(top, text=f" {agent} ", bg=COLORS[agent], fg="white",
                     font=("Segoe UI", 10, "bold")).grid(row=0, column=2 * i, padx=(10, 3))
            var = tk.StringVar()
            box = ttk.Combobox(top, textvariable=var, state="readonly", width=20)
            box.grid(row=0, column=2 * i + 1)
            self.model_vars[agent], self.model_boxes[agent] = var, box
            var.trace_add("write", lambda *_: self.draw_diagram())
        ttk.Button(top, text="↻ Refresh models", command=self.refresh_models).grid(row=0, column=8, padx=12)

        goal = ttk.Frame(self, padding=(8, 0, 8, 6))
        goal.pack(fill="x")
        ttk.Label(goal, text="Goal:", font=("Segoe UI", 10, "bold")).pack(side="left")
        self.goal_var = tk.StringVar(value=EXAMPLE_GOALS[0])
        ttk.Combobox(goal, textvariable=self.goal_var, values=EXAMPLE_GOALS).pack(
            side="left", fill="x", expand=True, padx=6)
        self.start_btn = ttk.Button(goal, text="▶ Start the team", command=self.start)
        self.start_btn.pack(side="left", padx=3)
        self.stop_btn = ttk.Button(goal, text="■ Stop", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left", padx=3)

        # bottom: status bar and "Try it yourself" (packed before the middle so they stay visible)
        self.status = tk.StringVar(value="Pick a model for each agent and a goal, then Start the team.")
        ttk.Label(self, textvariable=self.status, relief="sunken", anchor="w", padding=(6, 2)).pack(
            side="bottom", fill="x")
        tryf = ttk.LabelFrame(self, text="Try it yourself", padding=6)
        tryf.pack(side="bottom", fill="x", padx=8, pady=(0, 6))
        self.try_label = ttk.Label(tryf, text="(finish a run first)", width=48)
        self.try_label.pack(side="left")
        self.try_var = tk.StringVar()
        entry = ttk.Entry(tryf, textvariable=self.try_var, font=self.mono)
        entry.pack(side="left", fill="x", expand=True, padx=6)
        entry.bind("<Return>", lambda e: self.try_it())
        self.try_btn = ttk.Button(tryf, text="Run in sandbox", command=self.try_it, state="disabled")
        self.try_btn.pack(side="left")
        self.try_result = ttk.Label(tryf, text="", width=48, font=self.mono)
        self.try_result.pack(side="left", padx=8)

        main = ttk.PanedWindow(self, orient="horizontal")
        main.pack(fill="both", expand=True, padx=8, pady=4)

        left = ttk.Frame(main)
        self.canvas = tk.Canvas(left, width=540, height=480, bg="white", highlightthickness=1,
                                highlightbackground="#ccc")
        self.canvas.pack(fill="both", expand=True)
        main.add(left, weight=0)

        middle = ttk.PanedWindow(main, orient="vertical")
        pf = ttk.LabelFrame(middle, text="Plan", padding=4)
        self.plan_text = tk.Text(pf, height=11, wrap="word", font=("Segoe UI", 10))
        self.plan_text.pack(fill="both", expand=True)
        middle.add(pf, weight=1)
        self.code_frame = ttk.LabelFrame(middle, text="Code", padding=4)
        self.code_text = tk.Text(self.code_frame, wrap="none", font=self.mono)
        cs = ttk.Scrollbar(self.code_frame, command=self.code_text.yview)
        self.code_text.configure(yscrollcommand=cs.set)
        cs.pack(side="right", fill="y")
        self.code_text.pack(fill="both", expand=True)
        middle.add(self.code_frame, weight=2)
        main.add(middle, weight=1)

        right = ttk.PanedWindow(main, orient="vertical")
        tf = ttk.LabelFrame(right, text="Tests (grey: not run yet · green: passed · red: failed)", padding=4)
        cols = ("n", "call", "expected", "got", "why")
        self.tree = ttk.Treeview(tf, columns=cols, show="headings", height=8)
        for c, w, txt in zip(cols, (46, 230, 80, 170, 220), ("#", "input", "expected", "got", "why (Tester)")):
            self.tree.heading(c, text=txt, anchor="w")
            self.tree.column(c, width=w, anchor="w", stretch=(c in ("call", "got", "why")))
        self.tree.tag_configure("pending", background="#ececec")
        self.tree.tag_configure("pass", background="#cdeecd")
        self.tree.tag_configure("fail", background="#f6c9c9")
        self.tree.tag_configure("argued", background="#fde7b0")
        self.tree.pack(fill="both", expand=True)
        right.add(tf, weight=1)
        conv = ttk.LabelFrame(right, text="Conversation", padding=4)
        self.conv = tk.Text(conv, wrap="word", font=("Segoe UI", 10))
        sb = ttk.Scrollbar(conv, command=self.conv.yview)
        self.conv.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.conv.pack(fill="both", expand=True)
        for name, color in COLORS.items():
            self.conv.tag_configure(name, foreground=color, font=("Segoe UI", 10, "bold"))
        self.conv.tag_configure("note", foreground="#555", font=("Segoe UI", 9, "italic"))
        right.add(conv, weight=2)
        main.add(right, weight=1)

        self.box_state = {name: "idle" for name in BOXES}
        self.canvas.bind("<Configure>", lambda e: self.draw_diagram())

    # --- the team diagram --------------------------------------------------
    def center(self, name):
        x, y, w, h = BOXES[name]
        return x, y

    def draw_diagram(self):
        c = self.canvas
        c.delete("diagram")
        for a, b in LINES:
            (x1, y1), (x2, y2) = self.center(a), self.center(b)
            c.create_line(x1, y1, x2, y2, fill="#bbb", width=2, tags="diagram")
        c.create_text(182, 300, text="no line: the Tester\nnever sees the code", fill="#999",
                      font=("Segoe UI", 8), tags="diagram")
        for name, (x, y, w, h) in BOXES.items():
            color = COLORS[name]
            state = self.box_state.get(name, "idle")
            busy = state == "busy"
            c.create_rectangle(x - w / 2, y - h / 2, x + w / 2, y + h / 2, outline=color, width=3,
                               fill=color if busy else "#f7f7f7", tags="diagram")
            fg = "white" if busy else color
            if name == "Goal":
                goal = self.goal_var.get()
                c.create_text(x, y - 9, text="GOAL", fill=fg, font=("Segoe UI", 9, "bold"), tags="diagram")
                c.create_text(x, y + 9, text=(goal[:52] + "…") if len(goal) > 52 else goal, fill="#333",
                              font=("Segoe UI", 8), tags="diagram")
            elif name == "Manager":
                c.create_text(x, y - 12, text="PYTHON MANAGER (not an AI)", fill=fg,
                              font=("Segoe UI", 10, "bold"), tags="diagram")
                c.create_text(x, y + 10, text="safety check · sandbox · counts rounds · stops the team",
                              fill="white" if busy else "#444", font=("Segoe UI", 8), tags="diagram")
            else:
                c.create_text(x, y - 16, text=name.upper(), fill=fg, font=("Segoe UI", 10, "bold"), tags="diagram")
                c.create_text(x, y + 2, text=self.model_vars[name].get() or "(no model)",
                              fill="white" if busy else "#333", font=("Segoe UI", 8), tags="diagram")
                since = self.busy_since.get(name)
                sub = f"thinking… {int(time.time() - since)} s" if busy and since else state if state != "idle" else ""
                c.create_text(x, y + 18, text=sub, fill="white" if busy else "#777",
                              font=("Segoe UI", 8, "italic"), tags="diagram")
        rnd = "first try" if self.round == 0 else f"fix {self.round} of {MAX_ROUNDS}"
        c.create_text(270, 458, text=f"Agents: 4     Messages: {self.messages}     Round: {rnd}",
                      font=("Segoe UI", 11, "bold"), fill="#222", tags="diagram")
        c.tag_raise("dot")

    def fly_dot(self, src, dst):
        if src not in BOXES or dst not in BOXES:
            return
        (x1, y1), (x2, y2) = self.center(src), self.center(dst)
        dot = self.canvas.create_oval(x1 - 7, y1 - 7, x1 + 7, y1 + 7, fill=COLORS[src], outline="white",
                                      width=2, tags="dot")
        steps = 22

        def step(k=1):
            if k > steps:
                self.canvas.delete(dot)
                return
            t = k / steps
            x, y = x1 + (x2 - x1) * t, y1 + (y2 - y1) * t
            self.canvas.coords(dot, x - 7, y - 7, x + 7, y + 7)
            self.canvas.tag_raise(dot)
            self.after(22, step, k + 1)
        step()

    def tick(self):
        if self.busy_since:
            self.draw_diagram()
        self.after(500, self.tick)

    # --- models -------------------------------------------------------------
    def refresh_models(self):
        try:
            names = self.llm.models()
        except AgentError as e:
            self.status.set(f"⚠ {e}. Start Ollama, then press Refresh models.")
            self.draw_diagram()
            return
        if not names:
            self.status.set("⚠ Ollama has no chat models. Try:  ollama pull gemma4:e4b")
        for agent in AGENTS:
            self.model_boxes[agent]["values"] = names
            current = self.model_vars[agent].get()
            if names and current not in names:
                self.model_vars[agent].set(DEFAULT_MODEL if DEFAULT_MODEL in names else names[0])
        if names:
            self.status.set(f"{len(names)} Ollama models found. Pick a model for each agent and a goal, "
                            "then Start the team.")
        self.draw_diagram()

    # --- running ------------------------------------------------------------
    def start(self):
        goal = self.goal_var.get().strip()
        models = {a: self.model_vars[a].get() for a in AGENTS}
        if not goal:
            messagebox.showinfo("Agent Team", "Type or pick a goal first.")
            return
        if not all(models.values()):
            messagebox.showinfo("Agent Team", "Pick a model for every agent (is Ollama running?).")
            return
        for w in (self.plan_text, self.code_text, self.conv):
            w.delete("1.0", "end")
        self.tree.delete(*self.tree.get_children())
        self.code_frame.configure(text="Code")
        self.messages, self.round, self.finished = 0, 0, None
        self.busy_since.clear()
        self.box_state = {name: "idle" for name in BOXES}
        self.try_btn.configure(state="disabled")
        self.try_label.configure(text="(finish a run first)")
        self.try_result.configure(text="")
        self.stop_event.clear()
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.status.set("The team is working…")
        self.draw_diagram()
        run = TeamRun(goal, models, self.llm, self.q, self.stop_event)
        self.worker = threading.Thread(target=run.run, daemon=True)
        self.worker.start()

    def stop(self):
        self.stop_event.set()
        self.status.set("Stopping after the current answer…")

    def write_conv(self, who, text, header=None):
        if header:
            self.conv.insert("end", header + "  ", who)
            self.conv.insert("end", text + "\n\n")
        else:
            self.conv.insert("end", "⚙ " + text + "\n\n", "note")
        self.conv.see("end")

    def poll(self):
        try:
            while True:
                self.handle(self.q.get_nowait())
        except queue.Empty:
            pass
        self.after(50, self.poll)

    def handle(self, ev):
        kind = ev[0]
        if kind == "agent":
            _, name, state = ev
            self.box_state[name] = state
            if state == "busy":
                self.busy_since[name] = time.time()
                self.status.set(f"{name} is working…")
            else:
                self.busy_since.pop(name, None)
            self.draw_diagram()
        elif kind == "msg":
            _, src, dst, text, count = ev
            self.messages = count
            self.write_conv(src, text, f"{src} → {dst}")
            self.fly_dot(src, dst)
            self.draw_diagram()
        elif kind == "note":
            self.write_conv("note", ev[1])
        elif kind == "plan":
            self.plan_text.delete("1.0", "end")
            self.plan_text.insert("1.0", ev[1])
        elif kind == "signature":
            self.signature, self.n_params = ev[1], ev[2]
        elif kind == "code":
            _, code, label = ev
            self.code_text.delete("1.0", "end")
            self.code_text.insert("1.0", code)
            self.code_frame.configure(text=f"Code ({label})")
        elif kind == "tests":
            _, tests, fn = ev
            self.fn = fn
            self.tree.delete(*self.tree.get_children())
            for i, t in enumerate(tests):
                self.tree.insert("", "end", iid=str(i), tags=("pending",),
                                 values=(i + 1, call_text(fn, t["args"]), repr(t["expected"]), "", t["why"]))
        elif kind == "results":
            for i, r in enumerate(ev[1]):
                if not self.tree.exists(str(i)):
                    continue
                vals = list(self.tree.item(str(i), "values"))
                ok = r["status"] == "pass"
                vals[0] = f"{'✔' if ok else '✘'} {i + 1}"
                vals[3] = r["got"] if r["got"] is not None else (r["error"] or "")
                self.tree.item(str(i), values=vals, tags=("pass" if ok else "fail",))
        elif kind == "argue":
            i = ev[1]
            if self.tree.exists(str(i)):
                self.tree.item(str(i), tags=("argued",))
        elif kind == "test_update":
            _, i, t = ev
            if self.tree.exists(str(i)):
                vals = list(self.tree.item(str(i), "values"))
                vals[0], vals[2], vals[3], vals[4] = f"✎ {i + 1}", repr(t["expected"]), "", t["why"]
                self.tree.item(str(i), values=vals, tags=("pending",))
        elif kind == "round":
            self.round = ev[1]
            self.draw_diagram()
        elif kind == "done":
            self.on_done(ev[1])
        elif kind == "try":
            self.try_result.configure(text=ev[1])

    def on_done(self, info):
        self.finished = info
        self.busy_since.clear()
        self.box_state = {name: "idle" for name in BOXES}
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        s = info["stats"]
        extra = (f"{s['fix_rounds']} fix round(s), {info['messages']} messages, {info['seconds']} s; "
                 f"Tester sent back {s['sendbacks']}×; Fixer argued {s['argued']}× "
                 f"(Tester corrected {s['corrected']}, kept {s['kept']})")
        where = f"  Saved: {os.path.relpath(info['path'], BASE_DIR)}" if info["path"] else ""
        if info["outcome"] == "passed":
            self.status.set(f"✔ Done: all {info['n_tests']} tests passed. {extra}.{where}")
            self.write_conv("note", f"DONE: all tests passed. {extra}.{where}")
        elif info["outcome"] == "unfinished":
            self.status.set(f"✘ Out of rounds: not every test passes. {extra}.{where}")
            self.write_conv("note", f"Out of rounds. {extra}.{where}")
        else:
            self.status.set(f"Run ended: {info['outcome']}")
        if info["code"] and info["fn"]:
            self.try_btn.configure(state="normal")
            sig = getattr(self, "signature", info["fn"] + "(...)")
            self.try_label.configure(text=f"{sig}   input:")
        self.draw_diagram()

    def try_it(self):
        if not self.finished or not self.finished.get("code"):
            return
        code, fn = self.finished["code"], self.finished["fn"]
        args = parse_user_input(self.try_var.get(), self.finished["n_params"])
        self.try_result.configure(text="running…")

        def work():
            results, problems = evaluate(code, fn, [{"args": args}])
            r = results[0]
            out = r["got"] if r["got"] is not None else r["error"]
            self.q.put(("try", f"{call_text(fn, args)}  →  {out}"))
        threading.Thread(target=work, daemon=True).start()


if __name__ == "__main__":
    App().mainloop()
