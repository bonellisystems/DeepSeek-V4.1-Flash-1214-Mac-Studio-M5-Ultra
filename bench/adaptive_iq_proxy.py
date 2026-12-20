#!/usr/bin/env python3
"""[BETA — NOT BENCHMARKED YET] Opt-In Adaptive Test-Time Intelligence Sidecar Proxy for DeepSeek-V4.1 / mlx-serve.

Status: Experimental Wave 4 tool (unit-tested only; full benchmark verification is pending).

Zero-heavy-dependency (Python 3.12+ stdlib asyncio + optional sympy) OpenAI-compatible
sidecar proxy listening on `:8081` (default) and forwarding to upstream `mlx-serve`
(`--upstream http://127.0.0.1:8080`) with ZERO impact on direct `:8080` `d=1` traffic.

Endpoints:
  GET  /health               -> JSON status + live proxy telemetry counters
  GET  /v1/models            -> proxied from upstream
  POST /v1/chat/completions  -> opt-in adaptive test-time intelligence modes

Modes (selectable via `--mode`, HTTP header `X-Adaptive-Mode`, body `extra_body.adaptive_mode`,
or OpenAI model suffix `<model>-adaptive`):
  1. `passthrough`     - Transparent zero-overhead OpenAI forwarder.
  2. `deepconf`        - DeepConf confidence-gated shared-prefix parallel branching + online pruning:
                         Starts with pure C=1 streaming + `logprobs=True`. Tracks sliding-window
                         token confidence `C_group` (W=32) and rolling 16-gram repetition inside
                         reasoning. Confident non-looping responses return immediately with 1 upstream
                         call (zero latency overhead). Only when `C_group < --conf-threshold` or a
                         16-gram loop triggers does it fork K (`--branches 3..5`) shared-prefix
                         parallel upstream branches, cancel low-confidence/looping sibling streams
                         online (closing upstream sockets immediately), and aggregate surviving
                         answers via confidence-weighted majority vote.
  3. `adaptive`        - True mid-stream KV-forking DeepConf (`<model>-adaptive` strips suffix):
                         Starts with 1 solo streaming call (`logprobs=True`). If confidence stays
                         `>= --conf-threshold` and no 16-gram loop triggers inside reasoning, returns
                         immediately with 1 upstream call (`1.00x` cost). On low-confidence drop or
                         loop detection mid-stream inside `<think>` (or `reasoning_content`), closes
                         the solo stream immediately, captures the exact `reasoning_content` prefix
                         (trimming any looped tail if loop-triggered), and forks K parallel sibling
                         branches at that exact prefix via assistant-prefill (`continue_final_message=True`,
                         `add_generation_prompt=False`) for warm prefix-cache reuse, then re-attaches
                         the prefix, applies online sibling pruning, and runs `weighted_majority_vote`.
  4. `race-verify`     - Race-to-First-Verified + local CPU Python/JS/HTML/SymPy/JSON/AST micro-sandbox:
                         Launches K shared-prefix parallel branches concurrently; as each completes,
                         runs an isolated subprocess verifier (Python AST + embedded tests/doctests,
                         JavaScript/HTML/Three.js/WebGL syntax via `node --check`, JSON Schema /
                         tool-call schema validation, or SymPy boxed math sanity). First branch
                         passing verification returns immediately and cancels all remaining lanes.
  5. `belief-scaffold` - Zero-weight-change Theory-of-Mind / MuSR belief-state micro-scaffold
                         `(object -> true_loc, actor -> last_observed_loc)` + deterministic local
                         CPU Python/SymPy `<calc>...</calc>` calculator/verifier hook (< 5 ms).
  6. `searchevo`       - SearchEvo 4-layer evidence memory + anti-thrash redirect + verify-before-exit
                         wrapper + loop sanitizer + deterministic local CPU Python/SymPy calc hook.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import copy
import hashlib
import json
import logging
import math
import operator
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants & Patterns
# ---------------------------------------------------------------------------

VALID_MODES = ("passthrough", "deepconf", "adaptive", "race-verify", "belief-scaffold", "searchevo")
ADAPTIVE_MODEL_SUFFIX = "-adaptive"
DEFAULT_VERIFY_WORKERS = min(os.cpu_count() or 4, 16)
ALLOWED_ANE_COMPUTE_UNIT_NAME = "CPU_AND_NE"
logger = logging.getLogger("adaptive_iq_proxy")

BELIEF_SCAFFOLD_PROMPT = (
    "Reasoning Scaffold (Belief-State & Entity Tracking): Inside your reasoning, maintain an "
    "explicit chronological state ledger of the form `(object -> true_loc, actor -> last_observed_loc)` "
    "updated after every move, exit, entry, or private observation. Distinguish ground-truth state "
    "from each actor's possibly stale belief before selecting your final answer."
)

SEARCHEVO_MEMORY_HEADER = "[SearchEvo L1 Evidence Memory]"
SEARCHEVO_ANTI_THRASH_DIRECTIVE = (
    "[SearchEvo L2 Anti-Thrash] You repeated an identical tool call or reasoning loop that already "
    "failed or yielded no new evidence. Do NOT repeat it; synthesize a distinct hypothesis or tool call."
)
SEARCHEVO_VERIFY_BEFORE_EXIT_PROMPT = (
    "[SearchEvo L3 Verify-Before-Exit] Before finalizing, double-check every arithmetic step, "
    "edge case, and schema constraint against the observed evidence. If your prior draft has an "
    "error, correct it cleanly and output ONLY the verified final answer."
)
CALC_HOOK_INSTRUCTION = (
    "Local Deterministic Calculator: Whenever you need exact arithmetic or algebraic verification, "
    "you may emit `<calc>EXPRESSION</calc>` (e.g. `<calc>(17**3 - 5) / 4</calc>`) and the runtime "
    "will evaluate it deterministically on CPU and inject `<calc_result>VALUE</calc_result>`."
)

CALC_TAG_RE = re.compile(r"<calc>(.*?)</calc>", re.DOTALL | re.IGNORECASE)
CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
PY_EXPLICIT_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
JS_CODE_BLOCK_RE = re.compile(r"```(?:javascript|js|mjs|cjs)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
HTML_SCRIPT_RE = re.compile(r"<script\b([^>]*)>(.*?)</script\s*>", re.DOTALL | re.IGNORECASE)
HTML_SRC_ATTR_RE = re.compile(r"\bsrc\s*=", re.IGNORECASE)
HTML_TYPE_ATTR_RE = re.compile(r"""\btype\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""", re.IGNORECASE)
JS_MODULE_SYNTAX_RE = re.compile(r"^\s*(?:import\s+(?:[^(\s])|export\s+)", re.MULTILINE)
MCQ_RE = re.compile(
    r"(?:final\s+answer|the\s+answer|answer)\s*(?:is|:)\s*\(?([A-J])\)?\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Sliding-Window Logprob Confidence & Rolling 16-Gram Loop Guard
# ---------------------------------------------------------------------------


@dataclass
class SlidingWindowConfidence:
    """DeepConf sliding-window token confidence tracker (`C_group` over last `W` tokens)."""

    window: int = 32
    min_tokens_for_trigger: int = 8
    _recent: deque[float] = field(default_factory=deque)
    total_tokens: int = 0
    sum_conf: float = 0.0
    min_group_conf: float = 1.0
    last_group_conf: float = 1.0

    def update(self, logprob: float | None, top_logprobs: list[dict[str, Any]] | None = None) -> float:
        """Record one generated token's logprob and return current `C_group` in `[0.0, 1.0]`."""
        lp = logprob
        if lp is None and top_logprobs:
            first = top_logprobs[0]
            if isinstance(first, dict) and isinstance(first.get("logprob"), (int, float)):
                lp = float(first["logprob"])
        if lp is None:
            return self.last_group_conf
        # Convert natural log-probability in (-inf, 0] to probability in (0, 1].
        # If top_logprobs has multiple entries, blend chosen prob with top-k concentration
        # so high-entropy splits register lower confidence even if argmax looks moderate.
        chosen_p = math.exp(max(-30.0, min(0.0, float(lp))))
        if top_logprobs and len(top_logprobs) >= 2:
            probs = [
                math.exp(max(-30.0, min(0.0, float(item.get("logprob", -30.0)))))
                for item in top_logprobs
                if isinstance(item, dict)
            ]
            if len(probs) >= 2:
                margin = max(0.0, probs[0] - probs[1])
                conf = 0.7 * chosen_p + 0.3 * min(1.0, probs[0] + margin * 0.5)
            else:
                conf = chosen_p
        else:
            conf = chosen_p

        self._recent.append(conf)
        if len(self._recent) > self.window:
            self._recent.popleft()
        self.total_tokens += 1
        self.sum_conf += conf
        self.last_group_conf = sum(self._recent) / len(self._recent)
        if self.total_tokens >= self.min_tokens_for_trigger:
            if self.last_group_conf < self.min_group_conf:
                self.min_group_conf = self.last_group_conf
        return self.last_group_conf

    @property
    def ready(self) -> bool:
        return self.total_tokens >= self.min_tokens_for_trigger

    @property
    def mean_conf(self) -> float:
        return (self.sum_conf / self.total_tokens) if self.total_tokens > 0 else 1.0

    @property
    def vote_weight(self) -> float:
        if self.total_tokens == 0:
            return 0.5
        return max(0.01, 0.5 * self.min_group_conf + 0.5 * self.mean_conf)


@dataclass
class RollingNgramRepetitionGuard:
    """Rolling N-gram repetition detector (default N=16 inside `<think>` reasoning)."""

    n: int = 16
    repeat_limit: int = 3
    _tokens: list[str] = field(default_factory=list)
    _counts: Counter[tuple[str, ...]] = field(default_factory=Counter)
    tripped: bool = False
    tripped_ngram: tuple[str, ...] | None = None

    def feed(self, text: str) -> bool:
        """Feed incremental reasoning text; returns True once an N-gram repeats `>= repeat_limit` times."""
        if not text:
            return self.tripped
        pieces = re.findall(r"\S+", text)
        for tok in pieces:
            self._tokens.append(tok)
            if len(self._tokens) >= self.n:
                ng = tuple(self._tokens[-self.n :])
                self._counts[ng] += 1
                if self._counts[ng] >= self.repeat_limit:
                    self.tripped = True
                    self.tripped_ngram = ng
        return self.tripped


def trim_looped_tail(text: str, ngram: tuple[str, ...] | None) -> str:
    """Trim repeated loop tail starting at the 2nd occurrence of the tripped N-gram."""
    if not text or not ngram:
        return text
    matches = list(re.finditer(r"\S+", text))
    n = len(ngram)
    if len(matches) < 2 * n:
        return text
    toks = [m.group(0) for m in matches]
    target = list(ngram)
    occurrences: list[int] = []
    i = 0
    while i <= len(toks) - n:
        if toks[i : i + n] == target:
            occurrences.append(i)
            i += n
        else:
            i += 1
    if len(occurrences) >= 2:
        cut_pos = matches[occurrences[1]].start()
        return text[:cut_pos].rstrip()
    return text


# ---------------------------------------------------------------------------
# Answer Canonicalization & Confidence-Weighted Majority Vote
# ---------------------------------------------------------------------------


def _extract_braced_group(text: str, open_idx: int) -> tuple[str, int] | None:
    """Parse a balanced `{...}` group starting at `open_idx`, respecting backslash escapes."""
    if open_idx < 0 or open_idx >= len(text) or text[open_idx] != "{":
        return None
    depth = 1
    i = open_idx + 1
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n and text[i + 1] in ("{", "}", "\\"):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i], i
        i += 1
    return None


def extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last balanced `\\boxed{...}` in `text` (handles nested braces)."""
    raw = text or ""
    matches = list(re.finditer(r"\\boxed(?![A-Za-z])\s*\{", raw))
    if not matches:
        return None
    last = matches[-1]
    open_idx = last.end() - 1
    group = _extract_braced_group(raw, open_idx)
    if group is None:
        return None
    return group[0].strip()


def _skip_ws(text: str, i: int) -> int:
    while i < len(text) and text[i].isspace():
        i += 1
    return i


def _rewrite_latex_math(expr: str) -> str:
    """Normalize common LaTeX math (including nested `\\frac`, `\\sqrt`, `\\text`) to Python/SymPy syntax."""
    s = (expr or "").strip()
    s = s.replace("\u2212", "-").replace("\u00d7", "*").replace("\u00f7", "/").replace("\u03c0", "pi").replace("\u221a", "sqrt")
    s = s.replace("$", "")
    for token in (r"\left", r"\right", r"\displaystyle", r"\quad", r"\qquad", r"\,", r"\;", r"\!", r"\ "):
        s = s.replace(token, "")
    s = s.replace(r"\cdot", "*").replace(r"\times", "*").replace(r"\div", "/")
    s = s.replace(r"\pi", "pi").replace(r"\infty", "oo")
    s = s.replace(r"\{", "(").replace(r"\}", ")")

    # Iteratively expand brace-balanced LaTeX commands so nested expressions resolve cleanly.
    for _ in range(8):
        out: list[str] = []
        i = 0
        changed = False
        n = len(s)
        while i < n:
            if s[i] == "\\":
                m = re.match(r"\\([A-Za-z]+)", s[i:])
                if m:
                    cmd = m.group(1)
                    j = _skip_ws(s, i + len(m.group(0)))
                    if cmd in ("frac", "dfrac", "tfrac") and j < n and s[j] == "{":
                        g1 = _extract_braced_group(s, j)
                        if g1 is not None:
                            k = _skip_ws(s, g1[1] + 1)
                            if k < n and s[k] == "{":
                                g2 = _extract_braced_group(s, k)
                                if g2 is not None:
                                    out.append(f"(({g1[0]})/({g2[0]}))")
                                    i = g2[1] + 1
                                    changed = True
                                    continue
                    elif cmd == "sqrt":
                        root_expr: str | None = None
                        k = j
                        if k < n and s[k] == "[":
                            end_br = s.find("]", k + 1)
                            if end_br != -1:
                                root_expr = s[k + 1 : end_br].strip()
                                k = _skip_ws(s, end_br + 1)
                        if k < n and s[k] == "{":
                            g = _extract_braced_group(s, k)
                            if g is not None:
                                if root_expr:
                                    out.append(f"(({g[0]})**(1/({root_expr})))")
                                else:
                                    out.append(f"sqrt({g[0]})")
                                i = g[1] + 1
                                changed = True
                                continue
                    elif cmd in ("text", "mathrm", "mathbf", "operatorname") and j < n and s[j] == "{":
                        g = _extract_braced_group(s, j)
                        if g is not None:
                            out.append(g[0].strip())
                            i = g[1] + 1
                            changed = True
                            continue
            out.append(s[i])
            i += 1
        s = "".join(out)
        if not changed:
            break

    s = s.replace("^", "**")
    s = s.replace("{", "(").replace("}", ")")
    s = s.strip().rstrip(".,;")
    # Insert safe implicit multiplication: `2x` -> `2*x`, `2(x+1)` -> `2*(x+1)`, `)(` -> `)*(`
    s = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?=[A-Za-z(])(?!([eE][+-]?\d))", r"\1*", s)
    s = re.sub(r"(\))\s*(?=[A-Za-z0-9(])", r"\1*", s)
    return s.strip()


def _split_top_level_equation(expr: str) -> tuple[str, str] | None:
    """Split on a single top-level `=` (ignoring `==`, `!=`, `<=`, `>=`, and nested delimiters)."""
    depth = 0
    eq_positions: list[int] = []
    n = len(expr)
    for i, ch in enumerate(expr):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "=" and depth == 0:
            prev_ch = expr[i - 1] if i > 0 else ""
            next_ch = expr[i + 1] if i + 1 < n else ""
            if prev_ch in ("=", "!", "<", ">") or next_ch == "=":
                continue
            eq_positions.append(i)
    if len(eq_positions) != 1:
        return None
    pos = eq_positions[0]
    return expr[:pos].strip(), expr[pos + 1 :].strip()


def _delimiters_balanced(s: str) -> bool:
    stack: list[str] = []
    pairs = {"{": "}", "(": ")", "[": "]"}
    closing = set(pairs.values())
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s) and s[i + 1] in ("{", "}", "\\"):
            i += 2
            continue
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in closing:
            if not stack or stack.pop() != ch:
                return False
        i += 1
    return not stack


def _format_fraction_canon(val: Fraction) -> str:
    if val.denominator == 1:
        return str(val.numerator)
    return f"{val.numerator}/{val.denominator}"


def _exact_sqrt_if_rational(val: Fraction | float | int) -> Fraction | float:
    if isinstance(val, int):
        val = Fraction(val, 1)
    if isinstance(val, Fraction):
        if val < 0:
            raise ValueError("sqrt of negative number")
        num_r = math.isqrt(val.numerator)
        den_r = math.isqrt(val.denominator)
        if num_r * num_r == val.numerator and den_r * den_r == val.denominator:
            return Fraction(num_r, den_r)
        return math.sqrt(float(val))
    if val < 0:
        raise ValueError("sqrt of negative number")
    return math.sqrt(float(val))


def _eval_fraction_ast(node: ast.AST, *, allow_float_fallback: bool = True) -> Fraction | float:
    """Safely evaluate arithmetic AST using exact `fractions.Fraction` wherever possible."""
    if isinstance(node, ast.Expression):
        return _eval_fraction_ast(node.body, allow_float_fallback=allow_float_fallback)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        if isinstance(node.value, int):
            return Fraction(node.value, 1)
        if not math.isfinite(node.value):
            raise ValueError("non-finite literal")
        return Fraction(str(node.value))
    if isinstance(node, ast.Name):
        if node.id == "pi" and allow_float_fallback:
            return math.pi
        if node.id == "e" and allow_float_fallback:
            return math.e
        raise ValueError(f"symbolic identifier: {node.id}")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
        operand = _eval_fraction_ast(node.operand, allow_float_fallback=allow_float_fallback)
        return _SAFE_UNARYOPS[type(node.op)](operand)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left = _eval_fraction_ast(node.left, allow_float_fallback=allow_float_fallback)
        right = _eval_fraction_ast(node.right, allow_float_fallback=allow_float_fallback)
        if isinstance(node.op, ast.Pow):
            if isinstance(right, Fraction) and right.denominator == 1 and abs(right.numerator) <= 200:
                if left == 0 and right.numerator < 0:
                    raise ZeroDivisionError("0 to negative power")
                return left ** right.numerator
            if isinstance(right, Fraction) and right == Fraction(1, 2):
                res = _exact_sqrt_if_rational(left)
                if not allow_float_fallback and not isinstance(res, Fraction):
                    raise ValueError("irrational sqrt")
                return res
            if not allow_float_fallback:
                raise ValueError("non-integer exponent")
            rf = float(right)
            if abs(rf) > 200:
                raise ValueError("exponent too large")
            val = float(left) ** rf
            if not math.isfinite(val):
                raise ValueError("non-finite power")
            return val
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError("division by zero")
            if isinstance(left, Fraction) and isinstance(right, Fraction):
                return left / right
            return float(left) / float(right)
        if isinstance(node.op, ast.FloorDiv):
            if right == 0:
                raise ZeroDivisionError("division by zero")
            if isinstance(left, Fraction) and isinstance(right, Fraction):
                return Fraction(left // right, 1)
            return Fraction(int(float(left) // float(right)), 1)
        if isinstance(node.op, ast.Mod):
            if right == 0:
                raise ZeroDivisionError("modulo by zero")
            if isinstance(left, Fraction) and isinstance(right, Fraction):
                return left % right
            return float(left) % float(right)
        if isinstance(left, Fraction) and isinstance(right, Fraction):
            return _SAFE_BINOPS[type(node.op)](left, right)
        if not allow_float_fallback:
            raise ValueError("non-rational operand")
        val = _SAFE_BINOPS[type(node.op)](float(left), float(right))
        if not math.isfinite(val):
            raise ValueError("non-finite result")
        return val
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn_name = node.func.id
        args = [_eval_fraction_ast(a, allow_float_fallback=allow_float_fallback) for a in node.args]
        if fn_name == "sqrt" and len(args) == 1:
            res = _exact_sqrt_if_rational(args[0])
            if not allow_float_fallback and not isinstance(res, Fraction):
                raise ValueError("irrational sqrt")
            return res
        if fn_name == "abs" and len(args) == 1:
            return abs(args[0])
        if fn_name == "factorial" and len(args) == 1 and isinstance(args[0], Fraction) and args[0].denominator == 1:
            if args[0].numerator < 0 or args[0].numerator > 2000:
                raise ValueError("factorial out of bounds")
            return Fraction(math.factorial(args[0].numerator), 1)
        if fn_name in ("gcd", "lcm") and all(isinstance(a, Fraction) and a.denominator == 1 for a in args):
            ints = [a.numerator for a in args]
            return Fraction(getattr(math, fn_name)(*ints), 1)
        if allow_float_fallback and fn_name in _SAFE_FUNCS:
            fval = float(_SAFE_FUNCS[fn_name](*(float(a) for a in args)))
            if not math.isfinite(fval):
                raise ValueError("non-finite function result")
            return fval
    raise ValueError(f"unsupported math node: {type(node).__name__}")


def _get_sympy() -> Any | None:
    try:
        import sympy  # type: ignore

        return sympy
    except Exception:
        return None


def _try_exact_or_float_eval(norm_expr: str) -> tuple[str, Fraction | float] | None:
    if not norm_expr or len(norm_expr) > 512:
        return None
    try:
        tree = ast.parse(norm_expr, mode="eval")
    except SyntaxError:
        return None
    try:
        val = _eval_fraction_ast(tree, allow_float_fallback=True)
    except ZeroDivisionError:
        raise
    except Exception:
        return None
    if isinstance(val, Fraction):
        return "exact", val
    if isinstance(val, float) and math.isfinite(val):
        # Snap near-integer float outputs only when extremely close (avoiding masking real residuals).
        return "float", val
    return None


def _try_sympy_simplify(norm_expr: str) -> Any | None:
    sympy = _get_sympy()
    if sympy is None:
        return None
    try:
        val = sympy.sympify(norm_expr, evaluate=True)
        if val is None or val in (sympy.nan, sympy.zoo, sympy.oo, -sympy.oo):
            return None
        return sympy.simplify(val)
    except Exception:
        return None


def canonical_math_key(expr: str) -> str:
    """Canonicalize numeric/algebraic math expressions for equivalence clustering."""
    raw = (expr or "").strip()
    if not raw:
        return ""
    norm = _rewrite_latex_math(raw)
    eq = _split_top_level_equation(norm)
    if eq is not None:
        lhs, rhs = eq
        lhs_k = canonical_math_key(lhs)
        rhs_k = canonical_math_key(rhs)
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", lhs):
            return f"{lhs}={rhs_k}"
        if lhs_k == rhs_k:
            return rhs_k
        return f"{lhs_k}={rhs_k}"

    try:
        ev = _try_exact_or_float_eval(norm)
    except ZeroDivisionError:
        return re.sub(r"\s+", "", raw)
    if ev is not None:
        kind, val = ev
        if kind == "exact" and isinstance(val, Fraction):
            return _format_fraction_canon(val)
        if kind == "float" and isinstance(val, float):
            return f"FLOAT:{val:.12g}"

    sym = _try_sympy_simplify(norm)
    if sym is not None:
        sym_str = re.sub(r"\s+", "", str(sym))
        # Preserve exact numeric equality if sympy simplified to a Rational/Integer/Float
        if re.fullmatch(r"-?\d+(/\d+)?", sym_str):
            return sym_str
        return sym_str

    return re.sub(r"\s+", "", raw)


def math_expressions_equivalent(expr_a: str, expr_b: str) -> bool:
    """Return True iff `expr_a` and `expr_b` are algebraically or numerically equivalent."""
    a = (expr_a or "").strip()
    b = (expr_b or "").strip()
    if not a or not b:
        return False
    ka = canonical_math_key(a)
    kb = canonical_math_key(b)
    if ka == kb:
        return True

    na = _rewrite_latex_math(a)
    nb = _rewrite_latex_math(b)
    eq_a = _split_top_level_equation(na)
    eq_b = _split_top_level_equation(nb)
    if eq_a is not None and eq_b is not None:
        return math_expressions_equivalent(eq_a[0], eq_b[0]) and math_expressions_equivalent(eq_a[1], eq_b[1])
    if (eq_a is None) != (eq_b is None):
        return False

    try:
        eva = _try_exact_or_float_eval(na)
        evb = _try_exact_or_float_eval(nb)
    except ZeroDivisionError:
        return False
    if eva is not None and evb is not None:
        if isinstance(eva[1], Fraction) and isinstance(evb[1], Fraction):
            return eva[1] == evb[1]
        return math.isclose(float(eva[1]), float(evb[1]), rel_tol=1e-9, abs_tol=1e-12)

    sympy = _get_sympy()
    if sympy is not None:
        try:
            sa = sympy.sympify(na, evaluate=True)
            sb = sympy.sympify(nb, evaluate=True)
            diff = sympy.simplify(sa - sb)
            if diff == 0:
                return True
            if hasattr(diff, "equals") and diff.equals(0) is True:
                return True
        except Exception:
            pass
    return False


def cluster_math_answers(answers: list[str]) -> list[list[int]]:
    """Group indices of algebraically equivalent math answers into clusters."""
    clusters: list[list[int]] = []
    reps: list[str] = []
    for idx, ans in enumerate(answers):
        placed = False
        for c_idx, rep in enumerate(reps):
            if math_expressions_equivalent(ans, rep):
                clusters[c_idx].append(idx)
                placed = True
                break
        if not placed:
            reps.append(ans)
            clusters.append([idx])
    return clusters


def verify_math_candidate(expr_or_text: str, *, require_boxed: bool = False) -> tuple[bool, str]:
    """Verify a math candidate (`\\boxed{...}` or raw expression) with exact Fraction/AST + optional SymPy.

    Checks delimiter balance, invalid sentinels (`NaN`/`zoo`/`inf`), division by zero, and
    explicit `lhs = rhs` residuals without crashing on malformed expressions.
    """
    raw = (expr_or_text or "").strip()
    boxed = extract_last_boxed(raw)
    if boxed is not None:
        expr = boxed
    elif require_boxed:
        return False, "missing balanced \\boxed{...} answer"
    else:
        expr = raw

    if not expr or expr.lower() in ("nan", "zoo", "none", "error", "unknown", "inf", "-inf", "+inf", "undefined"):
        return False, f"invalid math candidate: {expr!r}"
    if not _delimiters_balanced(expr):
        return False, f"unbalanced delimiters in math candidate: {expr!r}"

    norm = _rewrite_latex_math(expr)
    if not norm:
        return False, "empty normalized math expression"

    eq = _split_top_level_equation(norm)
    if eq is not None:
        lhs, rhs = eq
        if not lhs or not rhs:
            return False, f"malformed math equation: {expr!r}"
        # Variable solution assignment like `x = 1/2`: verify RHS is valid and finite.
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", lhs):
            ok_rhs, detail_rhs = verify_math_candidate(rhs, require_boxed=False)
            if not ok_rhs:
                return False, f"invalid equation rhs for {lhs}: {detail_rhs}"
            return True, f"math assignment verified: {lhs}={canonical_math_key(rhs)}"
        try:
            ev_l = _try_exact_or_float_eval(lhs)
            ev_r = _try_exact_or_float_eval(rhs)
        except ZeroDivisionError:
            return False, f"division by zero in equation: {expr!r}"
        if ev_l is not None and ev_r is not None:
            if isinstance(ev_l[1], Fraction) and isinstance(ev_r[1], Fraction):
                residual = ev_l[1] - ev_r[1]
                if residual == 0:
                    return True, f"math equation verified (residual=0): {_format_fraction_canon(ev_r[1])}"
                return False, f"equation residual nonzero: {ev_l[1]} != {ev_r[1]}"
            f_res = abs(float(ev_l[1]) - float(ev_r[1]))
            if math.isclose(float(ev_l[1]), float(ev_r[1]), rel_tol=1e-9, abs_tol=1e-12):
                return True, f"math equation verified (residual={f_res:.2e})"
            return False, f"equation residual nonzero: diff={f_res:.3g}"
        sympy = _get_sympy()
        if sympy is not None:
            try:
                sl = sympy.sympify(lhs, evaluate=True)
                sr = sympy.sympify(rhs, evaluate=True)
                diff = sympy.simplify(sl - sr)
                if diff == 0 or (hasattr(diff, "equals") and diff.equals(0) is True):
                    return True, "SYMPY_EQ_OK:residual=0"
                if not diff.free_symbols:
                    return False, f"sympy equation residual nonzero: {diff}"
                return True, f"SYMPY_EQ_OPEN:{lhs}={rhs}"
            except Exception as exc:
                return False, f"malformed math equation: {exc}"
        return True, f"MATH_EQ_SYNTAX_OK:{norm}"

    try:
        ev = _try_exact_or_float_eval(norm)
    except ZeroDivisionError:
        return False, f"division by zero in math candidate: {expr!r}"
    if ev is not None:
        kind, val = ev
        if kind == "exact" and isinstance(val, Fraction):
            return True, f"MATH_EXACT_OK:{_format_fraction_canon(val)}"
        return True, f"MATH_FLOAT_OK:{float(val):.12g}"

    sympy = _get_sympy()
    if sympy is not None:
        try:
            val = sympy.sympify(norm, evaluate=True)
            if val is None or val in (sympy.nan, sympy.zoo, sympy.oo, -sympy.oo):
                return False, f"invalid sympy value: {val!r}"
            return True, f"SYMPY_OK:{sympy.simplify(val)}"
        except Exception as exc:
            return False, f"SYMPY_ERR:{exc}"

    return True, f"MATH_SYNTAX_OK:{norm}"


def canonical_answer_key(content: str, tool_calls: list[dict[str, Any]] | None = None) -> str:
    """Derive a deterministic canonical answer key for majority-vote aggregation."""
    if tool_calls:
        norm_calls = []
        for tc in tool_calls:
            fn = tc.get("function") or {}
            name = str(fn.get("name", ""))
            raw_args = fn.get("arguments", "{}")
            try:
                parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                canon_args = json.dumps(parsed, sort_keys=True, ensure_ascii=False)
            except Exception:
                canon_args = str(raw_args).strip()
            norm_calls.append((name, canon_args))
        return "TOOLS:" + json.dumps(norm_calls, ensure_ascii=False)

    text = (content or "").strip()
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return "BOXED:" + canonical_math_key(boxed)

    # Check JSON object/array answers
    if (text.startswith("{") and text.endswith("}")) or (text.startswith("[") and text.endswith("]")):
        try:
            return "JSON:" + json.dumps(json.loads(text), sort_keys=True, ensure_ascii=False)
        except Exception:
            pass

    mcq = list(MCQ_RE.finditer(text))
    if mcq:
        return "MCQ:" + mcq[-1].group(1).upper()

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    tail = lines[-1] if lines else ""
    return "TEXT:" + re.sub(r"\s+", " ", tail).strip().lower()


@dataclass
class BranchResult:
    branch_id: int
    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = "stop"
    model: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    confidence: SlidingWindowConfidence = field(default_factory=SlidingWindowConfidence)
    loop_guard: RollingNgramRepetitionGuard = field(default_factory=RollingNgramRepetitionGuard)
    pruned_online: bool = False
    prune_reason: str = ""
    verified: bool | None = None
    verify_detail: str = ""
    ane_score: float | None = None
    error: str = ""
    elapsed_s: float = 0.0

    def to_openai_response(self, req_model: str, adaptive_meta: dict[str, Any] | None = None) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.reasoning_content:
            msg["reasoning_content"] = self.reasoning_content
        if self.tool_calls:
            msg["tool_calls"] = self.tool_calls
        resp: dict[str, Any] = {
            "id": f"chatcmpl-adaptive-{int(time.time() * 1000)}-{self.branch_id}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model or req_model,
            "choices": [
                {
                    "index": 0,
                    "message": msg,
                    "finish_reason": self.finish_reason or "stop",
                }
            ],
            "usage": self.usage or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }
        if adaptive_meta is not None:
            resp["adaptive_meta"] = adaptive_meta
        return resp


def weighted_majority_vote(branches: list[BranchResult]) -> tuple[BranchResult, dict[str, Any]]:
    """Aggregate branches via confidence-weighted majority vote (preferring verified, non-pruned branches)."""
    eligible = [b for b in branches if not b.error and not b.pruned_online]
    if not eligible:
        eligible = [b for b in branches if not b.error]
    if not eligible:
        raise RuntimeError("No completed branches available for majority vote")

    clusters: dict[str, list[BranchResult]] = {}
    boxed_reps: dict[str, str] = {}
    weights: dict[str, float] = {}
    for b in eligible:
        key = canonical_answer_key(b.content, b.tool_calls)
        if key.startswith("BOXED:") and key not in clusters:
            raw_boxed = extract_last_boxed(b.content) or key[6:]
            for existing_key, existing_expr in boxed_reps.items():
                if math_expressions_equivalent(raw_boxed, existing_expr):
                    key = existing_key
                    break
            else:
                boxed_reps[key] = raw_boxed
        elif key.startswith("BOXED:") and key not in boxed_reps:
            boxed_reps[key] = extract_last_boxed(b.content) or key[6:]
        clusters.setdefault(key, []).append(b)
        w = b.confidence.vote_weight
        if b.verified is True:
            w *= 2.0
        elif b.verified is False:
            w *= 0.25
        if b.ane_score is not None and math.isfinite(b.ane_score):
            w *= 0.5 + max(0.0, min(1.0, b.ane_score))
        if b.loop_guard.tripped:
            w *= 0.1
        weights[key] = weights.get(key, 0.0) + w

    winning_key = max(weights.keys(), key=lambda k: (weights[k], len(clusters[k])))
    winner = max(clusters[winning_key], key=lambda b: (b.verified is True, b.confidence.vote_weight))
    meta = {
        "winning_key": winning_key,
        "cluster_weights": {k: round(v, 4) for k, v in weights.items()},
        "eligible_branches": len(eligible),
        "total_branches": len(branches),
        "winner_branch_id": winner.branch_id,
        "winner_c_min_group": round(winner.confidence.min_group_conf, 4),
        "winner_c_mean": round(winner.confidence.mean_conf, 4),
    }
    return winner, meta


# ---------------------------------------------------------------------------
# Deterministic Local CPU Python / SymPy Calculator (< 5 ms, zero GPU)
# ---------------------------------------------------------------------------

_SAFE_BINOPS: dict[type[ast.AST], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARYOPS: dict[type[ast.AST], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "gcd": math.gcd,
    "lcm": math.lcm,
    "factorial": math.factorial,
    "comb": math.comb,
    "perm": math.perm,
    "isqrt": math.isqrt,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
}
_SAFE_CONSTS: dict[str, Any] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def _eval_safe_ast(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_safe_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, complex)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
        return _SAFE_CONSTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
        return _SAFE_UNARYOPS[type(node.op)](_eval_safe_ast(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left = _eval_safe_ast(node.left)
        right = _eval_safe_ast(node.right)
        if isinstance(node.op, ast.Pow) and isinstance(right, (int, float)) and abs(right) > 10000:
            raise ValueError("Exponent too large for fast calculator")
        return _SAFE_BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.Tuple):
        return tuple(_eval_safe_ast(e) for e in node.elts)
    if isinstance(node, ast.List):
        return [_eval_safe_ast(e) for e in node.elts]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        fn = _SAFE_FUNCS[node.func.id]
        args = [_eval_safe_ast(a) for a in node.args]
        if node.func.id == "factorial" and args and isinstance(args[0], int) and args[0] > 5000:
            raise ValueError("Factorial argument too large")
        return fn(*args)
    raise ValueError(f"Unsupported expression node: {type(node).__name__}")


def eval_local_calc(expr: str) -> tuple[bool, str, float]:
    """Evaluate an arithmetic or symbolic expression deterministically on CPU (< 5 ms fast path).

    Returns `(ok, result_str, elapsed_ms)`.
    """
    t0 = time.perf_counter()
    cleaned = expr.strip()
    if not cleaned or len(cleaned) > 512:
        return False, "invalid expression length", (time.perf_counter() - t0) * 1000.0
    try:
        tree = ast.parse(cleaned, mode="eval")
        val = _eval_safe_ast(tree)
        if isinstance(val, float) and val.is_integer() and abs(val) < 1e15:
            out = str(int(val))
        else:
            out = str(val)
        return True, out, (time.perf_counter() - t0) * 1000.0
    except Exception:
        pass

    # Symbolic / exact rational fallback via SymPy if installed
    try:
        import sympy  # type: ignore

        sym_val = sympy.simplify(sympy.sympify(cleaned, evaluate=True))
        return True, str(sym_val), (time.perf_counter() - t0) * 1000.0
    except Exception as exc:
        return False, f"calc error: {exc}", (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# Isolated CPU Micro-Sandbox Verifiers (Python AST+Tests, JSON Schema, SymPy)
# ---------------------------------------------------------------------------


def _validate_json_value_against_schema(val: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Zero-dep JSON Schema subset validator (type, required, properties, items, enum)."""
    errors: list[str] = []
    if not isinstance(schema, dict):
        return errors
    if "enum" in schema and isinstance(schema["enum"], list):
        if val not in schema["enum"]:
            errors.append(f"{path}: {val!r} not in enum {schema['enum']!r}")
    want_type = schema.get("type")
    if isinstance(want_type, list):
        want_types = want_type
    elif isinstance(want_type, str):
        want_types = [want_type]
    else:
        want_types = []

    def _matches(v: Any, t: str) -> bool:
        if t == "null":
            return v is None
        if t == "boolean":
            return isinstance(v, bool)
        if t == "integer":
            return isinstance(v, int) and not isinstance(v, bool)
        if t == "number":
            return isinstance(v, (int, float)) and not isinstance(v, bool)
        if t == "string":
            return isinstance(v, str)
        if t == "array":
            return isinstance(v, list)
        if t == "object":
            return isinstance(v, dict)
        return True

    if want_types and not any(_matches(val, t) for t in want_types):
        errors.append(f"{path}: expected type {want_types}, got {type(val).__name__}")
        return errors

    if isinstance(val, dict):
        for req_key in schema.get("required") or []:
            if req_key not in val:
                errors.append(f"{path}: missing required key {req_key!r}")
        props = schema.get("properties")
        if isinstance(props, dict):
            for k, sub_schema in props.items():
                if k in val and isinstance(sub_schema, dict):
                    errors.extend(_validate_json_value_against_schema(val[k], sub_schema, f"{path}.{k}"))
    elif isinstance(val, list):
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(val):
                errors.extend(_validate_json_value_against_schema(item, item_schema, f"{path}[{idx}]"))
    return errors


def verify_json_or_tools(branch: BranchResult, request_body: dict[str, Any]) -> tuple[bool | None, str]:
    """Verify JSON `response_format` or OpenAI `tools` schema conformance."""
    rf = request_body.get("response_format")
    if isinstance(rf, dict) and rf.get("type") in ("json_object", "json_schema"):
        raw = (branch.content or "").strip()
        # Strip accidental markdown json fences for diagnostic clarity; strict JSON fails if fenced
        try:
            parsed = json.loads(raw)
        except Exception as exc:
            return False, f"json parse failed: {exc}"
        if rf.get("type") == "json_schema":
            schema = (rf.get("json_schema") or {}).get("schema")
            if isinstance(schema, dict):
                errs = _validate_json_value_against_schema(parsed, schema)
                if errs:
                    return False, "json_schema failed: " + "; ".join(errs[:3])
        return True, "json_schema verified"

    tools = request_body.get("tools")
    if isinstance(tools, list) and tools and branch.tool_calls:
        by_name: dict[str, dict[str, Any]] = {}
        for t in tools:
            if not isinstance(t, dict):
                continue
            fn = t.get("function") if isinstance(t.get("function"), dict) else t
            if isinstance(fn.get("name"), str):
                by_name[fn["name"]] = fn
        for tc in branch.tool_calls:
            fn = tc.get("function") or {}
            name = fn.get("name", "")
            if name not in by_name:
                return False, f"undeclared tool {name!r}"
            raw_args = fn.get("arguments", "{}")
            try:
                args_obj = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except Exception as exc:
                return False, f"invalid tool args JSON for {name}: {exc}"
            if not isinstance(args_obj, dict):
                return False, f"tool args for {name} must be JSON object"
            params_schema = by_name[name].get("parameters")
            if isinstance(params_schema, dict):
                errs = _validate_json_value_against_schema(args_obj, params_schema, f"tool:{name}")
                if errs:
                    return False, "tool schema failed: " + "; ".join(errs[:3])
        return True, f"tool_calls ({len(branch.tool_calls)}) schema verified"

    return None, "no json/tool schema applicable"


def _extract_python_code(text: str) -> str | None:
    blocks = CODE_BLOCK_RE.findall(text or "")
    if blocks:
        return "\n\n".join(b.strip() for b in blocks if b.strip())
    stripped = (text or "").strip()
    if stripped.startswith(("def ", "class ", "import ", "from ")):
        return stripped
    return None


def _extract_prompt_tests(messages: list[dict[str, Any]]) -> tuple[list[str], bool]:
    """Extract embedded `assert ...` lines or doctest markers from user prompts."""
    user_text = "\n".join(
        str(m.get("content") or "")
        for m in messages
        if isinstance(m, dict) and m.get("role") == "user"
    )
    asserts = [
        ln.strip()
        for ln in user_text.splitlines()
        if ln.strip().startswith("assert ")
    ]
    has_doctest = ">>>" in user_text
    return asserts, has_doctest


def _run_python_sandbox_sync(code: str, prompt_asserts: list[str], run_doctest: bool, timeout_s: float) -> tuple[bool, str]:
    """Execute Python AST check + optional prompt asserts/doctests in an isolated subprocess."""
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return False, f"python syntax error: {exc}"

    harness = [
        "import ast, doctest, sys",
        f"CODE = {code!r}",
        "ns = {}",
        "exec(compile(CODE, '<candidate>', 'exec'), ns)",
    ]
    if prompt_asserts:
        harness.append(f"TESTS = {chr(10).join(prompt_asserts)!r}")
        harness.append("exec(compile(TESTS, '<prompt_tests>', 'exec'), ns)")
    if run_doctest:
        harness.extend(
            [
                "import types",
                "m = types.ModuleType('candidate_mod')",
                "m.__dict__.update(ns)",
                "res = doctest.testmod(m, verbose=False)",
                "if res.failed > 0: sys.exit(2)",
            ]
        )
    harness.append("print('PY_SANDBOX_OK')")
    script = "\n".join(harness)
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={"PATH": os.environ.get("PATH", ""), "PYTHONNOUSERSITE": "1"},
        )
    except subprocess.TimeoutExpired:
        return False, f"python sandbox timed out after {timeout_s:.1f}s"
    if proc.returncode == 0 and "PY_SANDBOX_OK" in proc.stdout:
        kind = "ast+asserts" if prompt_asserts else ("ast+doctest" if run_doctest else "ast+exec")
        return True, f"python {kind} verified"
    err_tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:]
    return False, f"python sandbox failed (rc={proc.returncode}): {err_tail[0] if err_tail else 'error'}"


def _run_sympy_math_sandbox_sync(boxed: str, timeout_s: float) -> tuple[bool, str]:
    """Validate a `\\boxed{...}` math answer (exact Fraction/AST + optional SymPy, zero GPU)."""
    del timeout_s  # Exact/SymPy in-thread verifier enforces strict exponent/factorial bounds.
    return verify_math_candidate(boxed, require_boxed=False)


# ---------------------------------------------------------------------------
# ANE-Only CoreML Neural Scorer Hook (strictly `CPU_AND_NE`, 0.0% GPU usage)
# ---------------------------------------------------------------------------


def resolve_ane_compute_unit(ct_module: Any | None = None) -> Any:
    """Resolve `coremltools.ComputeUnit.CPU_AND_NE` strictly (never `.ALL` or `.CPU_AND_GPU`)."""
    if ct_module is None:
        import coremltools as ct_module  # type: ignore
    cu_enum = getattr(ct_module, "ComputeUnit", None)
    cu = getattr(cu_enum, ALLOWED_ANE_COMPUTE_UNIT_NAME, None)
    if cu is None:
        raise RuntimeError(f"coremltools.ComputeUnit.{ALLOWED_ANE_COMPUTE_UNIT_NAME} unavailable")
    for forbidden_name in ("ALL", "CPU_AND_GPU"):
        forbidden_val = getattr(cu_enum, forbidden_name, None)
        if forbidden_val is not None and cu == forbidden_val:
            raise RuntimeError(f"Refusing GPU-contending compute unit: {forbidden_name}")
    return cu


class AneScorer:
    """Optional CoreML candidate scorer strictly pinned to `ct.ComputeUnit.CPU_AND_NE`.

    Zero-overhead no-op when `model_path` is unset (`None` or empty string).
    Never uses `ct.ComputeUnit.ALL` or `CPU_AND_GPU`, guaranteeing 0.0% GPU contention.
    """

    def __init__(self, model_path: str | None = None) -> None:
        self.model_path: str | None = str(model_path).strip() if model_path else None
        self.enabled: bool = False
        self.compute_unit: Any = None
        self.compute_unit_name: str | None = None
        self.load_error: str = ""
        self._model: Any = None
        self._load_attempted: bool = False
        if self.model_path:
            self._validate_and_load()

    def _validate_and_load(self) -> None:
        self._load_attempted = True
        assert self.model_path is not None
        p = Path(self.model_path)
        if p.suffix.lower() not in (".mlpackage", ".mlmodelc"):
            self.load_error = f"ANE scorer path must end with .mlpackage or .mlmodelc: {p}"
            logger.warning("%s", self.load_error)
            return
        if not p.exists():
            self.load_error = f"ANE scorer model path does not exist: {p}"
            logger.warning("%s", self.load_error)
            return
        try:
            import coremltools as ct  # type: ignore
        except Exception as exc:
            self.load_error = f"coremltools unavailable; ANE scorer disabled ({exc})"
            logger.warning("%s", self.load_error)
            return
        try:
            cu = resolve_ane_compute_unit(ct)
            self._model = ct.models.MLModel(str(p), compute_units=cu)
            self.compute_unit = cu
            self.compute_unit_name = ALLOWED_ANE_COMPUTE_UNIT_NAME
            self.enabled = True
        except Exception as exc:
            self.load_error = f"failed to load ANE scorer on {ALLOWED_ANE_COMPUTE_UNIT_NAME}: {exc}"
            logger.warning("%s", self.load_error)

    def score(self, text: str, *, context: str = "") -> float | None:
        """Score one candidate on CPU+ANE only; returns `None` immediately when disabled."""
        if not self.enabled or self._model is None:
            return None
        try:
            inputs: dict[str, Any] = {"text": text}
            if context:
                inputs["context"] = context
            spec = self._model.get_spec() if hasattr(self._model, "get_spec") else None
            if spec is not None and hasattr(spec, "description") and hasattr(spec.description, "input"):
                names = [inp.name for inp in spec.description.input]
                if names:
                    inputs = {n: (context if "context" in n.lower() else text) for n in names}
            out = self._model.predict(inputs)
            if isinstance(out, dict):
                for key in ("score", "confidence", "quality", "logit"):
                    if key in out:
                        val = float(out[key])
                        return val if math.isfinite(val) else None
                for val in out.values():
                    if isinstance(val, (int, float)):
                        fv = float(val)
                        return fv if math.isfinite(fv) else None
            return None
        except Exception as exc:
            logger.warning("ANE scorer predict failed: %s", exc)
            return None


def _find_node_binary() -> str | None:
    """Locate local `node` executable without relying on user-specific home paths."""
    found = shutil.which("node")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/node", "/usr/local/bin/node"):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _extract_js_blocks(text: str) -> list[tuple[str, bool]]:
    """Extract inline JavaScript blocks from HTML `<script>` tags or JS markdown fences.

    Returns list of `(code, is_module)` tuples. External `<script src=...>` and non-JS
    script types (`importmap`, JSON, GLSL shaders) are skipped cleanly.
    """
    raw = text or ""
    blocks: list[tuple[str, bool]] = []

    script_matches = list(HTML_SCRIPT_RE.finditer(raw))
    if script_matches:
        for m in script_matches:
            attrs, body = m.group(1) or "", m.group(2) or ""
            if HTML_SRC_ATTR_RE.search(attrs):
                continue
            is_module = False
            tm = HTML_TYPE_ATTR_RE.search(attrs)
            if tm:
                stype = (tm.group(1) or tm.group(2) or tm.group(3) or "").strip().lower()
                if stype == "module":
                    is_module = True
                elif stype not in ("", "text/javascript", "application/javascript"):
                    continue
            cleaned = body.strip()
            if not cleaned:
                continue
            if not is_module and JS_MODULE_SYNTAX_RE.search(cleaned):
                is_module = True
            blocks.append((cleaned, is_module))
        return blocks

    for fm in JS_CODE_BLOCK_RE.finditer(raw):
        cleaned = (fm.group(1) or "").strip()
        if not cleaned:
            continue
        is_module = bool(JS_MODULE_SYNTAX_RE.search(cleaned))
        blocks.append((cleaned, is_module))
    return blocks


def _run_js_syntax_sandbox_sync(blocks: list[tuple[str, bool]], timeout_s: float) -> tuple[bool | None, str]:
    """Check JavaScript / Three.js / WebGL syntax via local `node --check` with temp-file cleanup."""
    if not blocks:
        return None, "no inline js blocks"
    node_bin = _find_node_binary()
    if node_bin is None:
        return None, "js verifier skipped: node not found"
    env = {"PATH": os.environ.get("PATH", "")}
    for idx, (code, is_module) in enumerate(blocks):
        suffix = ".mjs" if is_module else ".js"
        tmp_path = ""
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=suffix, encoding="utf-8", delete=False
            ) as tmp:
                tmp.write(code)
                tmp_path = tmp.name
            try:
                proc = subprocess.run(
                    [node_bin, "--check", tmp_path],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    env=env,
                )
            except subprocess.TimeoutExpired:
                return False, f"js node --check timed out after {timeout_s:.1f}s (block {idx})"
            if proc.returncode != 0:
                err_lines = [ln.strip() for ln in (proc.stderr or proc.stdout).splitlines() if ln.strip()]
                detail = err_lines[0] if err_lines else f"rc={proc.returncode}"
                for ln in err_lines:
                    if "SyntaxError" in ln or "Error:" in ln:
                        detail = ln
                        break
                return False, f"js syntax error (block {idx}): {detail}"
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except FileNotFoundError:
                    pass
    return True, f"js/html node --check verified ({len(blocks)} block(s))"


async def _run_on_pool(executor: ThreadPoolExecutor | None, fn: Any, *args: Any) -> Any:
    if executor is not None:
        return await asyncio.get_running_loop().run_in_executor(executor, fn, *args)
    return await asyncio.to_thread(fn, *args)


async def verify_branch(
    branch: BranchResult,
    request_body: dict[str, Any],
    timeout_s: float = 3.0,
    *,
    executor: ThreadPoolExecutor | None = None,
    ane_scorer: AneScorer | None = None,
) -> tuple[bool, str]:
    """Run the highest-signal isolated verifier applicable to `(branch, request_body)`."""
    if branch.error:
        return False, f"branch error: {branch.error}"

    if ane_scorer is not None and ane_scorer.enabled:
        branch.ane_score = await _run_on_pool(executor, ane_scorer.score, branch.content)

    # 1. JSON Schema / Tool Call Schema verifier
    j_ok, j_detail = verify_json_or_tools(branch, request_body)
    if j_ok is not None:
        return j_ok, j_detail

    # 2. Explicit Python fence AST + embedded prompt tests / doctests micro-sandbox
    py_explicit = PY_EXPLICIT_BLOCK_RE.findall(branch.content or "")
    if py_explicit:
        code = "\n\n".join(b.strip() for b in py_explicit if b.strip())
        prompt_asserts, has_doctest = _extract_prompt_tests(request_body.get("messages") or [])
        return await _run_on_pool(executor, _run_python_sandbox_sync, code, prompt_asserts, has_doctest, timeout_s)

    # 3. JavaScript / HTML / Three.js / WebGL syntax check via local `node --check`
    js_blocks = _extract_js_blocks(branch.content)
    js_note = ""
    if js_blocks:
        js_ok, js_detail = await _run_on_pool(executor, _run_js_syntax_sandbox_sync, js_blocks, timeout_s)
        if js_ok is not None:
            return js_ok, js_detail
        js_note = f" ({js_detail})"

    # 4. General Python AST + embedded prompt tests / doctests micro-sandbox (bare fences / raw defs)
    code = _extract_python_code(branch.content)
    if code is not None and not js_blocks:
        prompt_asserts, has_doctest = _extract_prompt_tests(request_body.get("messages") or [])
        return await _run_on_pool(executor, _run_python_sandbox_sync, code, prompt_asserts, has_doctest, timeout_s)

    # 5. Exact Fraction/AST + optional SymPy math verifier for \boxed{...}
    boxed = extract_last_boxed(branch.content)
    if boxed is not None:
        return await _run_on_pool(executor, _run_sympy_math_sandbox_sync, boxed, timeout_s)

    # 6. General non-empty, non-looping sanity pass
    if branch.content.strip() and not branch.loop_guard.tripped:
        return True, f"non-empty non-looping text verified{js_note}"
    return False, f"empty or looping output{js_note}"


async def verify_branches_parallel(
    branches: list[BranchResult],
    request_body: dict[str, Any],
    *,
    timeout_s: float = 3.0,
    executor: ThreadPoolExecutor | None = None,
    max_workers: int | None = None,
    ane_scorer: AneScorer | None = None,
) -> list[tuple[bool, str]]:
    """Verify multiple candidate branches concurrently on a bounded CPU `ThreadPoolExecutor`."""
    if not branches:
        return []
    owns_pool = executor is None
    pool = executor or ThreadPoolExecutor(
        max_workers=max(1, max_workers or min(len(branches), DEFAULT_VERIFY_WORKERS)),
        thread_name_prefix="iq-verify",
    )
    try:
        async def _verify_one(br: BranchResult) -> tuple[bool, str]:
            ok, detail = await verify_branch(
                br, request_body, timeout_s=timeout_s, executor=pool, ane_scorer=ane_scorer
            )
            br.verified = ok
            br.verify_detail = detail
            return ok, detail

        return list(await asyncio.gather(*(_verify_one(b) for b in branches)))
    finally:
        if owns_pool:
            pool.shutdown(wait=True, cancel_futures=False)


# ---------------------------------------------------------------------------
# Belief-Scaffold & SearchEvo 4-Layer Harness Helpers
# ---------------------------------------------------------------------------


def _prepend_or_merge_system(messages: list[dict[str, Any]], note: str) -> list[dict[str, Any]]:
    msgs = copy.deepcopy(messages)
    if msgs and msgs[0].get("role") == "system":
        existing = str(msgs[0].get("content") or "")
        if note not in existing:
            msgs[0]["content"] = f"{existing}\n\n{note}" if existing else note
    else:
        msgs.insert(0, {"role": "system", "content": note})
    return msgs


def apply_belief_scaffold(messages: list[dict[str, Any]], enable_calc_hook: bool = True) -> list[dict[str, Any]]:
    """Inject structured `(object -> true_loc, actor -> last_observed_loc)` scaffold (+ optional calc hook)."""
    note = BELIEF_SCAFFOLD_PROMPT
    if enable_calc_hook:
        note = note + "\n\n" + CALC_HOOK_INSTRUCTION
    return _prepend_or_merge_system(messages, note)


def apply_searchevo_harness(
    messages: list[dict[str, Any]],
    *,
    enable_calc_hook: bool = True,
    max_tool_chars: int = 8000,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply SearchEvo 4-layer zero-weight-change harness to outgoing messages.

    - L1 Evidence Memory: summarizes prior verified tool outputs into a compact ledger when >= 2 tool turns exist.
    - L2 Anti-Thrash: detects repeated identical assistant tool calls (same name + args) and injects redirect.
    - L3 Verify-Before-Exit: handled post-generation if unverified claim detected (flagged in metadata).
    - L4 Output/Loop Sanitizer: trims oversized tool outputs & repeating reasoning loops while preserving tail.
    """
    msgs = copy.deepcopy(messages)
    meta = {
        "l1_evidence_items": 0,
        "l2_anti_thrash_triggered": False,
        "l4_trimmed_msgs": 0,
        "calc_hook_enabled": enable_calc_hook,
    }

    # L4: Sanitize oversized tool outputs & looping historical reasoning
    for m in msgs:
        if m.get("role") == "tool" and isinstance(m.get("content"), str) and len(m["content"]) > max_tool_chars:
            head = m["content"][: max_tool_chars // 2]
            tail = m["content"][-(max_tool_chars // 2) :]
            m["content"] = f"{head}\n... [SearchEvo L4 trimmed {len(m['content']) - max_tool_chars} chars] ...\n{tail}"
            meta["l4_trimmed_msgs"] += 1
        rc = m.get("reasoning_content")
        if isinstance(rc, str) and len(rc) > 4000:
            lg = RollingNgramRepetitionGuard(n=16, repeat_limit=3)
            if lg.feed(rc):
                m["reasoning_content"] = rc[:1200] + "\n... [SearchEvo L4 loop trimmed] ...\n" + rc[-800:]
                meta["l4_trimmed_msgs"] += 1

    # L1: Evidence Memory ledger from prior tool results
    evidence_lines: list[str] = []
    for idx, m in enumerate(msgs):
        if m.get("role") == "tool":
            snippet = re.sub(r"\s+", " ", str(m.get("content") or "")).strip()[:160]
            if snippet:
                tid = m.get("tool_call_id") or f"t{idx}"
                evidence_lines.append(f"- ({tid}) {snippet}")
    if len(evidence_lines) >= 2:
        meta["l1_evidence_items"] = len(evidence_lines)
        ledger = f"{SEARCHEVO_MEMORY_HEADER}\n" + "\n".join(evidence_lines[-8:])
        msgs = _prepend_or_merge_system(msgs, ledger)

    # L2: Anti-Thrash — detect identical repeated tool call signature across assistant turns
    seen_sigs: set[str] = set()
    thrash = False
    for m in msgs:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                sig = f"{fn.get('name', '')}:{fn.get('arguments', '')}"
                if sig in seen_sigs:
                    thrash = True
                    break
                seen_sigs.add(sig)
    if thrash:
        meta["l2_anti_thrash_triggered"] = True
        msgs.append({"role": "system", "content": SEARCHEVO_ANTI_THRASH_DIRECTIVE})

    if enable_calc_hook:
        msgs = _prepend_or_merge_system(msgs, CALC_HOOK_INSTRUCTION)

    return msgs, meta


# ---------------------------------------------------------------------------
# Pure Stdlib Asyncio HTTP/1.1 + SSE Upstream Client & Proxy Server
# ---------------------------------------------------------------------------


def _parse_upstream_url(url: str) -> tuple[str, int, str]:
    parsed = urllib.parse.urlparse(url.strip())
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    if prefix.endswith("/v1"):
        prefix = prefix[:-3]
    return host, port, prefix


async def _read_http_headers(reader: asyncio.StreamReader) -> tuple[str, dict[str, str]]:
    start_line = await reader.readline()
    if not start_line:
        raise EOFError("Connection closed before HTTP start line")
    first = start_line.decode("latin-1").strip()
    headers: dict[str, str] = {}
    while True:
        line = await reader.readline()
        if not line or line in (b"\r\n", b"\n"):
            break
        decoded = line.decode("latin-1").strip()
        if ":" in decoded:
            k, v = decoded.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return first, headers


async def _read_http_body(reader: asyncio.StreamReader, headers: dict[str, str]) -> bytes:
    if "chunked" in headers.get("transfer-encoding", "").lower():
        chunks: list[bytes] = []
        while True:
            size_line = await reader.readline()
            if not size_line:
                break
            size_hex = size_line.decode("latin-1").split(";", 1)[0].strip()
            if not size_hex:
                continue
            size = int(size_hex, 16)
            if size == 0:
                await reader.readline()
                break
            chunks.append(await reader.readexactly(size))
            await reader.readline()
        return b"".join(chunks)
    if "content-length" in headers:
        cl = int(headers["content-length"])
        return await reader.readexactly(cl) if cl > 0 else b""
    return await reader.read()


async def _iter_chunked_lines(reader: asyncio.StreamReader):
    """Yield decoded text lines from an HTTP chunked response body incrementally."""
    buf = b""
    while True:
        size_line = await reader.readline()
        if not size_line:
            break
        size_hex = size_line.decode("latin-1").split(";", 1)[0].strip()
        if not size_hex:
            continue
        size = int(size_hex, 16)
        if size == 0:
            await reader.readline()
            break
        data = await reader.readexactly(size)
        await reader.readline()
        buf += data
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            yield line.decode("utf-8", errors="replace").rstrip("\r")
    if buf:
        yield buf.decode("utf-8", errors="replace").rstrip("\r")


async def _iter_raw_lines(reader: asyncio.StreamReader):
    while True:
        line = await reader.readline()
        if not line:
            break
        yield line.decode("utf-8", errors="replace").rstrip("\r\n")


def _merge_stream_tool_calls(acc: dict[int, dict[str, Any]], delta_tcs: list[dict[str, Any]]) -> None:
    for item in delta_tcs:
        if not isinstance(item, dict):
            continue
        idx = int(item.get("index", 0))
        slot = acc.setdefault(
            idx,
            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
        )
        if item.get("id"):
            slot["id"] = str(item["id"])
        fn = item.get("function") or {}
        if fn.get("name"):
            slot["function"]["name"] += str(fn["name"])
        if fn.get("arguments"):
            slot["function"]["arguments"] += str(fn["arguments"])


@dataclass
class ProxyConfig:
    upstream: str = "http://127.0.0.1:8080"
    host: str = "127.0.0.1"
    port: int = 8081
    mode: str = "deepconf"
    branches: int = 3
    conf_threshold: float = 0.55
    prune_threshold: float | None = None
    window: int = 32
    min_window_tokens: int = 6
    ngram: int = 16
    loop_repeats: int = 3
    verify_timeout: float = 3.0
    verify_workers: int = DEFAULT_VERIFY_WORKERS
    ane_scorer_model: str | None = None
    upstream_timeout: float = 1800.0
    enable_calc_hook: bool = True
    branch_temp_floor: float = 0.6


class AdaptiveIQProxy:
    """Asyncio OpenAI-compatible sidecar proxy with DeepConf, Race-Verify, Belief-Scaffold & SearchEvo."""

    def __init__(self, config: ProxyConfig) -> None:
        self.config = config
        self.up_host, self.up_port, self.up_prefix = _parse_upstream_url(config.upstream)
        self.server: asyncio.AbstractServer | None = None
        self.bound_port: int = config.port
        self.verify_workers: int = max(1, int(config.verify_workers))
        self._verify_pool = ThreadPoolExecutor(max_workers=self.verify_workers, thread_name_prefix="iq-verify")
        self.ane_scorer = AneScorer(config.ane_scorer_model)
        self.stats: dict[str, int] = {
            "requests_total": 0,
            "upstream_calls": 0,
            "deepconf_fast_path_c1": 0,
            "deepconf_forked": 0,
            "adaptive_fast_path_c1": 0,
            "adaptive_forked": 0,
            "deepconf_branches_pruned_online": 0,
            "race_verify_requests": 0,
            "race_verify_first_pass_wins": 0,
            "race_verify_cancelled_branches": 0,
            "belief_scaffold_requests": 0,
            "searchevo_requests": 0,
            "searchevo_verify_nudges": 0,
            "calc_hook_invocations": 0,
        }

    async def start(self) -> int:
        self.server = await asyncio.start_server(self._handle_client, self.config.host, self.config.port)
        sock = self.server.sockets[0]
        self.bound_port = int(sock.getsockname()[1])
        return self.bound_port

    async def stop(self) -> None:
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
            self.server = None
        self._verify_pool.shutdown(wait=False, cancel_futures=True)

    def _resolve_mode(self, headers: dict[str, str], body: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        mode = self.config.mode
        opts: dict[str, Any] = {}
        raw_model = body.get("model")
        if (
            isinstance(raw_model, str)
            and len(raw_model) > len(ADAPTIVE_MODEL_SUFFIX)
            and raw_model.lower().endswith(ADAPTIVE_MODEL_SUFFIX)
        ):
            body["model"] = raw_model[: -len(ADAPTIVE_MODEL_SUFFIX)]
            mode = "adaptive"
            opts["_model_suffix_stripped"] = True
        hdr_mode = headers.get("x-adaptive-mode", "").strip().lower()
        if hdr_mode in VALID_MODES:
            mode = hdr_mode
        extra = body.pop("extra_body", None)
        if isinstance(extra, dict):
            em = str(extra.get("adaptive_mode", "")).strip().lower()
            if em in VALID_MODES:
                mode = em
            opts.update(extra)
        top_mode = body.pop("adaptive_mode", None)
        if isinstance(top_mode, str) and top_mode.strip().lower() in VALID_MODES:
            mode = top_mode.strip().lower()
        return mode, opts

    async def _upstream_simple_request(
        self, method: str, path: str, body_bytes: bytes = b"", headers: dict[str, str] | None = None
    ) -> tuple[int, dict[str, str], bytes]:
        reader, writer = await asyncio.open_connection(self.up_host, self.up_port)
        try:
            full_path = f"{self.up_prefix}{path}"
            req_lines = [
                f"{method} {full_path} HTTP/1.1",
                f"Host: {self.up_host}:{self.up_port}",
                "Connection: close",
            ]
            if headers:
                for k, v in headers.items():
                    if k.lower() not in ("host", "connection", "content-length"):
                        req_lines.append(f"{k}: {v}")
            if body_bytes:
                req_lines.append("Content-Type: application/json")
                req_lines.append(f"Content-Length: {len(body_bytes)}")
            raw = ("\r\n".join(req_lines) + "\r\n\r\n").encode("latin-1") + body_bytes
            writer.write(raw)
            await writer.drain()
            status_line, resp_headers = await asyncio.wait_for(
                _read_http_headers(reader), timeout=self.config.upstream_timeout
            )
            parts = status_line.split(" ", 2)
            status_code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 502
            resp_body = await asyncio.wait_for(
                _read_http_body(reader, resp_headers), timeout=self.config.upstream_timeout
            )
            return status_code, resp_headers, resp_body
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def _stream_upstream_branch(
        self,
        branch_id: int,
        payload: dict[str, Any],
        *,
        prune_threshold: float | None = None,
        allow_prune_fn: Any = None,
        on_low_conf_or_loop: Any = None,
        abort_in_reasoning_only: bool = False,
        count_as_prune: bool = True,
    ) -> BranchResult:
        """Stream one OpenAI chat completion branch from upstream with online confidence & loop monitoring."""
        self.stats["upstream_calls"] += 1
        t0 = time.perf_counter()
        res = BranchResult(
            branch_id=branch_id,
            confidence=SlidingWindowConfidence(
                window=self.config.window,
                min_tokens_for_trigger=self.config.min_window_tokens,
            ),
            loop_guard=RollingNgramRepetitionGuard(
                n=self.config.ngram,
                repeat_limit=self.config.loop_repeats,
            ),
        )
        req_payload = copy.deepcopy(payload)
        req_payload["stream"] = True
        req_payload.setdefault("stream_options", {"include_usage": True})
        body_bytes = json.dumps(req_payload, ensure_ascii=False).encode("utf-8")

        reader, writer = await asyncio.open_connection(self.up_host, self.up_port)
        tc_acc: dict[int, dict[str, Any]] = {}
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        triggered_callback = False
        saw_reasoning_channel = False
        in_think_tag = False
        think_tag_closed = False
        tag_tail = ""

        try:
            full_path = f"{self.up_prefix}/v1/chat/completions"
            req_raw = (
                f"POST {full_path} HTTP/1.1\r\n"
                f"Host: {self.up_host}:{self.up_port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Accept: text/event-stream\r\n"
                f"Content-Length: {len(body_bytes)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("latin-1") + body_bytes
            writer.write(req_raw)
            await writer.drain()

            status_line, resp_headers = await asyncio.wait_for(
                _read_http_headers(reader), timeout=self.config.upstream_timeout
            )
            parts = status_line.split(" ", 2)
            status_code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 502

            ctype = resp_headers.get("content-type", "").lower()
            if status_code != 200 or "text/event-stream" not in ctype:
                raw_body = await _read_http_body(reader, resp_headers)
                if status_code != 200:
                    res.error = f"upstream HTTP {status_code}: {raw_body.decode('utf-8', errors='replace')[:200]}"
                    return res
                # Upstream returned non-streaming JSON despite stream=True
                obj = json.loads(raw_body.decode("utf-8"))
                ch = (obj.get("choices") or [{}])[0]
                msg = ch.get("message") or {}
                res.content = str(msg.get("content") or "")
                res.reasoning_content = str(msg.get("reasoning_content") or "")
                res.tool_calls = list(msg.get("tool_calls") or [])
                res.finish_reason = str(ch.get("finish_reason") or "stop")
                res.model = str(obj.get("model") or "")
                res.usage = obj.get("usage") or {}
                for lp_item in ((ch.get("logprobs") or {}).get("content") or []):
                    if isinstance(lp_item, dict):
                        res.confidence.update(lp_item.get("logprob"), lp_item.get("top_logprobs"))
                res.loop_guard.feed(res.reasoning_content)
                return res

            line_iter = (
                _iter_chunked_lines(reader)
                if "chunked" in resp_headers.get("transfer-encoding", "").lower()
                else _iter_raw_lines(reader)
            )
            async for line in line_iter:
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if chunk.get("model"):
                    res.model = str(chunk["model"])
                if chunk.get("usage"):
                    res.usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                ch0 = choices[0]
                if ch0.get("finish_reason"):
                    res.finish_reason = str(ch0["finish_reason"])
                delta = ch0.get("delta") or {}
                if delta.get("reasoning_content"):
                    rc_piece = str(delta["reasoning_content"])
                    reasoning_parts.append(rc_piece)
                    saw_reasoning_channel = True
                    res.loop_guard.feed(rc_piece)
                if delta.get("content"):
                    c_piece = str(delta["content"])
                    content_parts.append(c_piece)
                    scan = tag_tail + c_piece
                    pos = 0
                    while True:
                        if not in_think_tag and not think_tag_closed:
                            idx = scan.find("<think>", pos)
                            if idx == -1:
                                break
                            in_think_tag = True
                            saw_reasoning_channel = True
                            pos = idx + len("<think>")
                            close_idx = scan.find("</think>", pos)
                            if close_idx != -1:
                                res.loop_guard.feed(scan[pos:close_idx])
                                in_think_tag = False
                                think_tag_closed = True
                                pos = close_idx + len("</think>")
                            else:
                                start_feed = max(pos, len(tag_tail))
                                if start_feed < len(scan):
                                    res.loop_guard.feed(scan[start_feed:])
                                break
                        elif in_think_tag:
                            close_idx = scan.find("</think>", pos)
                            if close_idx != -1:
                                start_feed = max(pos, len(tag_tail))
                                if start_feed < close_idx:
                                    res.loop_guard.feed(scan[start_feed:close_idx])
                                in_think_tag = False
                                think_tag_closed = True
                                pos = close_idx + len("</think>")
                            else:
                                res.loop_guard.feed(c_piece)
                                break
                        else:
                            break
                    tag_tail = scan[-16:]
                if delta.get("tool_calls"):
                    _merge_stream_tool_calls(tc_acc, delta["tool_calls"])

                # Update sliding-window confidence from OpenAI SSE logprobs
                lps = (ch0.get("logprobs") or {}).get("content") or []
                for lp_item in lps:
                    if isinstance(lp_item, dict):
                        res.confidence.update(lp_item.get("logprob"), lp_item.get("top_logprobs"))

                # Online low-confidence / loop check
                inside_reasoning = (saw_reasoning_channel and not content_parts) or in_think_tag
                low_conf = (
                    prune_threshold is not None
                    and res.confidence.ready
                    and res.confidence.last_group_conf < prune_threshold
                )
                looping = res.loop_guard.tripped
                should_signal = (low_conf or looping) and (inside_reasoning if abort_in_reasoning_only else True)
                if should_signal and on_low_conf_or_loop and not triggered_callback:
                    triggered_callback = True
                    on_low_conf_or_loop(res, "loop" if looping else "low_conf")

                if should_signal and prune_threshold is not None:
                    can_prune = True if allow_prune_fn is None else bool(allow_prune_fn(branch_id))
                    if can_prune:
                        res.pruned_online = True
                        res.prune_reason = "16gram_loop" if looping else f"c_group={res.confidence.last_group_conf:.3f}<{prune_threshold:.3f}"
                        if count_as_prune:
                            self.stats["deepconf_branches_pruned_online"] += 1
                        break

        except asyncio.CancelledError:
            res.error = "cancelled"
            raise
        except Exception as exc:
            res.error = str(exc)
        finally:
            res.content = "".join(content_parts)
            res.reasoning_content = "".join(reasoning_parts)
            res.tool_calls = [tc_acc[i] for i in sorted(tc_acc.keys())]
            res.elapsed_s = round(time.perf_counter() - t0, 4)
            # Closing writer immediately signals TCP FIN/RST so upstream frees KV slot!
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
        return res

    # ------------------------------------------------------------------
    # Mode 1: DeepConf (C=1 Fast-Path + Confidence-Gated Fork + Online Pruning)
    # ------------------------------------------------------------------

    async def _run_deepconf(self, body: dict[str, Any], opts: dict[str, Any]) -> dict[str, Any]:
        k_branches = max(2, int(opts.get("branches", self.config.branches)))
        conf_thresh = float(opts.get("conf_threshold", self.config.conf_threshold))
        prune_thresh = (
            float(opts["prune_threshold"])
            if "prune_threshold" in opts
            else (
                self.config.prune_threshold
                if self.config.prune_threshold is not None
                else conf_thresh * 0.90
            )
        )
        force_fork = bool(opts.get("force_fork", False))

        pass0_payload = copy.deepcopy(body)
        pass0_payload["logprobs"] = True
        pass0_payload.setdefault("top_logprobs", 5)

        if not force_fork:
            # Pure C=1 fast-path: zero extra latency or upstream slots on confident responses!
            pass0 = await self._stream_upstream_branch(0, pass0_payload)
            needs_fork = (
                bool(pass0.error)
                or pass0.loop_guard.tripped
                or (pass0.confidence.ready and pass0.confidence.min_group_conf < conf_thresh)
            )
            if not needs_fork:
                self.stats["deepconf_fast_path_c1"] += 1
                meta = {
                    "mode": "deepconf",
                    "path": "fast_c1",
                    "forked": False,
                    "c_min_group": round(pass0.confidence.min_group_conf, 4),
                    "c_mean": round(pass0.confidence.mean_conf, 4),
                    "loop_tripped": pass0.loop_guard.tripped,
                }
                return pass0.to_openai_response(str(body.get("model", "")), meta)
        else:
            pass0 = None

        # Escalate: fork K shared-prefix parallel branches with online pruning!
        self.stats["deepconf_forked"] += 1
        base_temp = body.get("temperature")
        branch_temp = max(float(base_temp) if isinstance(base_temp, (int, float)) else 0.0, self.config.branch_temp_floor)
        base_seed = int(body.get("seed", 1000))

        alive_ids: set[int] = set(range(1, k_branches + 1))

        def _allow_prune(bid: int) -> bool:
            # Never prune the very last remaining healthy branch (keep >= 1 survivor).
            if len(alive_ids) <= 1:
                return False
            alive_ids.discard(bid)
            return True

        tasks: list[asyncio.Task[BranchResult]] = []
        for b_idx in range(1, k_branches + 1):
            p = copy.deepcopy(body)
            p["logprobs"] = True
            p.setdefault("top_logprobs", 5)
            p["temperature"] = branch_temp
            p["seed"] = base_seed + b_idx * 97
            tasks.append(
                asyncio.create_task(
                    self._stream_upstream_branch(
                        b_idx,
                        p,
                        prune_threshold=prune_thresh,
                        allow_prune_fn=_allow_prune,
                    )
                )
            )

        sibling_results = await asyncio.gather(*tasks)
        all_branches: list[BranchResult] = []
        if pass0 is not None and not pass0.error and not pass0.loop_guard.tripped:
            all_branches.append(pass0)
        all_branches.extend(sibling_results)

        winner, vote_meta = weighted_majority_vote(all_branches)
        meta = {
            "mode": "deepconf",
            "path": "fork_vote",
            "forked": True,
            "branches_launched": k_branches,
            "branches_pruned_online": sum(1 for b in sibling_results if b.pruned_online),
            "pruned_reasons": [
                {"branch": b.branch_id, "reason": b.prune_reason}
                for b in sibling_results
                if b.pruned_online
            ],
            **vote_meta,
        }
        return winner.to_openai_response(str(body.get("model", "")), meta)

    # ------------------------------------------------------------------
    # Mode 1b: Adaptive (True Mid-Stream KV-Forking DeepConf)
    # ------------------------------------------------------------------

    async def _run_adaptive(self, body: dict[str, Any], opts: dict[str, Any]) -> dict[str, Any]:
        k_branches = max(2, int(opts.get("branches", self.config.branches)))
        conf_thresh = float(opts.get("conf_threshold", self.config.conf_threshold))
        prune_thresh = (
            float(opts["prune_threshold"])
            if "prune_threshold" in opts
            else (
                self.config.prune_threshold
                if self.config.prune_threshold is not None
                else conf_thresh * 0.90
            )
        )
        suffix_stripped = bool(opts.get("_model_suffix_stripped", False))

        pass0_payload = copy.deepcopy(body)
        pass0_payload["logprobs"] = True
        pass0_payload.setdefault("top_logprobs", 5)

        fork_reason = ""

        def _on_trigger(_res: BranchResult, reason: str) -> None:
            nonlocal fork_reason
            fork_reason = reason

        pass0 = await self._stream_upstream_branch(
            0,
            pass0_payload,
            prune_threshold=conf_thresh,
            on_low_conf_or_loop=_on_trigger,
            abort_in_reasoning_only=True,
            count_as_prune=False,
        )

        # Solo confident non-looping stream: 1.00x cost, zero extra latency!
        if not pass0.pruned_online:
            if not pass0.error:
                self.stats["adaptive_fast_path_c1"] += 1
            meta = {
                "mode": "adaptive",
                "path": "fast_c1",
                "forked": False,
                "upstream_calls": 1,
                "fork_prefix_chars": 0,
                "c_min_group": round(pass0.confidence.min_group_conf, 4),
                "c_mean": round(pass0.confidence.mean_conf, 4),
                "loop_tripped": pass0.loop_guard.tripped,
                "upstream_model": str(body.get("model", "")),
                "model_suffix_stripped": suffix_stripped,
            }
            return pass0.to_openai_response(str(body.get("model", "")), meta)

        # Mid-stream KV fork: capture exact reasoning prefix (trimming looped tail if loop-triggered)
        self.stats["adaptive_forked"] += 1
        if not fork_reason:
            fork_reason = "loop" if pass0.loop_guard.tripped else "low_conf"

        if pass0.reasoning_content:
            reasoning_prefix = pass0.reasoning_content
            content_prefix = pass0.content
        elif "<think>" in pass0.content:
            content_prefix, reasoning_prefix = pass0.content.split("<think>", 1)
            if "</think>" in reasoning_prefix:
                reasoning_prefix, _ = reasoning_prefix.split("</think>", 1)
        else:
            reasoning_prefix = pass0.reasoning_content
            content_prefix = pass0.content

        fork_trimmed_chars = 0
        if fork_reason == "loop" and reasoning_prefix:
            trimmed = trim_looped_tail(reasoning_prefix, pass0.loop_guard.tripped_ngram)
            fork_trimmed_chars = max(0, len(reasoning_prefix) - len(trimmed))
            reasoning_prefix = trimmed

        base_temp = body.get("temperature")
        branch_temp = max(float(base_temp) if isinstance(base_temp, (int, float)) else 0.0, self.config.branch_temp_floor)
        base_seed = int(body.get("seed", 3000))
        base_msgs = list(body.get("messages") or [])
        prefill_msg: dict[str, Any] = {
            "role": "assistant",
            "content": content_prefix,
            "reasoning_content": reasoning_prefix,
        }

        alive_ids: set[int] = set(range(1, k_branches + 1))

        def _allow_prune(bid: int) -> bool:
            if len(alive_ids) <= 1:
                return False
            alive_ids.discard(bid)
            return True

        tasks: list[asyncio.Task[BranchResult]] = []
        for b_idx in range(1, k_branches + 1):
            p = copy.deepcopy(body)
            p["messages"] = copy.deepcopy(base_msgs) + [copy.deepcopy(prefill_msg)]
            p["continue_final_message"] = True
            p["add_generation_prompt"] = False
            p["logprobs"] = True
            p.setdefault("top_logprobs", 5)
            p["temperature"] = branch_temp
            p["seed"] = base_seed + b_idx * 101
            tasks.append(
                asyncio.create_task(
                    self._stream_upstream_branch(
                        b_idx,
                        p,
                        prune_threshold=prune_thresh,
                        allow_prune_fn=_allow_prune,
                    )
                )
            )

        sibling_results = await asyncio.gather(*tasks)
        for br in sibling_results:
            if reasoning_prefix:
                br.reasoning_content = reasoning_prefix + br.reasoning_content
            if content_prefix:
                br.content = content_prefix + br.content

        winner, vote_meta = weighted_majority_vote(sibling_results)
        meta = {
            "mode": "adaptive",
            "path": "kv_fork_vote",
            "forked": True,
            "fork_reason": fork_reason,
            "upstream_calls": 1 + k_branches,
            "fork_prefix_chars": len(reasoning_prefix),
            "fork_content_prefix_chars": len(content_prefix),
            "fork_trimmed_chars": fork_trimmed_chars,
            "branches_launched": k_branches,
            "branches_pruned_online": sum(1 for b in sibling_results if b.pruned_online),
            "pruned_reasons": [
                {"branch": b.branch_id, "reason": b.prune_reason}
                for b in sibling_results
                if b.pruned_online
            ],
            "upstream_model": str(body.get("model", "")),
            "model_suffix_stripped": suffix_stripped,
            **vote_meta,
        }
        return winner.to_openai_response(str(body.get("model", "")), meta)

    # ------------------------------------------------------------------
    # Mode 2: Race-to-First-Verified + Local CPU Micro-Sandbox
    # ------------------------------------------------------------------

    async def _run_race_verify(self, body: dict[str, Any], opts: dict[str, Any]) -> dict[str, Any]:
        self.stats["race_verify_requests"] += 1
        k_branches = max(2, int(opts.get("branches", self.config.branches)))
        verify_timeout = float(opts.get("verify_timeout", self.config.verify_timeout))
        base_temp = body.get("temperature")
        branch_temp = max(float(base_temp) if isinstance(base_temp, (int, float)) else 0.0, self.config.branch_temp_floor)
        base_seed = int(body.get("seed", 2000))

        tasks: list[asyncio.Task[BranchResult]] = []
        for b_idx in range(k_branches):
            p = copy.deepcopy(body)
            p["logprobs"] = True
            p.setdefault("top_logprobs", 5)
            # Keep branch 0 at requested temp (or 0.2) and diversify siblings
            p["temperature"] = (
                float(base_temp) if (b_idx == 0 and isinstance(base_temp, (int, float))) else branch_temp
            )
            p["seed"] = base_seed + b_idx * 131
            tasks.append(asyncio.create_task(self._stream_upstream_branch(b_idx, p)))

        completed: list[BranchResult] = []
        winner: BranchResult | None = None
        cancelled_count = 0
        pending: set[asyncio.Task[BranchResult]] = set(tasks)

        try:
            while pending:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                done_branches = [fut.result() for fut in done]
                await verify_branches_parallel(
                    done_branches,
                    body,
                    timeout_s=verify_timeout,
                    executor=self._verify_pool,
                    ane_scorer=self.ane_scorer,
                )
                for br in done_branches:
                    completed.append(br)
                    if br.verified and winner is None:
                        winner = br
                        # Immediately cancel all remaining upstream lanes!
                        for rem in pending:
                            rem.cancel()
                            cancelled_count += 1
                        if pending:
                            await asyncio.gather(*pending, return_exceptions=True)
                            pending.clear()
                        break
        finally:
            for rem in pending:
                rem.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

        self.stats["race_verify_cancelled_branches"] += cancelled_count
        if winner is not None:
            self.stats["race_verify_first_pass_wins"] += 1
            meta = {
                "mode": "race-verify",
                "verified": True,
                "verify_detail": winner.verify_detail,
                "winner_branch_id": winner.branch_id,
                "branches_launched": k_branches,
                "branches_completed": len(completed),
                "branches_cancelled": cancelled_count,
            }
            return winner.to_openai_response(str(body.get("model", "")), meta)

        # Fallback: no branch passed strict verification -> confidence-weighted vote
        fallback, vote_meta = weighted_majority_vote(completed)
        meta = {
            "mode": "race-verify",
            "verified": False,
            "verify_failures": [
                {"branch": b.branch_id, "detail": b.verify_detail} for b in completed
            ],
            "branches_launched": k_branches,
            "branches_cancelled": cancelled_count,
            **vote_meta,
        }
        return fallback.to_openai_response(str(body.get("model", "")), meta)

    # ------------------------------------------------------------------
    # Mode 3: Belief-Scaffold & SearchEvo + Deterministic CPU Calc Hook
    # ------------------------------------------------------------------

    async def _run_with_calc_hook(
        self, payload: dict[str, Any], *, max_calc_rounds: int = 2
    ) -> tuple[BranchResult, list[dict[str, Any]]]:
        """Run upstream request and intercept `<calc>EXPR</calc>` hooks on local CPU (< 5 ms)."""
        cur_payload = copy.deepcopy(payload)
        calc_events: list[dict[str, Any]] = []
        last_branch: BranchResult | None = None

        for _ in range(max_calc_rounds + 1):
            br = await self._stream_upstream_branch(0, cur_payload)
            last_branch = br
            combined = f"{br.reasoning_content}\n{br.content}"
            matches = CALC_TAG_RE.findall(combined)
            if not matches or not self.config.enable_calc_hook:
                return br, calc_events

            results_lines: list[str] = []
            for expr in matches[:6]:
                ok, val_str, ms = eval_local_calc(expr)
                self.stats["calc_hook_invocations"] += 1
                calc_events.append(
                    {"expr": expr.strip(), "ok": ok, "result": val_str, "elapsed_ms": round(ms, 3)}
                )
                results_lines.append(f"<calc_result expr={expr.strip()!r}>{val_str}</calc_result>")

            # Append assistant draft + deterministic CPU calculation results and resume with shared prefix
            msgs = list(cur_payload.get("messages") or [])
            msgs.append(
                {
                    "role": "assistant",
                    "content": br.content,
                    **({"reasoning_content": br.reasoning_content} if br.reasoning_content else {}),
                }
            )
            msgs.append(
                {
                    "role": "user",
                    "content": (
                        "Deterministic CPU calculator results:\n"
                        + "\n".join(results_lines)
                        + "\nUse these exact verified values to provide your clean final answer without <calc> tags."
                    ),
                }
            )
            cur_payload["messages"] = msgs

        assert last_branch is not None
        return last_branch, calc_events

    async def _run_belief_scaffold(self, body: dict[str, Any], opts: dict[str, Any]) -> dict[str, Any]:
        self.stats["belief_scaffold_requests"] += 1
        enable_calc = bool(opts.get("enable_calc_hook", self.config.enable_calc_hook))
        p = copy.deepcopy(body)
        p["messages"] = apply_belief_scaffold(p.get("messages") or [], enable_calc_hook=enable_calc)
        br, calc_events = await self._run_with_calc_hook(p)
        meta = {
            "mode": "belief-scaffold",
            "scaffold_injected": True,
            "calc_events": calc_events,
        }
        return br.to_openai_response(str(body.get("model", "")), meta)

    async def _run_searchevo(self, body: dict[str, Any], opts: dict[str, Any]) -> dict[str, Any]:
        self.stats["searchevo_requests"] += 1
        enable_calc = bool(opts.get("enable_calc_hook", self.config.enable_calc_hook))
        verify_exit = bool(opts.get("verify_before_exit", True))
        p = copy.deepcopy(body)
        msgs, se_meta = apply_searchevo_harness(p.get("messages") or [], enable_calc_hook=enable_calc)
        p["messages"] = msgs

        br, calc_events = await self._run_with_calc_hook(p)
        nudged = False

        # Layer 3: Verify-Before-Exit if verifier flags a concrete failure (broken JSON/code/math)
        if verify_exit and not br.tool_calls and not br.error:
            ok, detail = await verify_branch(
                br,
                body,
                timeout_s=self.config.verify_timeout,
                executor=self._verify_pool,
                ane_scorer=self.ane_scorer,
            )
            br.verified = ok
            br.verify_detail = detail
            if not ok:
                nudged = True
                self.stats["searchevo_verify_nudges"] += 1
                retry_p = copy.deepcopy(p)
                retry_msgs = list(retry_p["messages"])
                retry_msgs.append({"role": "assistant", "content": br.content})
                retry_msgs.append(
                    {
                        "role": "user",
                        "content": f"{SEARCHEVO_VERIFY_BEFORE_EXIT_PROMPT}\nVerifier diagnosis: {detail}",
                    }
                )
                retry_p["messages"] = retry_msgs
                br2, calc_events2 = await self._run_with_calc_hook(retry_p)
                calc_events.extend(calc_events2)
                ok2, detail2 = await verify_branch(
                    br2,
                    body,
                    timeout_s=self.config.verify_timeout,
                    executor=self._verify_pool,
                    ane_scorer=self.ane_scorer,
                )
                br2.verified = ok2
                br2.verify_detail = detail2
                br = br2

        meta = {
            "mode": "searchevo",
            **se_meta,
            "l3_verify_nudge_triggered": nudged,
            "verified": br.verified,
            "verify_detail": br.verify_detail,
            "calc_events": calc_events,
        }
        return br.to_openai_response(str(body.get("model", "")), meta)

    # ------------------------------------------------------------------
    # HTTP Response Writers (JSON + Synthetic SSE for Streaming Clients)
    # ------------------------------------------------------------------

    async def _send_json(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        payload: Any,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        reason = {200: "OK", 400: "Bad Request", 404: "Not Found", 502: "Bad Gateway"}.get(status, "OK")
        lines = [
            f"HTTP/1.1 {status} {reason}",
            "Content-Type: application/json",
            f"Content-Length: {len(raw)}",
            "Connection: close",
        ]
        if extra_headers:
            for k, v in extra_headers.items():
                lines.append(f"{k}: {v}")
        writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + raw)
        await writer.drain()

    async def _send_sse_from_completion(
        self,
        writer: asyncio.StreamWriter,
        completion: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        lines = [
            "HTTP/1.1 200 OK",
            "Content-Type: text/event-stream",
            "Cache-Control: no-cache",
            "Connection: close",
        ]
        if extra_headers:
            for k, v in extra_headers.items():
                lines.append(f"{k}: {v}")
        writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1"))

        cid = completion.get("id", "chatcmpl-adaptive")
        created = completion.get("created", int(time.time()))
        model = completion.get("model", "")
        ch0 = (completion.get("choices") or [{}])[0]
        msg = ch0.get("message") or {}
        finish = ch0.get("finish_reason") or "stop"

        def _chunk(delta: dict[str, Any], fin: str | None = None, usage: dict[str, Any] | None = None) -> bytes:
            obj: dict[str, Any] = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": fin}],
            }
            if usage is not None:
                obj["usage"] = usage
            return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")

        writer.write(_chunk({"role": "assistant"}))
        if msg.get("reasoning_content"):
            writer.write(_chunk({"reasoning_content": msg["reasoning_content"]}))
        if msg.get("content"):
            writer.write(_chunk({"content": msg["content"]}))
        if msg.get("tool_calls"):
            indexed = [dict(tc, index=i) for i, tc in enumerate(msg["tool_calls"])]
            writer.write(_chunk({"tool_calls": indexed}))
        writer.write(_chunk({}, fin=finish, usage=completion.get("usage")))
        writer.write(b"data: [DONE]\n\n")
        await writer.drain()

    # ------------------------------------------------------------------
    # HTTP Request Router
    # ------------------------------------------------------------------

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            req_line, headers = await asyncio.wait_for(_read_http_headers(reader), timeout=60.0)
            parts = req_line.split(" ")
            if len(parts) < 2:
                await self._send_json(writer, 400, {"error": "malformed request line"})
                return
            method, raw_path = parts[0].upper(), parts[1]
            path = urllib.parse.urlparse(raw_path).path
            body_bytes = await _read_http_body(reader, headers) if method in ("POST", "PUT", "PATCH") else b""

            if method == "GET" and path == "/health":
                await self._send_json(
                    writer,
                    200,
                    {
                        "status": "ok",
                        "mode": self.config.mode,
                        "upstream": self.config.upstream,
                        "verify_workers": self.verify_workers,
                        "ane_scorer_enabled": self.ane_scorer.enabled,
                        "ane_compute_unit": self.ane_scorer.compute_unit_name,
                        "stats": self.stats,
                    },
                )
                return

            if method == "GET" and path in ("/v1/models", "/models"):
                st, _, raw = await self._upstream_simple_request("GET", "/v1/models")
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                except Exception:
                    parsed = {"raw": raw.decode("utf-8", errors="replace")}
                await self._send_json(writer, st, parsed)
                return

            if method == "POST" and path in ("/v1/chat/completions", "/chat/completions"):
                self.stats["requests_total"] += 1
                try:
                    body = json.loads(body_bytes.decode("utf-8"))
                except Exception as exc:
                    await self._send_json(writer, 400, {"error": f"invalid JSON body: {exc}"})
                    return

                want_stream = bool(body.get("stream", False))
                mode, opts = self._resolve_mode(headers, body)

                if mode == "passthrough":
                    br = await self._stream_upstream_branch(0, body)
                    resp = br.to_openai_response(str(body.get("model", "")), {"mode": "passthrough"})
                elif mode == "deepconf":
                    resp = await self._run_deepconf(body, opts)
                elif mode == "adaptive":
                    resp = await self._run_adaptive(body, opts)
                elif mode == "race-verify":
                    resp = await self._run_race_verify(body, opts)
                elif mode == "belief-scaffold":
                    resp = await self._run_belief_scaffold(body, opts)
                elif mode == "searchevo":
                    resp = await self._run_searchevo(body, opts)
                else:
                    await self._send_json(writer, 400, {"error": f"unsupported mode: {mode}"})
                    return

                extra_hdrs = {"X-Adaptive-Mode-Applied": mode}
                if want_stream:
                    await self._send_sse_from_completion(writer, resp, extra_hdrs)
                else:
                    await self._send_json(writer, 200, resp, extra_hdrs)
                return

            await self._send_json(writer, 404, {"error": f"not found: {method} {path}"})
        except EOFError:
            pass
        except Exception as exc:
            try:
                await self._send_json(writer, 502, {"error": str(exc)})
            except Exception:
                pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Opt-In Adaptive Test-Time Intelligence Sidecar Proxy (DeepConf / Race-Verify / Belief-Scaffold / SearchEvo)"
    )
    ap.add_argument("--upstream", default="http://127.0.0.1:8080", help="Upstream OpenAI server base URL (default: http://127.0.0.1:8080)")
    ap.add_argument("--host", default="127.0.0.1", help="Listen address (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8081, help="Listen port (default: 8081)")
    ap.add_argument("--mode", choices=VALID_MODES, default="deepconf", help="Default adaptive mode (default: deepconf)")
    ap.add_argument("--branches", type=int, default=3, help="Parallel shared-prefix branches K (default: 3)")
    ap.add_argument("--conf-threshold", type=float, default=0.55, help="DeepConf sliding-window C_group escalation threshold (default: 0.55)")
    ap.add_argument("--prune-threshold", type=float, default=None, help="Online sibling pruning C_group threshold (default: 0.9 * conf-threshold)")
    ap.add_argument("--window", type=int, default=32, help="Sliding window size W for C_group (default: 32)")
    ap.add_argument("--ngram", type=int, default=16, help="Rolling N-gram repetition length inside reasoning (default: 16)")
    ap.add_argument("--verify-timeout", type=float, default=3.0, help="Isolated CPU sandbox verification timeout in seconds (default: 3.0)")
    ap.add_argument("--verify-workers", type=int, default=DEFAULT_VERIFY_WORKERS, help=f"Parallel CPU verifier worker threads (default: {DEFAULT_VERIFY_WORKERS})")
    ap.add_argument("--ane-scorer-model", default=None, help="Optional CoreML .mlpackage/.mlmodelc scorer path pinned strictly to CPU_AND_NE (0%% GPU)")
    ap.add_argument("--upstream-timeout", type=float, default=1800.0, help="Upstream request timeout in seconds (default: 1800)")
    ap.add_argument("--disable-calc-hook", action="store_true", help="Disable deterministic local CPU <calc> hook")
    return ap


async def _serve_forever(cfg: ProxyConfig) -> None:
    proxy = AdaptiveIQProxy(cfg)
    port = await proxy.start()
    print(
        f"AdaptiveIQProxy listening on http://{cfg.host}:{port} -> upstream {cfg.upstream} "
        f"| mode={cfg.mode} branches={cfg.branches} conf_thresh={cfg.conf_threshold} W={cfg.window}",
        flush=True,
    )
    assert proxy.server is not None
    async with proxy.server:
        await proxy.server.serve_forever()


def main() -> int:
    args = build_arg_parser().parse_args()
    cfg = ProxyConfig(
        upstream=args.upstream,
        host=args.host,
        port=args.port,
        mode=args.mode,
        branches=args.branches,
        conf_threshold=args.conf_threshold,
        prune_threshold=args.prune_threshold,
        window=args.window,
        ngram=args.ngram,
        verify_timeout=args.verify_timeout,
        verify_workers=args.verify_workers,
        ane_scorer_model=args.ane_scorer_model,
        upstream_timeout=args.upstream_timeout,
        enable_calc_hook=not args.disable_calc_hook,
    )
    try:
        asyncio.run(_serve_forever(cfg))
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
