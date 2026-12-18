"""
eval_core.sandbox
-----------------
Safe AST validation and constrained execution environment for user-defined
Python custom scoring functions.

Defense-in-depth protections:
- Strict AST inspection rejecting unsafe imports, dunder access, and dynamic code calls
- Allowlisted pure-computation standard library modules only
- Curated safe __builtins__ dictionary
- Code size, AST node count, CPU, and wall-clock timeout limits
"""

from __future__ import annotations

import ast
import collections
import contextlib
import difflib
import decimal
import fractions
import functools
import inspect
import io
import itertools
import json
import math
import re
import signal
import statistics
import string
import typing
import unicodedata
from typing import Any, Callable, Dict, List, Optional, Tuple

from .metrics import (
    BaseMetric,
    BertScoreMetric,
    BleuMetric,
    CompositeMetric,
    FunctionMetric,
    LambdaMetric,
    MeteorMetric,
    MetricResult,
    RougeMetric,
    ThresholdMetric,
    calculate_bertscore,
    calculate_bertscore_f1,
    calculate_bleu,
    calculate_meteor,
    calculate_rouge,
    calculate_rouge_f1,
    clamp_score,
    get_ngrams,
    tokenize,
)

MAX_CODE_LENGTH = 16_384
MAX_AST_NODES = 1_500
DEFAULT_TIMEOUT_SECONDS = 2

ALLOWED_MODULES = frozenset({
    "math",
    "re",
    "statistics",
    "collections",
    "itertools",
    "functools",
    "string",
    "json",
    "unicodedata",
    "difflib",
    "decimal",
    "fractions",
    "typing",
    "eval_core",
    "eval_core.metrics",
    "eval_metrics",
})

BLOCKED_CALL_NAMES = frozenset({
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "breakpoint",
    "input",
    "memoryview",
    "object",
    "super",
    "help",
    "exit",
    "quit",
})

ALLOWED_DUNDER_NAMES = frozenset({"__init__", "__name__", "__doc__"})

SAFE_BUILTINS: Dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "print": print,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "ZeroDivisionError": ZeroDivisionError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "RuntimeError": RuntimeError,
    "Exception": Exception,
}

SAFE_MODULE_MAP: Dict[str, Any] = {
    "math": math,
    "re": re,
    "statistics": statistics,
    "collections": collections,
    "itertools": itertools,
    "functools": functools,
    "string": string,
    "json": json,
    "unicodedata": unicodedata,
    "difflib": difflib,
    "decimal": decimal,
    "fractions": fractions,
    "typing": typing,
}


class SandboxError(ValueError):
    """Raised when user metric code fails validation or safe execution."""


class MetricSafetyValidator(ast.NodeVisitor):
    """AST visitor rejecting unsafe constructs in custom metric source code."""

    def __init__(self) -> None:
        self.errors: List[str] = []
        self.node_count: int = 0
        self.defined_functions: List[str] = []
        self.defined_classes: List[str] = []
        self.decorated_metrics: List[str] = []

    def generic_visit(self, node: ast.AST) -> None:
        self.node_count += 1
        if self.node_count > MAX_AST_NODES:
            self.errors.append(f"Code exceeds maximum complexity ({MAX_AST_NODES} AST nodes).")
            return
        super().generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name
            if root not in ALLOWED_MODULES:
                self.errors.append(
                    f"Import '{root}' is not permitted. Allowed modules: math, re, statistics, collections, itertools, functools, string, json, difflib, eval_core.metrics."
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        if node.level and node.level > 0:
            self.errors.append("Relative imports are not permitted in custom metrics.")
            return
        if mod not in ALLOWED_MODULES:
            self.errors.append(
                f"Import from '{mod}' is not permitted. Allowed modules: math, re, statistics, collections, itertools, functools, string, json, difflib, eval_core.metrics."
            )
            return
        for alias in node.names:
            if alias.name == "*":
                self.errors.append("Wildcard imports ('from ... import *') are not permitted.")
            elif alias.name.startswith("_"):
                self.errors.append(f"Importing private symbol '{alias.name}' is not permitted.")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("__") or node.attr.endswith("__"):
            self.errors.append(f"Access to restricted attribute '{node.attr}' is not permitted.")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in BLOCKED_CALL_NAMES:
            self.errors.append(f"Use of restricted builtin '{node.id}' is not permitted.")
        elif (node.id.startswith("__") or node.id.endswith("__")) and node.id not in ALLOWED_DUNDER_NAMES:
            self.errors.append(f"Use of restricted identifier '{node.id}' is not permitted.")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALL_NAMES:
            self.errors.append(f"Calling '{node.func.id}()' is not permitted.")
        self.generic_visit(node)

    def visit_Global(self, node: ast.Global) -> None:
        self.errors.append("The 'global' statement is not permitted.")

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.errors.append("The 'nonlocal' statement is not permitted.")

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.defined_functions.append(node.name)
        for dec in node.decorator_list:
            if isinstance(dec, ast.Name) and dec.id == "register_metric":
                self.decorated_metrics.append(node.name)
            elif isinstance(dec, ast.Call) and isinstance(dec.func, ast.Name) and dec.func.id == "register_metric":
                self.decorated_metrics.append(node.name)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.errors.append("Async functions are not permitted in custom scoring metrics.")

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.defined_classes.append(node.name)
        self.generic_visit(node)

    def visit_Delete(self, node: ast.Delete) -> None:
        self.errors.append("The 'del' statement is not permitted.")


def validate_metric_code(code: str) -> Dict[str, Any]:
    """Validate syntax and AST safety of user-supplied Python metric code."""
    if not isinstance(code, str) or not code.strip():
        return {"valid": False, "errors": ["Metric code cannot be empty."], "warnings": []}

    if len(code) > MAX_CODE_LENGTH:
        return {
            "valid": False,
            "errors": [f"Code exceeds maximum length of {MAX_CODE_LENGTH} characters."],
            "warnings": [],
        }

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return {
            "valid": False,
            "errors": [f"SyntaxError at line {exc.lineno}: {exc.msg}"],
            "warnings": [],
        }

    validator = MetricSafetyValidator()
    validator.visit(tree)

    warnings: List[str] = []
    if not validator.defined_functions and not validator.defined_classes:
        stripped = code.strip()
        if not stripped.startswith("lambda") and "lambda " not in stripped:
            warnings.append("No function definition (`def`), class, or `lambda` detected.")

    return {
        "valid": len(validator.errors) == 0,
        "errors": validator.errors,
        "warnings": warnings,
        "functions": validator.defined_functions,
        "classes": validator.defined_classes,
        "decorated_metrics": validator.decorated_metrics,
        "node_count": validator.node_count,
    }


def _make_safe_import(helper_namespace: Dict[str, Any]) -> Callable[..., Any]:
    """Construct a strict allowlist-only importer for sandboxed Python execution."""
    helper_mod = type("SafeEvalMetricsModule", (), helper_namespace)()

    def safe_import(name: str, globals_dict: Any = None, locals_dict: Any = None, fromlist: Any = (), level: int = 0) -> Any:
        if level != 0 or name not in ALLOWED_MODULES:
            raise SandboxError(f"Import of module '{name}' is blocked.")
        if name in ("eval_core", "eval_core.metrics", "eval_metrics"):
            return helper_mod
        return SAFE_MODULE_MAP[name]

    return safe_import


def _timeout_handler(signum: int, frame: Any) -> None:
    raise TimeoutError("Custom metric execution exceeded time limit.")


@contextlib.contextmanager
def execution_timeout(seconds: int = DEFAULT_TIMEOUT_SECONDS):
    """Enforce wall-clock timeout using SIGALRM on Unix systems."""
    if not hasattr(signal, "SIGALRM"):
        yield
        return
    prev_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(max(1, int(seconds)))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev_handler)


def _accepts_context_param(func: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(func)
        params = [
            p for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        return has_varargs or len(params) >= 3
    except (TypeError, ValueError):
        return False


def compile_metric_from_code(
    name: str,
    code: str,
    description: str = "",
    tags: Optional[List[str]] = None,
    threshold: Optional[float] = None,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> Tuple[BaseMetric, str]:
    """
    Validate, safely compile, and resolve a callable or BaseMetric subclass from Python source.
    Supports:
    1. `@register_metric` decorated function
    2. Direct `def score(output, reference[, context]) -> float | dict`
    3. Direct `def custom_metric(output, reference[, context]) -> float | dict`
    4. Any single top-level function or `lambda output, reference: ...`
    5. A subclass of `BaseMetric`
    Returns (metric_instance, captured_stdout).
    """
    validation = validate_metric_code(code)
    if not validation["valid"]:
        raise SandboxError("; ".join(validation["errors"]))

    captured: Dict[str, Any] = {"metric": None}

    def sandbox_register_metric(
        arg: Any = None,
        *,
        name: Optional[str] = None,
        description: str = "",
        tags: Optional[List[str]] = None,
        threshold: Optional[float] = None,
    ) -> Any:
        def _wrap(obj: Any) -> Any:
            captured["metric"] = (obj, description, tags, threshold)
            return obj

        if callable(arg) or (isinstance(arg, type) and issubclass(arg, BaseMetric)):
            return _wrap(arg)
        return _wrap

    helper_namespace: Dict[str, Any] = {
        "tokenize": tokenize,
        "get_ngrams": get_ngrams,
        "clamp_score": clamp_score,
        "calculate_bleu": calculate_bleu,
        "calculate_rouge": calculate_rouge,
        "calculate_rouge_f1": calculate_rouge_f1,
        "calculate_meteor": calculate_meteor,
        "calculate_bertscore": calculate_bertscore,
        "calculate_bertscore_f1": calculate_bertscore_f1,
        "BaseMetric": BaseMetric,
        "FunctionMetric": FunctionMetric,
        "LambdaMetric": LambdaMetric,
        "CompositeMetric": CompositeMetric,
        "ThresholdMetric": ThresholdMetric,
        "MetricResult": MetricResult,
        "BleuMetric": BleuMetric,
        "RougeMetric": RougeMetric,
        "MeteorMetric": MeteorMetric,
        "BertScoreMetric": BertScoreMetric,
        "register_metric": sandbox_register_metric,
    }

    safe_builtins = dict(SAFE_BUILTINS)
    safe_builtins["__import__"] = _make_safe_import(helper_namespace)

    raw_build_class = __builtins__["__build_class__"] if isinstance(__builtins__, dict) else getattr(__builtins__, "__build_class__")

    def safe_build_class(func, name_arg, *bases, **kwargs):
        if kwargs:
            raise SandboxError("Custom metaclasses and class keyword arguments are not permitted.")
        for base in bases:
            if base is not BaseMetric and not (isinstance(base, type) and issubclass(base, BaseMetric)):
                raise SandboxError(f"Custom metric classes may only subclass BaseMetric (got '{getattr(base, '__name__', base)}').")
        return raw_build_class(func, name_arg, *bases)

    safe_builtins["__build_class__"] = safe_build_class

    exec_globals: Dict[str, Any] = {
        "__builtins__": safe_builtins,
        "__name__": "__eval_custom_metric__",
        **helper_namespace,
    }
    exec_locals: Dict[str, Any] = {}

    stripped = code.strip()
    is_lambda_expr = stripped.startswith("lambda")
    stdout_buf = io.StringIO()

    with execution_timeout(timeout_seconds), contextlib.redirect_stdout(stdout_buf):
        if is_lambda_expr:
            fn = eval(stripped, exec_globals, exec_locals)  # AST-validated single lambda expression
            exec_locals["__lambda_metric__"] = fn
        else:
            compiled = compile(code, f"<custom_metric:{name}>", "exec")
            exec(compiled, exec_globals, exec_locals)

    stdout_text = stdout_buf.getvalue()

    # 1. Decorator-captured metric
    if captured["metric"] is not None:
        obj, dec_desc, dec_tags, dec_threshold = captured["metric"]
        eff_desc = description or dec_desc
        eff_tags = tags if tags is not None else dec_tags
        eff_threshold = threshold if threshold is not None else dec_threshold
        if isinstance(obj, type) and issubclass(obj, BaseMetric):
            instance = obj()
            instance.name = name
            if eff_desc:
                instance.description = eff_desc
            if eff_tags is not None:
                instance.tags = list(eff_tags)
            if eff_threshold is not None:
                instance.threshold = eff_threshold
            return instance, stdout_text
        if isinstance(obj, BaseMetric):
            return obj, stdout_text
        if callable(obj):
            return (
                FunctionMetric(
                    name=name,
                    func=obj,
                    description=eff_desc,
                    tags=eff_tags,
                    threshold=eff_threshold,
                    accepts_context=_accepts_context_param(obj),
                ),
                stdout_text,
            )

    # 2. Lambda expression
    if "__lambda_metric__" in exec_locals and callable(exec_locals["__lambda_metric__"]):
        fn = exec_locals["__lambda_metric__"]
        return (
            LambdaMetric(
                name=name,
                func=fn,
                description=description or "Lambda scoring function.",
                tags=tags or ["lambda", "custom"],
                threshold=threshold,
                accepts_context=_accepts_context_param(fn),
            ),
            stdout_text,
        )

    # 3. BaseMetric subclass in locals
    metric_classes = [
        val for key, val in exec_locals.items()
        if not key.startswith("_") and isinstance(val, type) and issubclass(val, BaseMetric) and val is not BaseMetric
    ]
    if metric_classes:
        instance = metric_classes[-1]()
        instance.name = name
        if description:
            instance.description = description
        if tags:
            instance.tags = list(tags)
        if threshold is not None:
            instance.threshold = threshold
        return instance, stdout_text

    # 4. Priority function names, then last user-defined callable
    preferred_names = ("custom_metric", "score", name, "evaluate", "metric")
    for pname in preferred_names:
        candidate = exec_locals.get(pname)
        if callable(candidate) and not isinstance(candidate, type):
            return (
                FunctionMetric(
                    name=name,
                    func=candidate,
                    description=description,
                    tags=tags or ["custom"],
                    threshold=threshold,
                    accepts_context=_accepts_context_param(candidate),
                ),
                stdout_text,
            )

    user_callables = [
        val for key, val in exec_locals.items()
        if not key.startswith("_") and callable(val) and not isinstance(val, type)
    ]
    if user_callables:
        fn = user_callables[-1]
        return (
            FunctionMetric(
                name=name,
                func=fn,
                description=description,
                tags=tags or ["custom"],
                threshold=threshold,
                accepts_context=_accepts_context_param(fn),
            ),
            stdout_text,
        )

    raise SandboxError(
        "No scoring function found. Define a `def custom_metric(output, reference): ...` function, "
        "a `lambda output, reference: ...`, decorate with `@register_metric`, or subclass `BaseMetric`."
    )
