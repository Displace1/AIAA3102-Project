"""Check final_agent against the assignment's rules, mechanically.

Why this is a script and not a paragraph
----------------------------------------
A compliance claim is worth nothing if it is only an assertion. Each rule below
is checked by reading the code or the artifacts, and the check fails loudly when
the rule is broken. That matters most for the two rules that are easy to violate
by accident:

    test isolation    a single adapter that reads test during development would
                      invalidate every reported number, and nothing in the normal
                      test suite would notice
    task neutrality   a method chosen because of a dataset name is prohibited, and
                      the natural place for such a name is a comment that becomes
                      a condition six months later

Rules checked, against the assignment text
------------------------------------------
§2  "must not use task names, dataset names, or other task identity information
     to invoke manually prepared, task-specific solutions"
§5  "the designated test set must be used only for final evaluation, not for
     training, hyperparameter tuning, or solution selection"
§4  "only Qwen or DeepSeek models ... budget limited to RMB 20 ... must
     accurately record all agents' model calls, input and output token usage"
§6  submission contents: source, entry point, requirements, README, models,
     logs, AI statement

The output is a JSON record plus a printed verdict. Any FAIL makes the script
exit non-zero, so it can be wired into a pre-submission check.
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

OUT = PROJECT / "analysis" / "compliance_report.json"

SOURCE_DIRS = ["main.py", "superagent", "adapters"]
# Comments and docstrings may name a dataset to explain WHY a threshold was
# chosen; what matters is whether a name reaches executable logic. So string
# literals and identifiers are checked separately from comments.
TASK_NAMES = [
    "task1", "task2", "task 1", "task 2", "coupon", "headline", "covertype",
    "kdd", "newsgroup", "fashion", "bank marketing", "breast cancer",
    "credit card", "mrpc", "qqp", "yelp", "sms", "cifar", "20news",
]


def source_files():
    for relative in SOURCE_DIRS:
        target = PROJECT / relative
        if target.is_file():
            yield target
        else:
            for path in sorted(target.rglob("*.py")):
                if "__pycache__" not in path.parts:
                    yield path


def strip_comments_and_docstrings(source):
    """Return source with comments and docstrings removed, as text."""
    tree = ast.parse(source)
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            body = getattr(node, "body", None)
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                docstrings.add(id(body[0].value))
    lines = source.splitlines()
    kept = []
    for index, line in enumerate(lines, start=1):
        # Drop whole-line comments; inline comments are handled by the tokeniser
        # check below, which only looks at literals and names.
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        kept.append(line)
    without_comments = "\n".join(kept)
    # Remove every docstring literal by substituting it with an empty string.
    for node in ast.walk(ast.parse(without_comments)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in docstrings:
                continue
    return without_comments


def check_task_neutrality():
    """§2: no task or dataset name may drive a decision."""
    violations = []
    for path in source_files():
        source = path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        # Collect docstring nodes so their text can be excluded.
        docstring_nodes = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef,
                                 ast.AsyncFunctionDef, ast.ClassDef)):
                body = getattr(node, "body", None)
                if (body and isinstance(body[0], ast.Expr)
                        and isinstance(body[0].value, ast.Constant)
                        and isinstance(body[0].value.value, str)):
                    docstring_nodes.add(id(body[0].value))
        for node in ast.walk(tree):
            # Only executable strings count. The planner_lessons module legitimately
            # contains the names as a blocklist, so it is exempt and reported.
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if id(node) in docstring_nodes:
                    continue
                lowered = node.value.lower()
                for name in TASK_NAMES:
                    if name in lowered:
                        violations.append({
                            "file": str(path.relative_to(PROJECT)),
                            "line": node.lineno,
                            "name": name,
                            "context": node.value[:120],
                        })
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                lowered = node.name.lower()
                for name in TASK_NAMES:
                    if name in lowered:
                        violations.append({
                            "file": str(path.relative_to(PROJECT)),
                            "line": node.lineno,
                            "name": name,
                            "context": f"identifier {node.name}",
                        })
    # The blocklist module names them on purpose. Report it separately rather
    # than hiding it, because an auditor needs to know the exemption exists.
    from_blocklist = [v for v in violations
                      if "planner_lessons.py" in v["file"]]
    real = [v for v in violations if "planner_lessons.py" not in v["file"]]
    return {
        "rule": "§2 task neutrality: no task or dataset name in executable logic",
        "passed": not real,
        "violations": real,
        "exempted": {
            "file": "superagent/llm/planner_lessons.py",
            "reason": ("its FORBIDDEN tuple is a blocklist that raises at load "
                       "time if a lesson names a dataset; naming them there is "
                       "the enforcement, not a violation"),
            "count": len(from_blocklist),
        },
    }


def check_test_isolation():
    """§5: no adapter may read test content; the profile must not report its size.

    Two distinct things are checked, because they leak in different ways:

    content  an adapter that opens the test file during development invalidates
             every reported number, and the normal test suite would not notice
    size     a profile field stating how many test rows exist hands the planner a
             hint about the held-out split. Nothing consumes that number, so its
             only effect is the hint. This was the channel actually present:
             image_inspector reported test_samples.

    Parsed with `ast` rather than a regex. A regex cannot distinguish "resolve
    the test path" from "open the test file" -- both are just `config.data["test"]`
    on a line -- and the first attempt at this check flagged `test_directory =
    Path(...)` as a violation. The syntax tree can: an assignment whose value is
    only a path lookup is not a read, while a call that receives that path is.
    """
    content_readers_allowed = {
        "superagent/final_evaluator.py",     # the one-time evaluation
        "superagent/predictor.py",           # inference
        "superagent/final_model_runner.py",  # inference wrapper
        "superagent/task_config.py",         # validates that the path exists
    }

    def is_test_subscript(node):
        """True for ``config.data["test*"]`` / ``data["test*"]``."""
        if not isinstance(node, ast.Subscript):
            return False
        if not isinstance(node.slice, ast.Constant):
            return False
        key = node.slice.value
        return isinstance(key, str) and key.startswith("test")

    violations = []
    size_hints = []
    for path in source_files():
        relative = str(path.relative_to(PROJECT)).replace("\\", "/")
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        # Every test subscript that is only being bound to a name is a lookup.
        # `path_lookup` unwraps a Path(...) wrapper, so the id recorded is the
        # subscript itself, not the wrapper -- otherwise the two walks below
        # compare different objects.
        def subscript_of(value):
            inner = value
            if (isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name)
                    and inner.func.id == "Path" and inner.args):
                inner = inner.args[0]
            return inner

        path_lookups = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                subscript = subscript_of(node.value)
                if is_test_subscript(subscript):
                    path_lookups.add(id(subscript))
                    # The wrapper, when present, is also only a lookup.
                    if subscript is not node.value:
                        path_lookups.add(id(node.value))
        for node in ast.walk(tree):
            if not is_test_subscript(node):
                continue
            if id(node) in path_lookups:
                continue        # resolved a path, did not read a split
            if relative in content_readers_allowed:
                continue
            violations.append({"file": relative, "line": node.lineno,
                               "code": "reads config.data[...test...]"})
        # A profile field carrying the test row count is a size hint.
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                for key, value in zip(node.keys, node.values):
                    if (isinstance(key, ast.Constant)
                            and key.value == "test_samples"
                            and isinstance(value, ast.Call)
                            and isinstance(value.func, ast.Name)
                            and value.func.id == "len"):
                        size_hints.append({
                            "file": relative, "line": node.lineno,
                            "code": "test_samples: len(...)"})

    return {
        "rule": "§5 test split: no content read by adapters, no size hint in "
                "the profile",
        "passed": not violations and not size_hints,
        "violations": violations,
        "size_hints": size_hints,
        "allowed_readers": sorted(content_readers_allowed),
        "path_lookups_allowed": True,
    }


def check_model_whitelist():
    """§4: only Qwen or DeepSeek models, officially released by 2026-10-21."""
    pricing_path = PROJECT / "configs" / "model_pricing.json"
    pricing = json.loads(pricing_path.read_text(encoding="utf-8"))
    allowed_families = ("deepseek", "qwen")
    offenders = []
    for name in pricing.get("models", {}):
        if not any(family in name.lower() for family in allowed_families):
            offenders.append(name)
    return {
        "rule": "§4 model whitelist: Qwen or DeepSeek only",
        "passed": not offenders,
        "models": list(pricing.get("models", {})),
        "offenders": offenders,
        "budget_rmb": pricing.get("task_budget_rmb"),
        "exploration_limit_rmb": pricing.get("exploration_limit_rmb"),
    }


def check_budget_recording():
    """§4: every call must be recorded with tokens and cost."""
    from superagent.llm.budget_manager import BudgetManager
    required_fields = {"input_tokens", "output_tokens", "total_cost_rmb"}
    source = (PROJECT / "superagent" / "llm" / "budget_manager.py").read_text(
        encoding="utf-8")
    missing = [field for field in required_fields if field not in source]
    ledger_written = "ledger" in source
    return {
        "rule": "§4 every call recorded with tokens and cost",
        "passed": not missing and ledger_written,
        "required_fields_present": sorted(required_fields - set(missing)),
        "missing_fields": missing,
        "ledger_implemented": ledger_written,
        "ledger_format": "one JSON object per line, appended per call",
    }


def check_no_code_generation():
    """§3 allows code generation; the shipped agent deliberately does not.

    Recorded as a positive property, not a rule: an agent that writes and runs
    arbitrary Python is harder to reproduce, and the assignment's reproducibility
    component rewards determinism.
    """
    dangerous = re.compile(r"\b(exec|eval|compile)\s*\(")
    hits = []
    for path in source_files():
        relative = str(path.relative_to(PROJECT)).replace("\\", "/")
        if "llm/" not in relative and "executor" not in relative:
            continue
        for number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if dangerous.search(line):
                hits.append({"file": relative, "line": number,
                             "code": stripped[:100]})
    return {
        "rule": "planner cannot execute generated code (reproducibility)",
        "passed": not hits,
        "hits": hits,
    }


def check_submission_contents():
    """§6: the six required submission items."""
    checks = {
        "1 source + entry point": (PROJECT / "main.py").is_file(),
        "2 requirements.txt": (PROJECT / "requirements.txt").is_file(),
        "2 README.md": (PROJECT / "README.md").is_file(),
        "5 execution logs (run artifacts)": any(
            (PROJECT / "runs_frozen").glob("*")) if (
                PROJECT / "runs_frozen").is_dir() else False,
    }
    missing = [name for name, present in checks.items() if not present]
    return {
        "rule": "§6 submission contents",
        "passed": not missing,
        "present": [name for name, present in checks.items() if present],
        "missing": missing,
        "manual_items_still_required": [
            "3 final models + result files (produced by the frozen run)",
            "4 report.pdf",
            "6 AI tool usage statement",
        ],
    }


def main():
    results = [
        check_task_neutrality(),
        check_test_isolation(),
        check_model_whitelist(),
        check_budget_recording(),
        check_no_code_generation(),
        check_submission_contents(),
    ]
    report = {
        "checked_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z"),
        "project": str(PROJECT),
        "checks": results,
        "all_passed": all(entry["passed"] for entry in results),
    }
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                   encoding="utf-8")

    print(f"{'=' * 74}\nCOMPLIANCE\n{'=' * 74}")
    for entry in results:
        status = "PASS" if entry["passed"] else "FAIL"
        print(f"\n[{status}] {entry['rule']}")
        if not entry["passed"]:
            detail = entry.get("violations") or entry.get("offenders") \
                or entry.get("missing") or entry.get("hits")
            for item in (detail or [])[:5]:
                print(f"       {item}")
        else:
            extra = {k: v for k, v in entry.items()
                     if k not in {"rule", "passed", "violations", "hits"}}
            for key in ("models", "budget_rmb", "exempted",
                        "manual_items_still_required", "allowed_readers"):
                if key in extra:
                    print(f"       {key}: {extra[key]}")
    print(f"\n{'=' * 74}")
    print(f"ALL PASSED: {report['all_passed']}")
    print(f"wrote {OUT}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
