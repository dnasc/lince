"""Size limits on files and functions (docs/decisions.md, 2026-12-09, size gate).

Files and functions over a limit on 2026-12-09 are listed at that day's size. An entry may only
shrink: growing past it fails, and so does an entry that is back under the limit.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY_FILE_LIMIT = 600
FUNCTION_LIMIT = 60
RS_FILE_LIMIT = 800

PY_FILE_EXCEPTIONS = {
    "src/lince/cli.py": 644,
    "src/lince/disambiguate.py": 1222,
    "src/lince/experiment.py": 788,
    "src/lince/kb.py": 1075,
    "src/lince/project.py": 1117,
}

RS_FILE_EXCEPTIONS = {
    "rust/lince_core/src/engine.rs": 2159,
}

FUNCTION_EXCEPTIONS = {
    "src/lince/annotate.py:annotate_corpus": 99,
    "src/lince/api.py:create_app": 137,
    "src/lince/build.py:build_dense": 62,
    "src/lince/cli.py:_main": 361,
    "src/lince/cli.py:_project_command": 91,
    "src/lince/disambiguate.py:Disambiguator._candidates": 86,
    "src/lince/disambiguate.py:Disambiguator._cheap_columns": 105,
    "src/lince/disambiguate.py:Disambiguator._extra_graph_columns": 69,
    "src/lince/disambiguate.py:Disambiguator._features": 79,
    "src/lince/disambiguate.py:Disambiguator.run": 107,
    "src/lince/experiment.py:fit_second_stage": 64,
    "src/lince/experiment.py:parse_experiment": 65,
    "src/lince/experiment.py:render_markdown": 86,
    "src/lince/experiment.py:run_experiment": 128,
    "src/lince/experiment.py:summarise": 70,
    "src/lince/features.py:_leaf": 88,
    "src/lince/kb.py:KnowledgeBase._remove": 64,
    "src/lince/kb.py:KnowledgeBase._sql_search_tokens": 62,
    "src/lince/kb.py:KnowledgeBase.apply_delta": 118,
    "src/lince/memindex.py:MemIndex.merged": 82,
    "src/lince/project.py:Builder._kb": 86,
    "src/lince/project.py:Project.refresh": 85,
    "src/lince/rust_engine.py:make_engine": 97,
    "src/lince/training.py:evaluate_project": 64,
    "src/lince/training.py:train_project": 216,
}


def file_lengths(paths: list[Path], root: Path) -> dict[str, int]:
    return {p.relative_to(root).as_posix(): len(p.read_text().splitlines()) for p in paths}


def function_lengths(paths: list[Path], root: Path) -> dict[str, int]:
    """Lines per def, nested and methods included, keyed `path:Qualified.name`."""
    out: dict[str, int] = {}

    def walk(node: ast.AST, path: str, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                name = prefix + child.name
                if not isinstance(child, ast.ClassDef):
                    out[f"{path}:{name}"] = (child.end_lineno or child.lineno) - child.lineno + 1
                walk(child, path, name + ".")
            else:
                walk(child, path, prefix)

    for p in paths:
        walk(ast.parse(p.read_text()), p.relative_to(root).as_posix(), "")
    return out


def violations(measured: dict[str, int], limit: int, exceptions: dict[str, int]) -> list[str]:
    errors = []
    for name, size in sorted(measured.items()):
        if size <= limit:
            continue
        allowed = exceptions.get(name)
        if allowed is None:
            errors.append(f"{name}: {size} lines, limit {limit}")
        elif size > allowed:
            errors.append(f"{name}: {size} lines, grew past its exception of {allowed}")
    for name in sorted(exceptions):
        if measured.get(name, 0) <= limit:
            errors.append(f"{name}: within the limit of {limit} now, delete its exception")
    return errors


def _py_files() -> list[Path]:
    return sorted((ROOT / "src" / "lince").rglob("*.py"))


def test_python_files_within_limit() -> None:
    assert violations(file_lengths(_py_files(), ROOT), PY_FILE_LIMIT, PY_FILE_EXCEPTIONS) == []


def test_functions_within_limit() -> None:
    measured = function_lengths(_py_files(), ROOT)
    assert violations(measured, FUNCTION_LIMIT, FUNCTION_EXCEPTIONS) == []


def test_rust_files_within_limit() -> None:
    paths = sorted((ROOT / "rust" / "lince_core" / "src").glob("*.rs"))
    assert violations(file_lengths(paths, ROOT), RS_FILE_LIMIT, RS_FILE_EXCEPTIONS) == []


def test_checker_flags_oversized_grown_and_stale(tmp_path: Path) -> None:
    big = tmp_path / "big.py"
    body = "\n".join(f"    x{i} = {i}" for i in range(70))
    big.write_text(f"def long():\n{body}\n\n\ndef short():\n    return 1\n")
    files = file_lengths([big], tmp_path)
    funcs = function_lengths([big], tmp_path)
    assert funcs == {"big.py:long": 71, "big.py:short": 2}

    assert violations(files, 50, {}) == ["big.py: 75 lines, limit 50"]
    assert violations(funcs, 60, {}) == ["big.py:long: 71 lines, limit 60"]
    assert violations(funcs, 60, {"big.py:long": 71}) == []
    assert violations(funcs, 60, {"big.py:long": 65}) == [
        "big.py:long: 71 lines, grew past its exception of 65"
    ]
    assert violations(funcs, 60, {"big.py:long": 71, "big.py:short": 70}) == [
        "big.py:short: within the limit of 60 now, delete its exception"
    ]
    assert violations(files, 600, {"big.py": 700}) == [
        "big.py: within the limit of 600 now, delete its exception"
    ]
