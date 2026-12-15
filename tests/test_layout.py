"""Size, complexity and argument limits (docs/decisions.md, 2026-12-15, Python limits).

Files and functions over a limit when it was set are listed at that day's size. An entry may only
shrink: growing past it fails, and so does an entry that is back under the limit.
"""

import ast
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY_FILE_LIMIT = 500
FUNCTION_LIMIT = 50
RS_FILE_LIMIT = 500
COMPLEXITY_LIMIT = 10
ARGUMENT_LIMIT = 5

PY_FILE_EXCEPTIONS = {
    "src/lince/index/memindex.py": 600,
    "src/lince/serving/api.py": 575,
    "src/lince/project/training.py": 551,
    "src/lince/kb/versions.py": 501,
}

RS_FILE_EXCEPTIONS: dict[str, int] = {}

FUNCTION_EXCEPTIONS = {
    "src/lince/artefacts/build.py:build_dense": 62,
    "src/lince/artefacts/build.py:build_fastrp": 55,
    "src/lince/artefacts/gnn.py:gnn_columns": 55,
    "src/lince/artefacts/gnn.py:make_model": 55,
    "src/lince/artefacts/patches.py:apply_patch": 59,
    "src/lince/engines/annotate.py:annotate_corpus": 99,
    "src/lince/engines/rust.py:make_engine": 97,
    "src/lince/experiments/prune_oof.py:fit_bundle": 56,
    "src/lince/experiments/prune_oof.py:oof_table": 54,
    "src/lince/experiments/runner.py:run_experiment": 53,
    "src/lince/experiments/second_stage.py:fit_second_stage": 58,
    "src/lince/features/cache.py:FeatureStore._extract": 53,
    "src/lince/features/columns.py:Columns._extra_graph_columns": 68,
    "src/lince/features/columns.py:Columns.cheap_columns": 105,
    "src/lince/features/columns.py:Columns.features": 58,
    "src/lince/features/columns.py:Columns.second_columns": 53,
    "src/lince/features/registry.py:_leaf": 88,
    "src/lince/index/memindex.py:MemIndex.build": 60,
    "src/lince/index/memindex.py:MemIndex.merged": 82,
    "src/lince/kb/versions.py:record_touched": 52,
    "src/lince/project/training.py:_Trainer.ranker": 53,
    "src/lince/ranking/disambiguate.py:Disambiguator.run": 107,
    "src/lince/ranking/modelcard.py:check_model_card": 54,
    "src/lince/serving/api.py:app_from_env": 58,
}

COMPLEXITY_EXCEPTIONS = {
    "src/lince/artefacts/patches.py:apply_patch": 16,
    "src/lince/engines/annotate.py:annotate_corpus": 13,
    "src/lince/engines/rust.py:_add_extras": 11,
    "src/lince/engines/rust.py:make_engine": 11,
    "src/lince/features/columns.py:Columns._extra_graph_columns": 14,
    "src/lince/index/candidates.py:Candidates._add_labels": 11,
    "src/lince/ranking/disambiguate.py:Disambiguator.run": 19,
    "src/lince/ranking/modelcard.py:check_model_card": 12,
}

ARGUMENT_EXCEPTIONS = {
    "src/lince/artefacts/build.py:build_dense": 10,
    "src/lince/artefacts/build.py:build_fastrp": 7,
    "src/lince/artefacts/build.py:build_type_index": 6,
    "src/lince/artefacts/gnn.py:gnn_columns": 7,
    "src/lince/artefacts/gnn.py:make_model": 9,
    "src/lince/artefacts/types.py:build_vocab": 7,
    "src/lince/engines/annotate.py:annotate_corpus": 12,
    "src/lince/engines/annotate.py:open_engine": 7,
    "src/lince/engines/rust.py:_add_extras": 7,
    "src/lince/engines/rust.py:make_engine": 14,
    "src/lince/experiments/prune_oof.py:_fold_card": 6,
    "src/lince/experiments/prune_oof.py:fit_bundle": 8,
    "src/lince/experiments/prune_oof.py:oof_table": 6,
    "src/lince/experiments/runner.py:run_experiment": 11,
    "src/lince/experiments/runner.py:run_ident": 6,
    "src/lince/experiments/second_stage.py:fit_second_stage": 8,
    "src/lince/experiments/second_stage.py:fit_second_stage.fit": 7,
    "src/lince/experiments/second_stage.py:second_latency": 7,
    "src/lince/features/cache.py:key_parts": 6,
    "src/lince/graph/signals.py:ppr_mass": 7,
    "src/lince/graph/signals.py:type_coherence": 6,
    "src/lince/kb/store.py:KnowledgeBase.__init__": 6,
    "src/lince/kb/store.py:KnowledgeBase.apply_delta": 6,
    "src/lince/kb/versions.py:_commit": 6,
    "src/lince/kb/versions.py:apply_delta": 8,
    "src/lince/kb/versions.py:publish": 8,
    "src/lince/kb/versions.py:record_touched": 6,
    "src/lince/project/manifest.py:Manifest.record_refresh": 6,
    "src/lince/project/refresh.py:refresh_project": 6,
    "src/lince/project/training.py:fit_catboost": 15,
    "src/lince/ranking/prune.py:keep_best": 6,
    "src/lince/ranking/rerank.py:RerankingDisambiguator.__init__": 7,
    "src/lince/serving/api.py:_Routes.__init__": 7,
    "src/lince/serving/api.py:_Routes.delta": 6,
    "src/lince/serving/api.py:_delta_spec": 6,
    "src/lince/serving/api.py:create_app": 8,
    "src/lince/serving/api.py:project_batch_engine": 6,
}


def file_lengths(paths: list[Path], root: Path) -> dict[str, int]:
    return {p.relative_to(root).as_posix(): len(p.read_text().splitlines()) for p in paths}


def _defs(paths: list[Path], root: Path) -> dict[tuple[str, int], tuple[str, int]]:
    """(path, def line) -> (`path:Qualified.name`, lines), nested defs and methods included."""
    out: dict[tuple[str, int], tuple[str, int]] = {}

    def walk(node: ast.AST, path: str, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                name = prefix + child.name
                if not isinstance(child, ast.ClassDef):
                    size = (child.end_lineno or child.lineno) - child.lineno + 1
                    out[(path, child.lineno)] = (f"{path}:{name}", size)
                walk(child, path, name + ".")
            else:
                walk(child, path, prefix)

    for p in paths:
        walk(ast.parse(p.read_text()), p.relative_to(root).as_posix(), "")
    return out


def function_lengths(paths: list[Path], root: Path) -> dict[str, int]:
    return dict(_defs(paths, root).values())


def ruff_metrics(paths: list[Path], root: Path) -> tuple[dict[str, int], dict[str, int]]:
    """Ruff's C901 complexity and PLR0913 argument count (`self` and `cls` not counted) of each function over
    COMPLEXITY_LIMIT or ARGUMENT_LIMIT. Ruff measures, so the numbers match `ruff check`; ruff
    cannot hold a per-function ceiling itself, which is why the exceptions live here."""
    out = subprocess.run(  # noqa: S603 (fixed arguments, the venv's own ruff)
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            "--isolated",
            "--ignore-noqa",
            "--exit-zero",
            "--select",
            "C901,PLR0913",
            "--output-format",
            "json",
            "--config",
            f"lint.mccabe.max-complexity={COMPLEXITY_LIMIT}",
            "--config",
            f"lint.pylint.max-args={ARGUMENT_LIMIT}",
            *map(str, paths),
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=root,
    ).stdout
    names = _defs(paths, root)
    complexity: dict[str, int] = {}
    arguments: dict[str, int] = {}
    for d in json.loads(out):
        path = Path(d["filename"]).resolve().relative_to(root.resolve()).as_posix()
        name = names[(path, d["location"]["row"])][0]
        value = int(d["message"].rsplit("(", 1)[1].split(" > ")[0])
        if d["code"] == "C901":
            complexity[name] = value
        elif d["code"] == "PLR0913":
            arguments[name] = value
    return complexity, arguments


def violations(
    measured: dict[str, int], limit: int, exceptions: dict[str, int], unit: str = "lines"
) -> list[str]:
    errors = []
    for name, size in sorted(measured.items()):
        if size <= limit:
            continue
        allowed = exceptions.get(name)
        if allowed is None:
            errors.append(f"{name}: {size} {unit}, limit {limit}")
        elif size > allowed:
            errors.append(f"{name}: {size} {unit}, grew past its exception of {allowed}")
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


def test_complexity_and_arguments_within_limit() -> None:
    complexity, arguments = ruff_metrics(_py_files(), ROOT)
    errors = violations(complexity, COMPLEXITY_LIMIT, COMPLEXITY_EXCEPTIONS, "complexity")
    assert errors + violations(arguments, ARGUMENT_LIMIT, ARGUMENT_EXCEPTIONS, "arguments") == []


def test_rust_files_within_limit() -> None:
    paths = sorted((ROOT / "rust" / "lince_core" / "src").rglob("*.rs"))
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


def test_ruff_metrics_name_complex_and_wide_functions(tmp_path: Path) -> None:
    branches = "\n".join(f"        if x == {i}:\n            return {i}" for i in range(11))
    (tmp_path / "m.py").write_text(
        "class C:\n"
        "    def wide(self, a, b, c, d, e, f):\n        return a\n\n"
        f"    def branchy(self, x):\n{branches}\n        return -1\n\n\n"
        "def narrow(a, b):\n    return a\n"
    )
    complexity, arguments = ruff_metrics([tmp_path / "m.py"], tmp_path)
    assert complexity == {"m.py:C.branchy": 12}
    assert arguments == {"m.py:C.wide": 6}
    assert violations(arguments, ARGUMENT_LIMIT, {"m.py:C.wide": 6}, "arguments") == []
    assert violations(complexity, COMPLEXITY_LIMIT, {"m.py:C.branchy": 11}, "complexity") == [
        "m.py:C.branchy: 12 complexity, grew past its exception of 11"
    ]
