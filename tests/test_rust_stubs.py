import ast
import inspect
import re
import textwrap
from pathlib import Path

import pytest


def test_installed_stub_covers_public_bindings():
    bindings = pytest.importorskip("lince_core")
    package = Path(inspect.getfile(bindings)).parent
    assert (package / "py.typed").is_file()
    stub = ast.parse((package / "__init__.pyi").read_text())
    declarations = {
        item.name: item for item in stub.body if isinstance(item, (ast.ClassDef, ast.FunctionDef))
    }
    assert declarations.keys() == set(bindings.__all__)

    for name, declaration in declarations.items():
        if isinstance(declaration, ast.ClassDef):
            native = vars(getattr(bindings, name))
            public = {member for member in native if not member.startswith("_")}
            typed = {
                item.name
                for item in declaration.body
                if isinstance(item, ast.FunctionDef) and not item.name.startswith("_")
            }
            assert public == typed


LIB_RS = Path(__file__).resolve().parents[1] / "rust" / "lince_core" / "src" / "lib.rs"
OVERRIDE = re.compile(
    r'gen_stub_pyfunction\(python = r#"(?P<stub>.*?)"#\)\s*\)\]\s*#\[pyfunction\]\s*'
    r"(?:#\[pyo3\(signature = \((?P<signature>[^)]*)\)\)\]\s*)?"
    r"fn (?P<name>\w+)(?:<[^>]*>)?\((?P<params>.*?)\)\s*->\s*(?P<ret>[^{]+)\{",
    re.S,
)
NUMPY = {"f16": "float16", "f32": "float32", "f64": "float64", "i32": "int32", "i64": "int64"}
NUMPY |= {"u32": "uint32", "u64": "uint64"}
SCALARS = {"usize": "int", "i64": "int", "u32": "int", "f32": "float", "f64": "float"}
SCALARS |= {"bool": "bool", "String": "str", "&str": "str"}


def _split_top(text: str) -> list[str]:
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "<(":
            depth += 1
        elif ch in ">)":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return [p.strip() for p in parts if p.strip()]


def python_type(rust: str) -> str:
    """The Python annotation pyo3-stub-gen would write for the Rust types the overrides use."""
    rust = re.sub(r"'\w+,\s*", "", rust.strip())
    if m := re.fullmatch(r"(?:PyResult|Bound)<(.*)>", rust, re.S):
        return python_type(m.group(1))
    if m := re.fullmatch(r"Option<(.*)>", rust, re.S):
        return f"{python_type(m.group(1))} | None"
    if m := re.fullmatch(r"(?:PyReadonlyArray[12]|PyArray[12])<(\w+)>", rust):
        return f"numpy.typing.NDArray[numpy.{NUMPY[m.group(1)]}]"
    if rust.startswith("(") and rust.endswith(")"):
        return f"tuple[{', '.join(python_type(t) for t in _split_top(rust[1:-1]))}]"
    return SCALARS[rust]


def override_mismatches(source: str) -> list[str]:
    """Differences between each hand-written `gen_stub_pyfunction(python = ...)` stub and the
    `#[pyfunction]` under it: names, order, defaults, types, return type, docstring."""
    found = list(OVERRIDE.finditer(source))
    assert found, "no python= stub override found; delete this test if none is left"
    errors = []
    for m in found:
        name = m["name"]
        stub = ast.parse(textwrap.dedent(m["stub"]))
        (fn,) = [n for n in stub.body if isinstance(n, ast.FunctionDef)]
        params = [p.split(":", 1) for p in _split_top(m["params"])]
        params = [(n.strip(), t) for n, t in params if not t.strip().startswith("Python<")]
        rust = [(n, ast.unparse(ast.parse(python_type(t), mode="eval"))) for n, t in params]
        args = fn.args.args
        typed = [(a.arg, ast.unparse(a.annotation) if a.annotation else "") for a in args]
        if fn.name != name:
            errors.append(f"{name}: stub is named {fn.name}")
        if typed != rust:
            errors.append(f"{name}: stub parameters {typed} != Rust {rust}")
        defaults = [s.split("=")[0].strip() for s in _split_top(m["signature"] or "") if "=" in s]
        stub_defaults = [a.arg for a in args[len(args) - len(fn.args.defaults) :]]
        if defaults != stub_defaults:
            errors.append(f"{name}: defaults on {stub_defaults} in the stub, {defaults} in Rust")
        ret = ast.unparse(ast.parse(python_type(m["ret"]), mode="eval"))
        if fn.returns is None or ast.unparse(fn.returns) != ret:
            errors.append(
                f"{name}: stub returns {fn.returns and ast.unparse(fn.returns)}, Rust {ret}"
            )
        before = source[: m.start()].rsplit("\n#[cfg_attr(", 1)[0].splitlines()
        doc = []
        for line in reversed(before):
            if not line.startswith("//"):
                break
            if line.startswith("///"):
                doc.insert(0, line[3:].strip())
        if (ast.get_docstring(fn) or "") != "\n".join(doc):
            errors.append(f"{name}: stub docstring differs from the Rust doc comment")
    return errors


def test_hand_written_stub_overrides_match_the_rust_signature():
    assert override_mismatches(LIB_RS.read_text()) == []


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("    k: usize,\n) -> PyResult<(Bound", "    k: f32,\n) -> PyResult<(Bound", "parameters"),
        (
            "bonus: Option<PyReadonlyArray1<'py, f32>>,",
            "extra: PyReadonlyArray1<'py, f32>,",
            "parameters",
        ),
        ("Bound<'py, PyArray1<f32>>)>", "Bound<'py, PyArray1<f64>>)>", "returns"),
        ("(vectors, ids, q, bonus, k)", "(vectors, ids, q, bonus, k=10)", "defaults"),
        ("/// Top-k of dot(vectors[id], q)", "/// Top-k of dot(vectors[i], q)", "docstring"),
    ],
)
def test_override_check_sees_drift(old: str, new: str, expected: str):
    source = LIB_RS.read_text()
    assert source.count(old) == 1
    errors = override_mismatches(source.replace(old, new))
    assert len(errors) == 1
    assert expected in errors[0]
