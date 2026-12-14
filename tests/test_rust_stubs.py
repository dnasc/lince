import ast
import inspect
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
