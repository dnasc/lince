import lince


def test_package_exposes_version() -> None:
    assert lince.__version__ == "0.1.0"
