"""tools/python/assemble.py and running NumPy's tests against its package."""

import json
import os
import pathlib
import subprocess
import sys

import pytest
from conftest import ROOT, TOOLS, library

ASSEMBLE = TOOLS / "assemble.py"


def run(*args, **env):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | env
    return subprocess.run([sys.executable, *map(str, args)], env=env, capture_output=True, text=True)


def which(package):
    """Where Python finds the compiled module of the package."""
    code = "import importlib.machinery as m, sys; print(m.PathFinder.find_spec('numpy').origin)"
    return run("-c", code, PYTHONPATH=str(package.parent)).stdout.strip()


@pytest.mark.parametrize("copy", [False, True])
def test_package(tmp_path, copy):
    out = tmp_path / "somewhere/numpy"
    out.parent.mkdir()
    for _ in range(2):  # the second one replaces the first
        done = run(ASSEMBLE, "--lib", library(), "--out", out, *["--copy"] * copy)
        assert done.returncode == 0, done.stderr
    assert os.listdir(out.parent) == ["numpy"]
    assert which(out) == str(out / "__init__.py")
    names = json.loads((TOOLS / "exports.json").read_text(encoding="utf8"))
    assert len(names) == 19
    compiled = [p for p in out.rglob("*") if p.suffix in (".so", ".pyd") and p.name != f"_rustynumpy{p.suffix}"]
    assert {str(p.relative_to(out.parent)).split(".")[0].replace(os.sep, ".") for p in compiled} == set(names)
    libraries = {p.resolve() for p in compiled}
    assert libraries == ({out / f"_rustynumpy{library().suffix}"} if copy else {library()})
    if copy:
        assert not any(p.is_symlink() for p in out.rglob("*.py"))
        (out.parent / "moved").mkdir()
        out = out.rename(out.parent / "moved/numpy")
    code = "import sys\ntry: import numpy\nexcept NotImplementedError: pass\n"
    code += "print(sys.modules['numpy._core._multiarray_umath'].__file__)"
    done = run("-c", code, PYTHONPATH=str(out.parent))
    assert pathlib.Path(done.stdout.strip()).parent == out / "_core", done.stderr


def test_errors(tmp_path):
    def message(*args):
        done = run(ASSEMBLE, *args)
        assert done.returncode == 1
        return done.stderr.strip()

    assert message("--lib", tmp_path / "x.so", "--out", tmp_path / "numpy").endswith("x.so does not exist")
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine/file").write_text("precious")
    assert "is not a package made by this script" in message("--lib", library(), "--out", tmp_path / "mine")
    assert (tmp_path / "mine/file").read_text() == "precious"
    (tmp_path / "version.py").write_text('version = "1.0"\n')
    assert "is NumPy 1.0, not 2.5.3" in message("--lib", library(), "--out", tmp_path / "n", "--numpy", tmp_path)
    done = run(ASSEMBLE, "--out", tmp_path / "n", CARGO_TARGET_DIR=str(tmp_path))
    assert done.returncode == 1 and "cargo build -p rustynumpy-python" in done.stderr


def test_failed_import_can_be_tried_again():
    """`import numpy` that stops half way leaves the compiled module, which cannot start twice."""
    code = """
import sys
for _ in range(3):
    try:
        import numpy
        print("ok")
    except NotImplementedError as e:
        print("ok")
"""
    done = run("-c", code, PYTHONPATH=str(ROOT / "build/python"))
    assert done.stdout.split() == ["ok"] * 3, done.stderr


def test_acceptance_runner_uses_the_package():
    relative = os.path.relpath(ROOT / "build/python")
    done = run(ROOT / "tools/acceptance/run.py", "-n", "1", "--only", "_core/tests/test_abc.py", PYTHONPATH=relative)
    assert "Traceback" not in done.stderr, done.stderr
