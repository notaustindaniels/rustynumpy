"""Use both C and C++ with an installed wheel and no other array package."""

import importlib
import subprocess
import sys
import tempfile
from pathlib import Path


def check(package, include):
    source = Path(__file__).with_suffix(".c").read_bytes()
    for suffix in ("c", "cpp"):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            name = "client." + suffix
            (work / name).write_bytes(source)
            (work / "setup.py").write_text(
                "from setuptools import Extension, setup\n"
                "setup(name='client', packages=[], ext_modules=["
                f"Extension('client', [{name!r}], include_dirs=[{include!r}])])\n",
                encoding="utf-8",
            )
            subprocess.run(
                [sys.executable, "setup.py", "build_ext", "--inplace"],
                check=True,
                cwd=work,
            )
            # Start with just the client in a fresh interpreter. Its capsule
            # imports must find the same package that supplied the headers.
            subprocess.run(
                [sys.executable, "-I", __file__, package, temp],
                check=True,
                cwd=work,
            )
            print("Installed headers and capsule imports passed", package, suffix)


def exercise(package, directory):
    sys.path.insert(0, directory)
    import client

    assert package in sys.modules
    assert not ({"numpy", "rustynumpy"} - {package}) & sys.modules.keys()
    np = sys.modules[package]
    a = client.make_array()
    assert type(a) is np.ndarray
    assert a.dtype == np.dtype("i")
    assert a.tolist() == [[-2, -1, 0], [1, 2, 3]]
    assert np.add.reduce(a).tolist() == [-1, 1, 3]


if __name__ == "__main__":
    package = sys.argv[1]
    if len(sys.argv) == 3:
        exercise(package, sys.argv[2])
    else:
        check(package, importlib.import_module(package).get_include())
