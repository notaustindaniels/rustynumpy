"""tools/python/wheel.py: a wheel that runs on Rust."""

import base64
import csv
import hashlib
import json
import os
import subprocess
import sys
import zipfile

from conftest import TOOLS, library


def test_wheel(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    args = [sys.executable, TOOLS / "wheel.py", "--lib", library(), "--out", tmp_path / "dist"]
    subprocess.run(args, env=env, check=True)
    (path,) = (tmp_path / "dist").iterdir()
    name, version, *_ = path.name.split("-")
    assert (name, version, path.suffix) == ("numpy", "2.5.3+rust", ".whl")

    with zipfile.ZipFile(path) as wheel:
        assert wheel.testzip() is None
        info = f"numpy-{version}.dist-info"
        files = set(wheel.namelist())
        rows = list(csv.reader(wheel.read(f"{info}/RECORD").decode().splitlines()))
        assert {row[0] for row in rows} == files and len(rows) == len(files)
        for file, digest, size in rows:
            if not file.endswith("/RECORD"):
                data = wheel.read(file)
                expected = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
                assert digest == f"sha256={expected}"
                assert int(size) == len(data)
        assert {f"{info}/METADATA", f"{info}/WHEEL", f"{info}/licenses/LICENSE"} <= files
        libraries = [file for file in files if file.endswith((".so", ".pyd", ".dylib"))]
        assert libraries == [f"numpy/_rustynumpy{library().suffix}"]
        for module in json.loads((TOOLS / "exports.json").read_text(encoding="utf8")):
            assert module.replace(".", "/") + ".py" in files
        wheel.extractall(tmp_path / "site")

    code = "import sys, importlib.metadata\ntry: import numpy\nexcept NotImplementedError: pass\n"
    code += "print(sys.modules['numpy._core._multiarray_umath'].__file__, importlib.metadata.version('numpy'))"
    env["PYTHONPATH"] = str(tmp_path / "site")
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert done.stdout.split() == [str(tmp_path / "site" / libraries[0]), "2.5.3+rust"], done.stderr
