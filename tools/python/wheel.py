"""Build a wheel of NumPy that runs on Rust, to try the port in a virtual environment.

    cargo build --release -p rustynumpy-python
    python tools/python/wheel.py [--lib FILE] [--out DIR] [--numpy DIR]
    python -m venv try && try/bin/pip install dist/numpy-*.whl

Like `assemble.py` it needs an official NumPy 2.5.3, whose Python files it takes. The wheel has the
name `numpy`, so that it takes the place of the official one, and the version 2.5.3+rust. It is meant for trying
the port: do not upload it anywhere.
"""

import argparse
import base64
import email.message
import hashlib
import os
import pathlib
import sys
import sysconfig
import zipfile

from assemble import COMPILED, ROOT, VERSION, check_version, installed_numpy, modules, newest_library

LOCAL_VERSION = f"{VERSION}+rust"
# A wheel cannot hold links, and the library holds all modules: small files in their places load it.
STUB = '''"""Load `{module}` from the library of the Rust port."""

import importlib.machinery
import importlib.util
import pathlib
import sys

path = str(pathlib.Path(__file__).parents[{up}] / "{library}")
spec = importlib.util.spec_from_file_location(
    __name__, path, loader=importlib.machinery.ExtensionFileLoader(__name__, path)
)
sys.modules[__name__] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sys.modules[__name__])
'''


def tag():
    """Interpreter, ABI and platform this library works with."""
    if sysconfig.get_config_var("Py_GIL_DISABLED"):
        sys.exit("the free-threaded build of Python is not supported")
    python = f"cp{sys.version_info.major}{sys.version_info.minor}"
    return f"{python}-{python}-{sysconfig.get_platform().replace('-', '_').replace('.', '_')}"


def metadata(source):
    text = email.message.Message()
    text["Metadata-Version"] = "2.1"
    text["Name"] = "numpy"
    text["Version"] = LOCAL_VERSION
    text["Summary"] = "NumPy 2.5.3 with its compiled modules ported to Rust. Not an official release of NumPy"
    text["License"] = "BSD-3-Clause"
    text["Requires-Python"] = f"=={sys.version_info.major}.{sys.version_info.minor}.*"
    text["Description-Content-Type"] = "text/markdown"
    text.set_payload(
        "The Python files of NumPy 2.5.3 on top of rustynumpy, a port of NumPy's compiled modules to Rust.\n\n"
        "This is not an official release of NumPy. Compiled packages that use NumPy's C API do not work with it.\n"
    )
    return text.as_bytes()


def contents(library, source):
    """Yield the path in the wheel and the bytes of every file."""
    for directory, directories, files in os.walk(source):
        directories[:] = sorted(d for d in directories if d != "__pycache__")
        for name in sorted(files):
            if not name.endswith(COMPILED):
                path = pathlib.Path(directory, name)
                yield "numpy/" + path.relative_to(source).as_posix(), path.read_bytes()
    kept = f"_rustynumpy{library.suffix}"
    yield f"numpy/{kept}", library.read_bytes()
    for module in modules():
        parts = module.split(".")
        yield "/".join(parts) + ".py", STUB.format(module=module, up=len(parts) - 2, library=kept).encode()
    info = f"numpy-{LOCAL_VERSION}.dist-info"
    yield f"{info}/METADATA", metadata(source)
    wheel = f"Wheel-Version: 1.0\nGenerator: rustynumpy\nRoot-Is-Purelib: false\nTag: {tag()}\n"
    yield f"{info}/WHEEL", wheel.encode()
    # The notices of the port and of everything that NumPy bundles.
    for path in [ROOT / "LICENSE", *sorted((ROOT / "LICENSES").rglob("*"))]:
        if path.is_file():
            yield f"{info}/licenses/{path.relative_to(ROOT).as_posix()}", path.read_bytes()


def build(library, out, source):
    """Write the wheel into the directory `out` and return its path."""
    check_version(source)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"numpy-{LOCAL_VERSION}-{tag()}.whl"
    record = []
    unfinished = path.with_suffix(f".{os.getpid()}")
    try:
        with zipfile.ZipFile(unfinished, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as wheel:
            for name, data in contents(library, source):
                digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
                record.append(f"{name},sha256={digest},{len(data)}\n")
                entry = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
                entry.compress_type = zipfile.ZIP_DEFLATED
                entry.external_attr = 0o100644 << 16
                wheel.writestr(entry, data)
            name = f"numpy-{LOCAL_VERSION}.dist-info/RECORD"
            wheel.writestr(zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0)), "".join(record) + f"{name},,\n")
        unfinished.replace(path)
    finally:
        unfinished.unlink(missing_ok=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--lib", type=pathlib.Path, help="the library (default: the newest build)")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "dist")
    parser.add_argument("--numpy", type=pathlib.Path, help="package directory of an official NumPy")
    args = parser.parse_args()
    library = (args.lib or newest_library()).resolve()
    if not library.is_file():
        sys.exit(f"{library} does not exist")
    source = args.numpy.resolve() if args.numpy else installed_numpy(ROOT / "build/python/numpy")
    path = build(library, args.out.absolute(), source)
    print(f"{path}: {path.stat().st_size / 1e6:.0f} MB, Python files of {source}, library {library}")


if __name__ == "__main__":
    main()
