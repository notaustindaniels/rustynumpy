"""Build a `numpy` package that runs on Rust.

    python tools/python/assemble.py [--lib FILE] [--out DIR] [--numpy DIR] [--copy]
    PYTHONPATH=build/python python -c "import numpy"

The package consists of the Python files of an installed NumPy 2.5.3 and, in place of
each of its compiled modules, a link to our library. Rebuilding the library does not
need another run.
"""

import argparse
import importlib.machinery
import json
import os
import pathlib
import re
import shutil
import sys
import sysconfig

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VERSION = "2.5.3"
COMPILED = (".so", ".pyd", ".dylib")
LIBRARIES = {"darwin": "lib_rustynumpy.dylib", "win32": "_rustynumpy.dll"}
LIBRARY = LIBRARIES.get(sys.platform, "lib_rustynumpy.so")


def modules():
    """Full names of the compiled modules."""
    return list(json.loads((HERE / "exports.json").read_text(encoding="utf8")))


def newest_library():
    target = pathlib.Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
    built = [p for p in target.glob(f"*/{LIBRARY}") if p.is_file()]
    if not built:
        sys.exit(f"no {LIBRARY} below {target}: run `cargo build -p rustynumpy-python`, or pass --lib")
    return max(built, key=lambda p: p.stat().st_mtime)


def installed_numpy(out):
    """The package directory of the NumPy of this interpreter, which must not be our own."""
    path = [p for p in sys.path if pathlib.Path(p or ".").resolve() != out.parent]
    spec = importlib.machinery.PathFinder.find_spec("numpy", path)
    if spec is None or not spec.submodule_search_locations:
        sys.exit("this interpreter has no NumPy: use another one, or pass --numpy")
    return pathlib.Path(spec.submodule_search_locations[0]).resolve()


def check_version(source):
    version = (source / "version.py").read_text(encoding="utf8")
    found = re.search(r'^version = "(.*)"', version, re.MULTILINE)
    if found is None or found[1] != VERSION:
        sys.exit(f"{source} is NumPy {found and found[1]}, not {VERSION}")


def place(source, target, copy):
    if copy:
        shutil.copy2(source, target)
        return
    try:
        target.symlink_to(source)
    except OSError:  # Windows without the privilege
        shutil.copy2(source, target)


def assemble(library, out, source, copy=False):
    """Write the package directory `out`, replacing an older one."""
    check_version(source)
    if out.exists() and not (out / "_core").is_dir() and any(out.iterdir()):
        sys.exit(f"{out} is not a package made by this script: remove it yourself")
    new = out.with_name(f".{out.name}.{os.getpid()}")
    shutil.rmtree(new, ignore_errors=True)
    for directory, directories, files in os.walk(source):
        directories[:] = sorted(d for d in directories if d != "__pycache__")
        target = new / pathlib.Path(directory).relative_to(source)
        target.mkdir(parents=True)
        for name in files:
            if not name.endswith(COMPILED):
                place(pathlib.Path(directory, name), target / name, copy)
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    if copy:
        kept = new / f"_rustynumpy{pathlib.Path(library).suffix}"
        shutil.copy2(library, kept)
    for module in modules():
        path = new.joinpath(*module.split(".")[1:])
        link = path.with_name(path.name + suffix)
        if copy:
            place(os.path.relpath(kept, link.parent), link, False)
        else:
            place(library, link, False)
    shutil.rmtree(out, ignore_errors=True)
    new.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--lib", type=pathlib.Path, help="the library (default: the newest build)")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "build/python/numpy")
    parser.add_argument("--numpy", type=pathlib.Path, help="package directory of an official NumPy")
    parser.add_argument("--copy", action="store_true", help="copy all files instead of linking them")
    args = parser.parse_args()
    library = (args.lib or newest_library()).resolve()
    if not library.is_file():
        sys.exit(f"{library} does not exist")
    out = args.out.absolute()
    source = args.numpy.resolve() if args.numpy else installed_numpy(out)
    if out == source:
        sys.exit("that would overwrite the official NumPy")
    assemble(library, out, source, args.copy)
    print(f"{out}: Python files of {source}, library {library}")


if __name__ == "__main__":
    main()
