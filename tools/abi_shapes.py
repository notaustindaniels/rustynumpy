"""Compare each API function address with the C declaration at its table index.

Run in a fresh checkout with a wheel *only* in build/reference. The diagnostic
module has normal Rust code with symbols kept, and unoptimized LLVM IR.
"""
import csv
import ctypes
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig

ROOT = Path.cwd()
OUTPUT = ROOT / "build/abi-report"
TABLES = [("Array", "multiarray", 259, 379), ("UFunc", "ufunc", 43, 49)]
TYPES = r"void|i[0-9]+|float|double|x86_fp80|fp128|ptr"
FLAGS = r"signext|zeroext|noext|sret|byval|byref|inreg|inalloca|nest|swiftself|swifterror|preallocated"


def names(include):
    for name, file, count, _ in TABLES:
        header = (include / "numpy" / f"__{file}_api.h").read_text().replace("\\\n", " ")
        found = re.findall(rf"^#define (\w+) (.*\(\*\).*Py{name}_API\[(\d+)\].*)$", header, re.M)
        assert len(found) == count == len(set(i for _, _, i in found))
        for symbol, expr, pos in found:
            yield (name, int(pos)), (symbol, expr.strip())


def signature(line):
    result, after = line.split("@", 1)
    head, rest = after.split("(", 1)
    assert not re.search(r"\b(?:fastcc|coldcc|tailcc|cc |swiftcc|preserve_mostcc)\b", result)
    # Reject unrecognized lowerings instead of counting them as equal.
    ret = re.search(rf"({TYPES}) $", result)
    assert ret, line
    def attrs(text):
        qualifiers = re.findall(rf"\b({FLAGS})\b", text)
        assert set(qualifiers) <= {"signext", "zeroext", "noext", "inreg"}, text
        return "".join(" " + flag for flag in qualifiers)
    start = depth = 0
    fields = []
    for i, char in enumerate(rest):
        if depth == 0 and char in ",)":
            val = rest[start:i].strip()
            if val == "...":
                fields.append(val)
            elif val:
                m = re.match(rf"({TYPES})\b", val)
                assert m, line
                fields.append(m[1] + attrs(val))
            if char == ")":
                break
            start = i + 1
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
    else:
        raise ValueError(line)
    return ret[1] + attrs(result) + "(" + ", ".join(fields) + ")"


def declarations(include, entries, label):
    lines = [
        "#define NPY_TARGET_VERSION NPY_2_5_API_VERSION",
        "#define NPY_NO_DEPRECATED_API NPY_2_0_API_VERSION",
        "#include <Python.h>", "#include <numpy/arrayobject.h>",
        "#include <numpy/arrayscalars.h>", "#include <numpy/ufuncobject.h>",
    ]
    # Use the expression from the header even if a preprocessor guard
    # hides the accessor on this interpreter (e.g. Py_LIMITED_API).
    for (table, index), (name, expr) in entries.items():
        key = f"expected_{table}_{index}"
        lines.extend([f"extern __typeof__({expr}) {key};",
                      f"__typeof__(&{key}) use_{key} = &{key};"])
    probe = OUTPUT / (label + ".c")
    probe.write_text("\n".join(lines) + "\n")
    raw = subprocess.check_output(["clang", "-I" + str(include), "-I" + sysconfig.get_path("include"),
                                   "-S", "-emit-llvm", "-o", "-", probe], text=True)
    out = {}
    decls = []
    for line in raw.splitlines():
        if line.startswith("declare ") and (match := re.search(r"@expected_(Array|UFunc)_(\d+)\(", line)):
            key = (match[1], int(match[2]))
            decls.append(line)
            out[key] = signature(line)
    (OUTPUT / (label + ".txt")).write_text("\n".join(decls) + "\n")
    assert out.keys() == entries.keys(), entries.keys() - out.keys()
    return out


def symbols(binary):
    # nm reports link addresses. The exported initializer supplies the
    # displacement of the image in this Python process, even under ASLR.
    raw = subprocess.check_output(["nm", "-n", binary], text=True)
    syms = {}
    for line in raw.splitlines():
        fields = line.split()
        if len(fields) != 3 or fields[1].lower() != "t":
            continue
        name = fields[2].removeprefix("_") if sys.platform == "darwin" else fields[2]
        syms.setdefault(int(fields[0], 16), []).append(name)
    init, = [addr for addr, values in syms.items() if "PyInit__rust" in values]
    actual = ctypes.cast(ctypes.PyDLL(str(binary)).PyInit__rust, ctypes.c_void_p).value
    return {k + actual - init: v for k, v in syms.items()}


def main():
    OUTPUT.mkdir(exist_ok=True)
    ref = ROOT / "build/reference/numpy/_core/include"
    dest = ROOT / "build/port/numpy"
    binary = dest / ("_rust" + sysconfig.get_config_var("EXT_SUFFIX"))
    ext = "dylib" if sys.platform == "darwin" else "so"
    entries = dict(names(ref))
    assert dict(names(dest / "_core/include")) == entries
    print("Header functions", len(entries), flush=True)
    original = declarations(ref, entries, "wheel")
    assert original == declarations(dest / "_core/include", entries, "port")
    if "--headers" in sys.argv:
        return
    shutil.copyfile(ROOT / f"target/debug/lib_rust.{ext}", binary)

    import importlib.util
    assert importlib.util.find_spec("numpy") is None
    sys.path.insert(0, str(dest.parent))
    import numpy as np
    assert np.__rustynumpy_version__ and np.__version__ == "2.5.3"
    assert Path(np.__file__).parent == dest
    module = np._core._multiarray_umath
    get = ctypes.pythonapi.PyCapsule_GetPointer
    get.argtypes = [ctypes.py_object, ctypes.c_void_p]
    get.restype = ctypes.c_void_p
    addresses = {}
    for name, _, _, n in TABLES:
        table = get(getattr(module, "_" + name.upper() + "_API"), None)
        array = (ctypes.c_void_p * n).from_address(table)
        for key in entries:
            if key[0] == name:
                addresses[key] = array[key[1]]
    assert all(addresses.values())
    syms = symbols(binary)
    desired = {name for address in addresses.values() for name in syms.get(address, [])}
    print("Found", len(desired), "names at", len(set(addresses.values())), "unique function addresses")
    ir = {}
    files = sorted((ROOT / "target/debug/deps").glob("*.ll"))
    assert files
    for path in files:
        with path.open(errors="strict") as stream:
            for line in stream:
                if not line.startswith("define "):
                    continue
                name = line.split("@", 1)[-1].split("(", 1)[0].strip('"')
                if name in desired:
                    ir[name] = line.strip()
    print("Scanned", len(files), "LLVM modules and found", len(ir), "definitions")
    (OUTPUT / "definitions.json").write_text(json.dumps(ir, indent=2))
    count = 0
    with (OUTPUT / "calls.tsv").open("w") as dst:
        writer = csv.writer(dst, delimiter="\t")
        writer.writerow(["Table", "Index", "C name", "C signature", "Rust signature", "Rust symbol"])
        for key, (opname, expr) in entries.items():
            choices = syms.get(addresses[key], [])
            observed = {signature(ir[choice]) for choice in choices if choice in ir}
            row = [*key, opname, original[key], "|".join(sorted(observed)), "|".join(choices)]
            writer.writerow(row)
            if observed != {original[key]}:
                print("Mismatch", *row)
                count += 1
    print("C and Rust signatures", len(original), "checked", count, "mismatches")
    assert count == 0


if __name__ == "__main__":
    main()
