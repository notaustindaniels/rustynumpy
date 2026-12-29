"""Evaluate the 16 byte-returning calls as C unsigned ints with both compilers."""
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import sysconfig

DIR = Path.cwd() / "build/abi-results"
SOURCE = Path(__file__).resolve().with_name("narrow.c")


def run(binary, label):
    import numpy as np
    assert np.__version__ == "2.5.3" and hasattr(np, "__rustynumpy_version__") == (label == "port")
    lib = ctypes.PyDLL(binary)
    results = {}
    def check(op, a, b, length):
        fn = getattr(lib, op)
        fn.restype = ctypes.c_int
        out = (ctypes.c_uint * length)(*[0xFFFFFFFF] * length)
        fn.argtypes = [ctypes.py_object, ctypes.py_object, ctypes.POINTER(ctypes.c_uint)]
        assert fn(a, b, out) == length
        return list(out)
    dtypes = [np.dtype(code) for code in "?bBhHiIlLqQefdgFDGOmM"]
    for row, src in enumerate(dtypes):
        a = np.zeros((2,3), dtype=src)
        for col, dst in enumerate(dtypes):
            results[f"cast {row} {col}"] = check("cast_results",a,dst,14)
        results[f"iter {row}"] = check("iteration_results",a,np.zeros(3,dtype=src),60)
    results["control"] = []
    lib.sample_byte.restype = ctypes.c_ubyte
    for k in range(256):
        results["control"].append(lib.sample_byte(ctypes.c_uint(0xFFFF0000 | k)))
    print(json.dumps(results))


def main():
    DIR.mkdir(exist_ok=True)
    # Get independent source-language type controls, with the same compilers.
    (DIR / "return.rs").write_text(
        '#[unsafe(no_mangle)] pub extern "C" fn sample_byte(x: u32) -> std::ffi::c_uchar { x as _ }\n'
    )
    subprocess.run(["rustc", "+stable", "--edition=2024", "--crate-name", "control", "--crate-type=lib",
                    "--emit=llvm-ir", DIR / "return.rs", "-o", DIR / "rust.ll"], check=True)
    parts = ["-fPIC", "-I" + sysconfig.get_path("include")]
    values = {}
    expected = None
    diffs = {}
    for headers in ("reference", "port"):
        flags = parts + ["-Ibuild/" + headers + "/numpy/_core/include"]
        if headers == "reference":
            subprocess.run(["clang", *flags, "-S", "-emit-llvm", SOURCE,
                            "-o", DIR / "clang.ll"], check=True)
            for src in ("rust","clang"):
                print(src, next(x for x in (DIR / (src + ".ll")).read_text().splitlines()
                                if x.startswith("define ") and "@sample_byte(" in x))
        for cc in ("gcc","clang"):
            for opt in ("-O0","-O3"):
                key = f"{headers}-{cc}{opt}"
                binary = DIR.parent / (key + ".so")
                subprocess.run([cc, *flags, opt, "-shared", SOURCE, "-o", binary], check=True)
                for side in ("reference","port"):
                    raw = subprocess.check_output([sys.executable, "-I", __file__, binary, side])
                    got = json.loads(raw)
                    assert got.pop("control") == list(range(256))
                    if expected is None:
                        expected = got
                    data = [n for row in got.values() for n in row]
                    assert set(data) == {0,1}, (key, side, set(data))
                    errors = {k:[expected.get(k),got.get(k)] for k in set(expected) | set(got)
                              if expected.get(k) != got.get(k)}
                    print(key, side, len(data), "calls", len(errors), "changed cases", list(errors.items())[:1])
                    if errors:
                        diffs[key + side] = errors
                    values[key + side] = got
    (DIR / "data.json").write_text(json.dumps(values))
    (DIR / "differences.json").write_text(json.dumps(diffs))
    assert not diffs


if __name__ == "__main__":
    if len(sys.argv) == 3:
        sys.path.insert(0, str(Path.cwd() / "build" / sys.argv[2]))
        run(*sys.argv[1:])
    else:
        main()
