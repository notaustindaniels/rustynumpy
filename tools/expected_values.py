#!/usr/bin/env python3
"""Stores what NumPy returns for the Python expressions in the tests of the Rust crate.

The tests of `crates/rustynumpy` put a Python expression next to each Rust expression:

    #[test]
    fn percentile() {
        let t = test!(percentile);
        let a = t.given("a = rng.normal(size=(4, 6))");
        t.check("np.percentile(a, 30, axis=0)", np::percentile(&a, 30, axis(0)));
        t.fails("np.percentile(a, 101)", np::percentile(&a, 101, ()));
    }

This tool evaluates the Python expressions with NumPy and writes the results to
`tests/numpy/expected/<module>.json`, from where the tests read them. So the tests
need neither Python nor NumPy.

    expected_values.py                  update the files of all modules
    expected_values.py statistics       update the file of one module
    expected_values.py examples         update what the programs in examples/ have to print
    expected_values.py --check          fail if a file does not fit to its tests

In a test, `np` is NumPy and `rng` a random generator that starts anew in every
test. `rfn` is `np.lib.recfunctions`, and `written(np.save, a)` is what a function
writes to a file. The statement of `given` (or `given_masked`, for a masked array)
assigns to one variable, which the following expressions can use. For np.polynomial,
`each("add", a, b)` is a list with the results of polyadd, chebadd, ..., `each("x")`
one with the constants polyx, chebx, ..., and `classes` one with the six classes.
Results that depend on the CPU are those that NumPy has without AVX-512.
"""

import argparse
import contextlib
import datetime
import io
import json
import math
import os
import re
import sys
import textwrap
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "crates" / "rustynumpy" / "tests" / "numpy"
EXAMPLES = ROOT / "crates" / "rustynumpy" / "examples"
VERSION = "2.5.3"
# What the environment has to say when NumPy is imported.
ENVIRONMENT = {
    "NPY_DISABLE_CPU_FEATURES": "X86_V4 AVX512_ICL AVX512_SPR",
    "OPENBLAS_CORETYPE": "Haswell",
    # NumPy warns if it cannot disable a feature.
    "PYTHONWARNINGS": "ignore",
}

STRING = r'(?:r#"(?P<hashed>.*?)"#|r"(?P<raw>[^"]*)"|"(?P<plain>(?:[^"\\]|\\.)*)")'
TEST = re.compile(r"\btest!\(\s*(?P<test>\w+)\s*\)")
CALL = re.compile(
    r"\.\s*(?P<method>given|given_masked|check|check_close|fails|fails_with|panics|warns)\(\s*" + STRING, re.S
)
LITERAL = re.compile(STRING, re.S)
ASSIGNMENT = re.compile(r'"\w+ = ')
# A macro in a test that passes on Python code.
MACRO = re.compile(r"^    macro_rules! (?P<name>\w+) \{", re.M)
PASSES_CODE = re.compile(r"\.\s*(given_masked|check)\(\$")
COMMENT = re.compile(r"^\s*//.*$", re.M)
ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "0": "\0", "\\": "\\", '"': '"', "'": "'"}


def unescape(text):
    """The value of a Rust string literal without its quotes."""

    def escape(match):
        rest = match.group(1)
        if rest[0] == "u":
            return chr(int(rest[2:-1].replace("_", ""), 16))
        if rest[0] == "x":
            return chr(int(rest[1:], 16))
        if rest[0] == "\n":
            return ""
        return ESCAPES[rest]

    return re.sub(r"\\(u\{[0-9a-fA-F_]+\}|x[0-7][0-9a-fA-F]|\n\s*|.)", escape, text)


def block(source, start):
    """Where the block ends that begins with the next brace. Strings must not contain single braces."""
    depth = 0
    for match in re.compile(r"[{}]").finditer(source, start):
        depth += 1 if match[0] == "{" else -1
        if depth == 0:
            return match.end()
    sys.exit("a block has no end")


def without_macros(source):
    """Writes the calls of `check` and `given_masked` that a test makes with a macro of its own.

    Each string that such a macro gets is an expression, or an assignment.
    """
    for definition in reversed([*MACRO.finditer(source)]):
        end = block(source, definition.start())
        if not PASSES_CODE.search(source, definition.start(), end):
            continue
        for call in reversed([*re.compile(rf"\b{definition['name']}!\s*{{").finditer(source, end)]):
            stop = block(source, call.start())
            strings = [match[0] for match in LITERAL.finditer(source, call.start(), stop)]
            calls = [f".{'given_masked' if ASSIGNMENT.match(code) else 'check'}({code}" for code in strings]
            source = source[: call.start()] + "\n".join(calls) + source[stop:]
    return source


def calls_in(source, path):
    """The Python code of each test: `{test: [(method, code), ...]}`."""
    source = without_macros(COMMENT.sub("", source))
    found = sorted([*TEST.finditer(source), *CALL.finditer(source)], key=lambda match: match.start())
    tests = {}
    current = None
    for match in found:
        if match.re is TEST:
            name = match["test"]
            if name in tests:
                sys.exit(f"{path}: there are two tests with the name {name}")
            current = tests[name] = []
            continue
        if current is None:
            sys.exit(f"{path}: {match[0]!r} comes before any test!(...)")
        if match["plain"] is not None:
            code = unescape(match["plain"])
        else:
            code = match["raw"] if match["hashed"] is None else match["hashed"]
        current.append((match["method"], code))
    return tests


def program_in(example):
    """The Python program in the comment at the top of an example."""
    comment = example.read_text().split("\n\n", 1)[0]
    lines = [line.removeprefix("//") for line in comment.split("\n")]
    program = textwrap.dedent("\n".join(line for line in lines if not line or line.startswith("     ")))
    if "print(" not in program:
        sys.exit(f"{example}: no Python program at the top")
    return program.strip("\n") + "\n"


def number(x):
    """A float as JSON, which has no infinities and NaNs."""
    x = float(x)
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return x


def element(np, x):
    """An element of an array as JSON."""
    if isinstance(x, np.void):
        if x.dtype.names is None:
            return x.tobytes().hex()
        return [element(np, x[name]) for name in x.dtype.names]
    if isinstance(x, np.ndarray):
        return [element(np, y) for y in x]
    if isinstance(x, (bool, np.bool)):
        return bool(x)
    if isinstance(x, (np.datetime64, np.timedelta64)):
        return int(x.astype(np.int64))
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (complex, np.complexfloating)):
        return [number(x.real), number(x.imag)]
    if isinstance(x, (float, np.floating)):
        return number(x)
    if isinstance(x, bytes):
        return x.decode("latin-1")
    if isinstance(x, str):
        return str(x)
    if x is None:
        return None
    raise TypeError(f"cannot store an element of type {type(x).__name__}")


def value(np, x):
    """What an expression returned, as JSON."""
    if isinstance(x, np.ma.MaskedArray) and x is not np.ma.masked:
        # Whoever looks at the fill value turns the default into one that was given.
        given = x._fill_value
        fill_value = x.fill_value
        x._fill_value = given
        # The data below the mask are not defined, and stored as 0.
        return {
            "masked": value(np, x.filled(np.zeros((), x.dtype))),
            # The mask itself is a masked array after `maximum.outer`.
            "mask": value(np, np.asarray(np.ma.getmaskarray(x))),
            "fill_value": value(np, fill_value),
        }
    if x is np.ma.masked:
        return {"masked": None}
    if isinstance(x, (np.ndarray, np.generic)):
        x = np.asarray(x)
        descr = np.lib.format.dtype_to_descr(x.dtype)
        if isinstance(x.dtype, np.dtypes.StringDType):
            descr = "T"
        flat = x.reshape(-1)
        return {
            "dtype": descr,
            "shape": list(x.shape),
            "data": [element(np, flat[i]) for i in range(flat.size)],
        }
    if isinstance(x, np.dtype):
        return {"type": np.lib.format.dtype_to_descr(x)}
    if isinstance(x, type) and issubclass(x, np.generic):
        return {"type": np.dtype(x).str}
    if isinstance(x, (np.poly1d, np.polynomial.polynomial.Polynomial.__mro__[1])):
        return {"tuple": [value(np, y) for y in (getattr(x, "coef", None), getattr(x, "domain", None))]}
    if isinstance(x, (tuple, list)):
        return {"tuple": [value(np, y) for y in x]}
    if isinstance(x, dict):
        return {"dict": {str(key): value(np, y) for key, y in x.items()}}
    if x is None or isinstance(x, (bool, int, str)):
        return x
    if isinstance(x, bytes):
        return {"bytes": x.hex()}
    if isinstance(x, float):
        return {"float": number(x)}
    if isinstance(x, complex):
        return {"complex": [number(x.real), number(x.imag)]}
    if isinstance(x, slice):
        return {"slice": [int(x.start), int(x.stop)]}
    if isinstance(x, (datetime.date, datetime.timedelta)):
        return str(x)
    if hasattr(x, "__iter__"):
        return {"tuple": [value(np, y) for y in x]}
    raise TypeError(f"cannot store a {type(x).__name__}")


def written(function, *args, **kwargs):
    """What a function writes to the file that is its first argument."""
    file = io.BytesIO()
    function(file, *args, **kwargs)
    return file.getvalue()


def names_for_polynomials(np):
    """`each` and `classes`, which are about the six bases of np.polynomial."""
    prefixes = {"polynomial": "poly", "chebyshev": "cheb", "legendre": "leg", "laguerre": "lag"}
    prefixes |= {"hermite": "herm", "hermite_e": "herme"}
    modules = [(getattr(np.polynomial, module), prefix) for module, prefix in prefixes.items()]

    def each(name, *args, **kwargs):
        found = [getattr(module, prefix + name) for module, prefix in modules]
        return [f(*args, **kwargs) if callable(f) else f for f in found]

    classes = ["Polynomial", "Chebyshev", "Legendre", "Laguerre", "Hermite", "HermiteE"]
    return {"each": each, "classes": [getattr(np.polynomial, name) for name in classes]}


def evaluate(np, test, calls, path):
    """The results of the calls of one test."""
    scope = {
        "np": np,
        "rng": np.random.default_rng(12345),
        "rfn": np.lib.recfunctions,
        "io": io,
        "written": written,
        **names_for_polynomials(np),
    }
    results = {}
    for method, code in calls:
        where = f"{path.name}, {test}: {code}"
        # Whoever looks at the fill value of an array gives it one. The next expression starts anew.
        fill_values = [(x, x._fill_value) for x in scope.values() if isinstance(x, np.ma.MaskedArray)]
        try:
            if method.startswith("given"):
                name, equals, _ = code.partition("=")
                if not equals or not name.strip().isidentifier():
                    sys.exit(f"{where}\n    given() needs an assignment to one variable")
                exec(code, scope)
                given = scope[name.strip()]
                has_default = method == "given_masked" and given._fill_value is None
                result = value(np, given)
                if method == "given_masked":
                    result["masked"] = value(np, given.data)
                    if has_default:
                        result["fill_value"] = None
                    if given.mask is np.ma.nomask:
                        result["mask"] = None
            elif method == "prints":
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    exec(code, {"__name__": "__main__"})
                result = {"prints": output.getvalue().splitlines()}
            elif method == "warns":
                with warnings.catch_warnings(record=True) as caught, np.errstate(all="warn"):
                    warnings.simplefilter("always")
                    eval(code, scope)
                result = {"warnings": [f"{w.category.__name__}: {w.message}" for w in caught]}
            else:
                result = value(np, eval(code, scope))
        except Exception as error:
            if not method.startswith(("fails", "panics")):
                sys.exit(f"{where}\n    {type(error).__name__}: {error}")
            result = {"error": type(error).__name__, "message": str(error)}
        else:
            if method.startswith(("fails", "panics")):
                sys.exit(f"{where}\n    does not fail with NumPy")
        for x, fill_value in fill_values:
            x._fill_value = fill_value
        if results.setdefault(code, result) != result:
            sys.exit(f"{where}\n    has two different results in this test")
    return results


def to_text(module):
    """The JSON file of a module, with a line for each expression."""
    tests = []
    for test, results in module.items():
        lines = [
            f"    {json.dumps(code, ensure_ascii=False)}: "
            + json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            for code, result in results.items()
        ]
        tests.append(f"  {json.dumps(test)}: {{\n" + ",\n".join(lines) + "\n  }")
    return "{\n" + ",\n".join(tests) + "\n}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("modules", nargs="*", help="files in tests/numpy, without .rs (default: all)")
    parser.add_argument(
        "--check",
        action="store_true",
        help="only see whether the files have a result for each expression, which does not need NumPy",
    )
    args = parser.parse_args()
    sources = [TESTS / f"{name}.rs" for name in args.modules] or sorted(TESTS.glob("*.rs"))
    np = None
    if not args.check:
        if not ENVIRONMENT.items() <= os.environ.items():
            os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, **ENVIRONMENT})
        import numpy as np
        import numpy.lib.recfunctions

        if np.__version__ != VERSION:
            sys.exit(f"this needs NumPy {VERSION}, not {np.__version__}")
    outdated = []
    for path in sources:
        if path.stem == "examples":
            tests = {example.stem: [("prints", program_in(example))] for example in sorted(EXAMPLES.glob("*.rs"))}
        else:
            tests = {test: calls for test, calls in calls_in(path.read_text(), path).items() if calls}
        target = path.parent / "expected" / f"{path.stem}.json"
        if not tests and not target.exists():
            continue
        if args.check:
            known = json.loads(target.read_text()) if target.exists() else {}
            wanted = {test: list(dict.fromkeys(code for _, code in calls)) for test, calls in tests.items()}
            if wanted != {test: list(results) for test, results in known.items()}:
                outdated.append(str(target.relative_to(ROOT)))
            continue
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            module = {test: evaluate(np, test, calls, path) for test, calls in tests.items()}
        text = to_text(module)
        if not target.exists() or target.read_text() != text:
            target.parent.mkdir(exist_ok=True)
            target.write_text(text)
            print(f"wrote {target.relative_to(ROOT)}: {sum(map(len, module.values()))} results")
    if outdated:
        sys.exit("run tools/expected_values.py, since these do not fit to the tests: " + ", ".join(outdated))


if __name__ == "__main__":
    main()
