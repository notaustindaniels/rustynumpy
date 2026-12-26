"""`numpy._core._multiarray_tests`: the functions behind NumPy's own tests."""

import ctypes
import gc
import inspect
import itertools
import math
import random
import struct
import subprocess
import sys
import textwrap

import pytest
from conftest import compiled, forget, library, lines, np, package, real, same, same_line

T = "import numpy._core._multiarray_tests as t;;"


def module():
    return compiled("numpy._core._multiarray_tests")


def test_names():
    """All names, how the functions take arguments, and their documentation."""

    def describe(*_):
        import numpy._core._multiarray_tests as t

        def shown(f):
            try:
                f()
            except TypeError as e:
                return str(e)
            except Exception as e:
                return type(e).__name__

        functions = {n: f for n, f in vars(t).items() if not n.startswith("__")}
        skip = ("npy_char_deprecation", "get_all_cast_information")
        return sorted((n, f.__doc__, f.__text_signature__, type(f).__name__,
                       None if n in skip else shown(f)) for n, f in functions.items())

    late = {"test_neighborhood_iterator", "test_neighborhood_iterator_oob", "test_nditer_too_large",
            "fromstring_null_term_c_api"}
    want = real(describe)
    module()
    got = describe()
    assert [g[0] for g in got] == [w[0] for w in want]
    # `raises` of what is not there yet.
    assert [g for g in got if g[0] not in late] == [w for w in want if w[0] not in late]


# ----------------------------------------------------------------------------------------
# integers with 128 bits

EDGES = [0, 1, 2, 3, 7, 2**31, 2**62, 2**63 - 1, 2**63, 2**64 - 1, 2**64, 2**64 + 1, 2**126,
         2**127 - 1, 2**127, 2**127 + 1, 2**128 - 1, 2**128, 2**200]
WIDE = sorted({s * v for v in EDGES for s in (1, -1)})
NARROW = [v for v in WIDE if -(2**63) <= v < 2**63]


def try_all(name, cases):
    import numpy._core._multiarray_tests as t

    f = getattr(t, name)
    result = []
    for args in cases:
        try:
            result.append(f(*args))
        except Exception as e:
            result.append((type(e).__name__, str(e)))
    return result


@pytest.mark.parametrize("name, cases", [
    ("extint_safe_binop", [(a, b, op) for a in NARROW for b in NARROW for op in (0, 1, 2, 3, 4)]),
    ("extint_to_128", [(a,) for a in WIDE] + [(1.5,), ("a",), ()]),
    ("extint_to_64", [(a,) for a in WIDE] + [(False,), (True,), (1.5,), ("a",), ("12",), (None,)]),
    ("extint_mul_64_64", [(a, b) for a in NARROW for b in NARROW] + [(2**63, 1)]),
    *((name, [(a, b) for a in [*WIDE, False] for b in [*WIDE, False]])
      for name in ("extint_add_128", "extint_sub_128", "extint_gt_128")),
    *((name, [(a,) for a in [*WIDE, False]])
      for name in ("extint_neg_128", "extint_shl_128", "extint_shr_128")),
    *((name, [(a, b) for a in [*WIDE, False] for b in NARROW])
      for name in ("extint_divmod_128_64", "extint_floordiv_128_64", "extint_ceildiv_128_64")),
])
def test_extint(name, cases):
    want = real(try_all, name, cases)
    module()
    assert try_all(name, cases) == want
    assert any(not isinstance(w, tuple) or w[0] is not str for w in want)


def test_extint_random():
    r = random.Random(3)

    def wide():
        return r.choice((1, -1)) * r.getrandbits(r.randint(0, 129))

    def narrow():
        return r.choice((1, -1)) * r.getrandbits(r.randint(0, 63))

    module()
    for name, make in {
        "extint_mul_64_64": lambda: (narrow(), narrow()),
        "extint_add_128": lambda: (wide(), wide()),
        "extint_sub_128": lambda: (wide(), wide()),
        "extint_gt_128": lambda: (wide(), wide()),
        "extint_divmod_128_64": lambda: (wide(), abs(narrow())),
        "extint_floordiv_128_64": lambda: (wide(), abs(narrow())),
        "extint_ceildiv_128_64": lambda: (wide(), abs(narrow())),
    }.items():
        cases = [make() for _ in range(2000)]
        assert try_all(name, cases) == real(try_all, name, cases)


# ----------------------------------------------------------------------------------------
# overlap


def test_diophantine_random():
    """Also the amount of work: `max_work` decides what the result is."""
    r = random.Random(5)
    cases = []
    for _ in range(4000):
        n = r.randint(0, 5)
        big = r.choice((5, 20, 2**20))
        a = tuple(r.randint(0 if r.random() < 0.05 else 1, big) for _ in range(n))
        u = tuple(r.randint(-1 if r.random() < 0.05 else 0, 10) for _ in range(n))
        b = r.randint(0, max(0, sum(x * y for x, y in zip(a, u))) + 2)
        cases.append((a, u, b, r.choice((-1, 1, 3, 10, 100)),
                      # NumPy divides by zero when it simplifies those.
                      0 not in a and r.randint(0, 1), r.randint(0, 1)))

    want = real(try_all, "solve_diophantine", cases)
    module()
    assert try_all("solve_diophantine", cases) == want
    kinds = {w[0] for w in want if w and isinstance(w[0], str)}
    assert "RuntimeError" in kinds and None in want


@lines(r"""
t.solve_diophantine((3, 4), (1, 2), 11)
t.solve_diophantine(A=(3, 4), U=(1, 2), b=11, simplify=True, require_ub_nontrivial=1)
t.solve_diophantine((3, 4), (1, 2), 5, require_ub_nontrivial=1)
t.solve_diophantine((3, 4), (4, 2), 10, require_ub_nontrivial=1)
t.solve_diophantine([3, 4], (1, 2), 5)
t.solve_diophantine((3, 4), (1,), 5)
t.solve_diophantine((3, 4), (1, 2.5), 5)
t.solve_diophantine((3, 4), (1, 2**70), 5)
t.solve_diophantine((3, 4), (1, 2), 2.5)
t.solve_diophantine((3, 4), (1, 2), -5)
t.solve_diophantine((3,)*130, (1,)*130, 1)
t.solve_diophantine((3,)*131, (1,)*131, 1)
t.solve_diophantine((2**62, 2**62+1), (2**62, 2**62), 2**62)
t.solve_diophantine((2**62, 2**62), (2**62, 2**62), 2**62, simplify=1)
t.solve_diophantine((), (), 0)
t.solve_diophantine((), (), 1)
t.solve_diophantine((3, 4))
t.solve_diophantine((3, 4), (1, 2), 11, 1, 0, 0, 0)
t.solve_diophantine((3, 4), (1, 2), 11, q=1)
a = np.zeros((3, 4));; t.internal_overlap(a)
t.internal_overlap([1, 2], max_work=0)
t.internal_overlap(np.zeros(3), -3)
t.internal_overlap(np.zeros(3), max_work=-2)
t.internal_overlap(object, 1.5)
t.internal_overlap()
""")
def test_overlap(line, late):
    same_line(T + line, late)


def test_internal_overlap_random():
    r = random.Random(7)
    cases = []
    for _ in range(3000):
        n = r.randint(1, 4)
        shape = [r.randint(1, 6) for _ in range(n)]
        cases.append((shape, [r.randint(-12, 12) for _ in range(n)], r.choice((-1, -2, 0, 1, 10))))

    def run(cases):
        import numpy._core._multiarray_tests as t

        result = []
        for shape, strides, work in cases:
            low = -sum(s * (n - 1) for n, s in zip(shape, strides) if s < 0)
            a = np.ndarray(shape, "i1", bytes(300), low, strides)
            try:
                result.append(t.internal_overlap(a, work))
            except ValueError as e:
                result.append(str(e))
        return result

    want = same(run, cases)
    assert "Exceeded max_work" in str(want) and "True" in str(want) and "False" in str(want)


# ----------------------------------------------------------------------------------------
# converters

VALUES = r"""None, "C", "c", "f", "A", "Keep", "K", "corder", b"F", b"xyz", "", 0, 1, 2, 3, 7, -1, 1.5, True,
"big", "B", ">", "<", "=", "|", "little", "L", "native", "n", "i", "swap", "S", "s", b"b", "q", "quicksort",
"Q", "h", "heap", "heapsort", "m", "mergesort", "stable", "introselect", "I", "intro", "left", "right", "r",
"RIGHT", b"left", "l", "clip", "wrap", "raise", "Clip", "RAISE", "w", b"wrap", "no", "equiv", "safe",
"same_kind", "unsafe", "same_value", "Safe", "u", b"safe", "same", "\xe9", "\ud800", (), [1], (1, 2)""".replace("\n", " ")


@pytest.mark.parametrize("name", ["byteorder", "sortkind", "selectkind", "searchside", "order", "clipmode",
                                  "casting"])
def test_converters(name):
    module()
    # NumPy forgets to report bad numbers for `mode`, which only shows when nothing else follows.
    values = VALUES.replace("3, 7, -1,", "") if name == "clipmode" else VALUES
    want = same_line_all(f"t.run_{name}_converter(v)", values)
    assert any("NPY_" in str(w) for w in want) and any("Error" in str(w) for w in want)


def same_line_all(expression, values):
    """The expression for each of the values `v`, with both libraries."""
    from conftest import _ask

    source = f"""def run():
    import numpy._core._multiarray_tests as t
    result = []
    for v in [{values}]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                result.append({expression})
            except Exception as e:
                result.append((type(e).__name__, str(e)))
        result.append([(w.category.__name__, str(w.message)) for w in caught])
    return result
"""
    import warnings

    scope = {"np": np(), "warnings": warnings}
    exec(source, scope)
    got = scope["run"]()
    kind, want = _ask(source, "run", ())[:2]
    assert kind == "value"
    assert got == want
    return want


@lines(r"""
t.run_intp_converter(())
t.run_intp_converter(3)
t.run_intp_converter((3, -4))
t.run_intp_converter([1, True, np.array(3)])
t.run_intp_converter(None)
t.run_intp_converter(1.5)
t.run_intp_converter((1, "a"))
t.run_intp_converter(2**70)
t.run_intp_converter([2**70])
t.run_intp_converter((1,) * 64)
t.run_intp_converter((1,) * 65)
t.run_intp_converter()
t.run_intp_converter(1, 2)
t.run_scalar_intp_converter(3)
t.run_scalar_intp_converter([3, 4])
t.run_scalar_intp_converter(())
t.run_scalar_intp_converter(None)
t.run_scalar_intp_converter("a")
t.run_scalar_intp_from_sequence(3)
t.run_scalar_intp_from_sequence([3])
t.run_scalar_intp_from_sequence([3, 4])
t.run_scalar_intp_from_sequence([3, 1.5])
t.run_scalar_intp_from_sequence([1.5, 3])
t.run_scalar_intp_from_sequence(None)
t.run_scalar_intp_from_sequence(1.5)
t.run_scalar_intp_from_sequence(2**70)
t.run_scalar_intp_from_sequence("ab")
t.run_scalar_intp_from_sequence()
t.run_order_converter()
t.run_order_converter("C", 1)
[t.IsPythonScalar(x) for x in (1, 1.5, 1j, True, b"a", "a", None, [], (1,), object, bytearray(b"a"))]
t.IsPythonScalar()
t.npy_import_entry_point("collections:OrderedDict") is __import__("collections").OrderedDict
t.npy_import_entry_point("nothing.at.all:x")
t.npy_import_entry_point("collections:nothing")
t.npy_import_entry_point("collections")
t.npy_import_entry_point("\xe9:a")
t.npy_import_entry_point(3)
""")
def test_shapes_and_scalars(line, late):
    same_line(T + line, late)


# ----------------------------------------------------------------------------------------
# mathematics

FUNCTIONS = ("cabs", "carg", "log10", "cosh", "sinh", "tan", "tanh")


@pytest.mark.parametrize("name", FUNCTIONS)
def test_math(name):
    values = [0.0, -0.0, 1.0, -1.5, 1e-300, 3e200, 1e-40, float("inf"), float("-inf"), 0.1, 700.0, 3 + 4j,
              complex(-0.0, 0.0), complex(1e200, 1e200), complex("inf-infj"), complex("nan+1j"), 5, True]

    def run(name, values, suffixes):
        import numpy._core._multiarray_tests as t

        result = []
        for suffix in suffixes:
            f = getattr(t, f"npy_{name}{suffix}")
            for v in values:
                for given in (v, [v, 2], np.array([v]), np.array([v], ">c16"), np.array([v], "F")):
                    try:
                        r = f(given)
                        result.append((r.dtype.char, r.shape, r.astype("d").tobytes().hex()))
                    except Exception as e:
                        result.append((type(e).__name__, str(e)))
        return result

    same(run, name, values, ("f", ""))
    # `longdouble` is a C double here, so that the last digit can differ, and the name in errors does.
    module()
    got, want = (sum(f(run, name, values, "l"), ()) for f in (same_run, real))
    assert len(got) == len(want)
    for g, w in zip(got, want):
        if isinstance(w, str) and len(w) == 16:
            g, w = (struct.unpack("d", bytes.fromhex(x))[0] for x in (g, w))
            assert repr(g) == repr(w) or math.isclose(g, w, rel_tol=1e-15)
        else:
            assert g == w or "cast" in w


def same_run(function, *args):
    """The function with our library."""
    scope = {"np": np()}
    exec(textwrap.dedent(inspect.getsource(function)), scope)
    return scope[function.__name__](*args)


@lines(r"""
t.npy_tanf("a")
t.npy_tanf(1e300)
t.npy_log10(np.array(3))
t.npy_log10(-1.0)
t.npy_cabsf(np.array([1j]))
t.npy_cabsf(np.array(1j))
t.npy_tan(np.arange(3, 6, dtype="u1"))
t.npy_tanf(np.arange(3, 6, dtype="u1"))
t.npy_tanf(np.arange(3, 6))
t.npy_tan()
t.npy_tan(1, 2)
t.get_struct_alignments()
t.get_struct_alignments(1, 2)
t.get_fpu_mode()
t.get_fpu_mode(1)
[t.format_float_OSprintf_g(x, p) for x in (0.0, -0.0, 1.0, 0.1, 1/3, 1e100, 1.5e-7, 5e-324, float("inf"), float("-nan")) for p in (0, 1, 2, 5, 17, 30, 900)]
[t.format_float_OSprintf_g(5e-324, p) for p in (1000, 1018, 1100, 5000)]
t.format_float_OSprintf_g(1.5, -1)
t.format_float_OSprintf_g(1.5)
t.format_float_OSprintf_g(1.5, "a")
t.format_float_OSprintf_g(1.5, 2, 3)

# late: needs F-object
t.npy_cabs(None)
""")
def test_math_arguments(line, late):
    same_line(T + line, late)


# ----------------------------------------------------------------------------------------
# arrays


@lines(r"""
a = np.arange(6.).reshape(2, 3);; b = a.T;; c = t.npy_create_writebackifcopy(b);; c[...] = 7;; before = a.copy();; f = b.flags.writeable;; t.npy_resolve(c);; (before, a, f, b.flags.writeable, c.flags.writebackifcopy, c.base, c)
a = np.arange(6.).reshape(2, 3).T;; c = t.npy_create_writebackifcopy(a);; w = a.flags.writeable;; c[...] = 7;; t.npy_discard(c);; (w, a, a.flags.writeable, c.flags.writebackifcopy, c.base, c)
a = np.arange(6.);; t.npy_create_writebackifcopy(a) is a
a = np.arange(6., dtype=">f8");; t.npy_create_writebackifcopy(a) is a
a = np.arange(6.);; a.flags.writeable = False;; t.npy_create_writebackifcopy(a)
a = np.arange(6.)[::2];; a.flags.writeable = False;; t.npy_create_writebackifcopy(a)
class A(np.ndarray): pass;; a = np.arange(6.)[::2].view(A);; c = t.npy_create_writebackifcopy(a);; r = (type(c).__name__, c.flags.writebackifcopy);; t.npy_resolve(c);; r
t.npy_create_writebackifcopy([1])
t.npy_abuse_writebackifcopy([1])
t.npy_resolve([1])
t.npy_discard([1])
t.npy_abuse_writebackifcopy(np.arange(6))
a = np.arange(6);; t.npy_abuse_writebackifcopy(a[::2]);; a
a = np.arange(6);; (t.npy_resolve(a), t.npy_discard(a), a)
t.npy_ensurenocopy(np.arange(3))
t.npy_ensurenocopy([1])
t.npy_ensurenocopy(3)
t.npy_ensurenocopy(b"abc")
t.npy_char_deprecation()
a = t.get_c_wrapping_array(True);; (a, a.flags, a.base, a.strides)
a = t.get_c_wrapping_array(0);; (a, a.flags, a.base, a.strides)
a = t.get_c_wrapping_array(0);; a.flags.writeable = True
a = t.get_c_wrapping_array(True);; a.flags.writeable = False;; a.flags.writeable = True;; a.flags
t.get_c_wrapping_array(np.array([1, 2]))
a = np.arange(4.);; b, c = t.incref_elide(a);; (a, b, c, b is a)
t.incref_elide_l([1, 2, 3, 4, "ab"])
a = np.arange(6).reshape(2, 3);; (t.array_indexing(0, a, 1), t.array_indexing(0, a, -1))
t.array_indexing(0, np.arange(3), 1)
t.array_indexing(0, np.arange(3), 5)
t.array_indexing(0, np.arange(3), -4)
t.array_indexing(0, np.array(3), 0)
a = np.arange(3);; t.array_indexing(1, a, 1, 7);; t.array_indexing(1, a, -1, 9);; a
a = np.arange(3);; t.array_indexing(1, a, 3, 7)
a = np.arange(3);; t.array_indexing(1, a, 1)
t.array_indexing(1, np.array(3), 0, 1)
t.array_indexing(2, np.arange(3), 1, 7)
t.array_indexing(0, 5, 1)
t.array_indexing(0, np.arange(3))
[t.test_as_c_array(np.arange(24.).reshape(2, 3, 4), i, j, k) for i in (0, 1) for j in (0, 2) for k in (0, 3)]
t.test_as_c_array(np.arange(24.).reshape(4, 6).T, 1, 2)
t.test_as_c_array(np.arange(24.)[::-2], 1)
[t.test_as_c_array(np.array([0.1, 1 / 3, 1e300]), i) for i in range(3)]
t.test_as_c_array(np.array(1.), 1)
t.test_as_c_array(np.zeros((1, 1, 1, 1)), 1)
t.test_as_c_array([1.], 1)
t.test_as_c_array(np.zeros(3))
""")
def test_arrays(line, late):
    same_line(T + line, late)


@lines(r"""
a = np.arange(200000.);; b, c = t.incref_elide(a);; (b[-1] == a[-1], c[-1] == 2 * a[-1])
l = [1, 1, 1, 1, np.arange(200000.)];; r = t.incref_elide_l(l);; (l[4][5], r[5], r is l[4])
""")
def test_operands_with_one_reference(line, late):
    # NumPy remembers from which addresses it was called. After many calls it takes the function for
    # the interpreter and overwrites the operand.
    forget()
    same_line(T + line, late)


def test_mistakes_that_crash_numpy():
    t = module()
    with pytest.raises(IndexError, match="list index out of range"):
        t.incref_elide_l([1, 2])
    with pytest.raises(TypeError, match="test needs ndarray input"):
        t.incref_elide([1, 2])
    with pytest.raises(IndexError):
        t.test_as_c_array(np().zeros(3), 3)
    with pytest.raises(ValueError, match="integer clipmode"):
        t.run_clipmode_converter(3)
    with pytest.raises(ValueError):
        t.create_custom_field_dtype(np().dtype([("a", object)]), int, 3)
    for name in ("npy_tan", "npy_cabs"):
        with pytest.raises(ValueError):
            getattr(t, name)([])


BUFFERS = ("SIMPLE", "WRITABLE", "STRIDES", "ND", "C_CONTIGUOUS", "F_CONTIGUOUS", "ANY_CONTIGUOUS", "INDIRECT",
           "FORMAT", "STRIDED", "STRIDED_RO", "RECORDS", "RECORDS_RO", "FULL", "FULL_RO", "CONTIG", "CONTIG_RO")


def test_buffer_info():
    def run(names):
        import numpy._core._multiarray_tests as t

        a = np.arange(24.).reshape(2, 3, 4)
        read_only = np.arange(3)
        read_only.flags.writeable = False
        objects = [a, a.T, a[:, ::2], a[:, :1], a[:0], np.array(1), read_only, b"abc", bytearray(b"abc"), 5]
        result = []
        for x in objects:
            for flags in [[n] for n in names] + [["ND", "WRITABLE"], ["STRIDES", "FORMAT"], [], "ND", ["nd"], 3]:
                try:
                    result.append(t.get_buffer_info(x, flags))
                except Exception as e:
                    result.append((type(e).__name__, str(e)))
        return repr(result)

    same(run, BUFFERS)


@lines(r"""
a = np.arange(4);; t.corrupt_or_fix_bufferinfo(a);; memoryview(a)
class A(np.ndarray): pass;; a = np.arange(4).view(A);; t.corrupt_or_fix_bufferinfo(a);; memoryview(a)
a = np.arange(4);; t.corrupt_or_fix_bufferinfo(a);; t.corrupt_or_fix_bufferinfo(a);; memoryview(a)
a = np.arange(4);; m = memoryview(a);; t.corrupt_or_fix_bufferinfo(a)
t.corrupt_or_fix_bufferinfo([1])

t.corrupt_or_fix_bufferinfo(np.arange(4)[0])
a = np.zeros(1, "i4,i4")[0];; t.corrupt_or_fix_bufferinfo(a);; memoryview(a)
a = np.zeros(1, "i4,i4")[0];; t.corrupt_or_fix_bufferinfo(a);; t.corrupt_or_fix_bufferinfo(a);; memoryview(a)

t.fromstring_null_term_c_api(b"1 2 3")
t.fromstring_null_term_c_api(b"1 2 3\0 4")
t.fromstring_null_term_c_api(b"1 2 a")
t.fromstring_null_term_c_api("1 2")
t.fromstring_null_term_c_api(b"")
t.fromstring_null_term_c_api(b"nan inf 0x10 1e400 -0")
t.fromstring_null_term_c_api([1])
""")
def test_corrupt_buffer(line, late):
    same_line(T + line, late)


N = T + "x = np.array([[0.0, 1.0], [2.0, 3.0]]);;y = np.arange(1.0, 6.0);;o = np.array([[1, 2.5], ['a', None]], object);;"
N += """s = tuple(np.empty([1] * (2 * i) + [1024] + [1] * (15 - 2 * i)) for i in range(7))
def large(axis, mode):
    try:
        return t.test_nditer_too_large(s, axis, mode)
    except ValueError as e:
        return str(e)
;;"""


@lines(r"""
t.test_neighborhood_iterator(x, [-1, 0, -1, 1], x[0], 0)
t.test_neighborhood_iterator(x, [-1, 0, -1, 1], x[0], 1)
t.test_neighborhood_iterator(x, [-1, 0, -1, 1], 4, 2)
t.test_neighborhood_iterator(x, [-1, 0, -1, 1], 4, 2, 2)
t.test_neighborhood_iterator(x, [-1, 0, -1, 1], [7, 8], 2)
t.test_neighborhood_iterator(x, [-1, 0, -1, 1], 0, 3)
t.test_neighborhood_iterator(x, [-1, 0, -1, 1], 0, 4)
t.test_neighborhood_iterator(x, (-3, 4, -5, 2), 0, 3, 1)
t.test_neighborhood_iterator(x, (-3, 4, -5, 2), 0, 4, 1)
t.test_neighborhood_iterator(x[::-1, ::-1], [-1, 0, -1, 1], 0, 4)
t.test_neighborhood_iterator(x.T, [0, 0, 1, 2], 0, 1)
t.test_neighborhood_iterator(y, [-2, 2], 1, 4), t.test_neighborhood_iterator(y, [-2, 2], 1, 3)
t.test_neighborhood_iterator(y, [-9, -8], 1, 4), t.test_neighborhood_iterator(y, [8, 9], 1, 3)
t.test_neighborhood_iterator(np.arange(5, dtype="i4"), [-1, 1], np.array(3, "i4"), 2)
t.test_neighborhood_iterator(np.arange(5, dtype="i4"), [-1, 1], np.array(3, "i1"), 0)
t.test_neighborhood_iterator(o, [-1, 0, -1, 1], 4, 0)
t.test_neighborhood_iterator(o, [-1, 0, -1, 1], 4, 1)
t.test_neighborhood_iterator(o, [-1, 0, -1, 1], np.array(4, object), 2)
t.test_neighborhood_iterator(o, [-1, 0, -1, 1], 4, 3), t.test_neighborhood_iterator(o, [-1, 0, -1, 1], 4, 4)
t.test_neighborhood_iterator(np.arange(5), [-1, 1], 1, 0)
t.test_neighborhood_iterator(y, [-1, 1, 1], 1, 0)
t.test_neighborhood_iterator(y, [-1], 1, 0)
t.test_neighborhood_iterator(y, ["a", 1], 1, 0)
t.test_neighborhood_iterator(y, [1.5, 1], 1, 0)
t.test_neighborhood_iterator(y, [2**70, 1], 1, 0)
t.test_neighborhood_iterator(y, [-1, 1], 1, 5)
t.test_neighborhood_iterator(y, [-1, 1], 1, 0, 5)
t.test_neighborhood_iterator(y, [-1, 1], 1, 0, 4), t.test_neighborhood_iterator(y, [-1, 1], 1, 0, 2)
t.test_neighborhood_iterator(o, [-1, 0, -1, 1], np.array([4, 5], object), 2, 1)
t.test_neighborhood_iterator(y, [-1, 1], 1)
t.test_neighborhood_iterator(np.array(1.0), [], 1, 0)
t.test_neighborhood_iterator(np.zeros([1] * 11), [0, 0] * 11, 1.0, 0)
t.test_neighborhood_iterator_oob(y, [-2, 4], 0, [0, 0], 0)
t.test_neighborhood_iterator_oob(y, [-1, 3], 0, [-1, 1], 1)
t.test_neighborhood_iterator_oob(y, [-1, 3], 4, [-1, 1], 0)
t.test_neighborhood_iterator_oob(y, [-1, 3], 0, [-2, 0], 4)
t.test_neighborhood_iterator_oob(y, [-1, 3], 3, [-1, 1], 0), t.test_neighborhood_iterator_oob(y, [-1, 3], 0, [-2, 0], 3)
t.test_neighborhood_iterator_oob(y, [-3, 9], 3, [-4, 4], 4)
t.test_neighborhood_iterator_oob(x, [-1, 2, 0, 1], 1, [-1, 0, -1, 1], 4)
t.test_neighborhood_iterator_oob(x, [-1, 2, 0, 1], 1, [-1, 0, -1, 1], 3)
t.test_neighborhood_iterator_oob(np.arange(5), [-1, 1], 0, [-1, 1], 0)
t.test_neighborhood_iterator_oob(y, [-1, 1, 1], 0, [-1, 1], 0)
t.test_neighborhood_iterator_oob(y, [-1, 1], 0, [-1, 1, 1], 0)
t.test_neighborhood_iterator_oob(y, [-1, 1], 0, [-1, None], 0)
t.test_neighborhood_iterator_oob(y, [-1, 1], 7, [-1, 1], 0)
t.test_neighborhood_iterator_oob(y, [-1, 1], 0, [-1, 1], 7)
[large(axis, mode) for axis in range(-1, 14) for mode in range(8)]
[t.test_nditer_too_large((np.arange(3),), axis, mode) for axis in (-1, 0) for mode in range(8)]
[t.test_nditer_too_large((np.zeros((2, 3)), np.arange(3)), axis, mode) for axis in (-1, 0, 1) for mode in range(8)]
t.test_nditer_too_large((np.zeros((2, 3)), np.arange(3)), 2, 7)
t.test_nditer_too_large([x], 0, 0)
t.test_nditer_too_large((x, 1), 0, 0)
t.test_nditer_too_large((x,) * 65, 0, 0)
t.test_nditer_too_large((x, y), 0, 0)
t.test_nditer_too_large((x[:0],), -1, 3)
t.test_nditer_too_large((x[:0],), -1, 4)
t.test_nditer_too_large((x[:0],), -1, 0)
""")
def test_iterators(line, late):
    same_line(N + line, late)


@pytest.mark.skipif(sys.platform == "win32", reason="ctypes finds no symbols of libraries like that")
def test_forward_pointer():
    """NumPy's tests of `ctypeslib` find it by its name."""
    forward = ctypes.CDLL(str(library())).forward_pointer
    forward.restype = ctypes.c_void_p
    forward.argtypes = (ctypes.c_void_p,)
    assert forward(123456789) == 123456789 and forward(None) is None


# ----------------------------------------------------------------------------------------
# dtypes


@lines(r"""
class T: pass;; d = t.create_custom_field_dtype(np.dtype([("field", object)]), T, 0);; (repr(d), d.type is T, d.kind, d.char, d.itemsize, d.names, d.flags, d.hasobject)
class T: pass;; d = t.create_custom_field_dtype(np.dtype([("field", object)]), T, 0);; np.zeros(2, d).tolist()
class T: pass;; t.create_custom_field_dtype(np.dtype([("field", object)]), T, 1)
class T: pass;; t.create_custom_field_dtype(np.dtype([("field", object)]), T, 2)
t.create_custom_field_dtype(np.dtype([("a", object), ("b", object)]), int, 0)
t.create_custom_field_dtype(np.dtype([("a", int)]), int, 0)
t.create_custom_field_dtype(np.dtype("O"), int, 0)
t.create_custom_field_dtype("O", int, 0)
t.create_custom_field_dtype(np.dtype("O"), 3, 0)
t.create_custom_field_dtype(np.dtype("O"), int)

# late: needs F-object
class T: pass;; d = t.create_custom_field_dtype(np.dtype([("field", object)]), T, 0);; np.array([1, "a"], d).tolist()
class T: pass;; d = t.create_custom_field_dtype(np.dtype([("field", object)]), T, 0);; o = object();; n = sys.getrefcount(o);; a = np.array([o], d);; m = sys.getrefcount(o);; del a;; (m - n, sys.getrefcount(o) - n)
""")
def test_custom_field_dtype(line, late):
    same_line(T + line, late)


ALL_CASTS = """
import sys
user_dtypes, *tests = sys.argv[1:]
if tests:
    sys.path.insert(0, tests[0])
    from conftest import compiled
else:
    from importlib import import_module as compiled
t = compiled("numpy._core._multiarray_tests")
if user_dtypes == "True":
    compiled("numpy._core._multiarray_umath")._get_sfloat_dtype()
    compiled("numpy._core._rational_tests")
for c in t.get_all_cast_information():
    print(repr(list(c.items())))
"""


@pytest.mark.parametrize("user_dtypes", [False, True])
def test_all_casts(user_dtypes):
    """In fresh processes, as the list has what was used before."""
    import os

    path = [str(package().parent), str(library().parent)]
    ours = subprocess.run([sys.executable, "-c", ALL_CASTS, str(user_dtypes), os.path.dirname(__file__)],
                          capture_output=True, text=True, env=os.environ | {"PYTHONPATH": path[0]}, check=True)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    theirs = subprocess.run([sys.executable, "-c", ALL_CASTS, str(user_dtypes)], capture_output=True, text=True,
                            env=env, check=True)
    assert len(theirs.stdout.splitlines()) > 100
    assert ours.stdout.splitlines() == theirs.stdout.splitlines()


# ----------------------------------------------------------------------------------------
# the table of identities


@lines(r"""
t.create_identity_hash(0)
t.create_identity_hash(64)
t.create_identity_hash(-1)
t.create_identity_hash("a")
t.identity_hash_get_item(3, (1,))
t.identity_hash_set_item_default(3, (1,), 1)
h = t.create_identity_hash(2);; repr(h).split(" at ")[0]
h = t.create_identity_hash(2);; t.identity_hash_get_item(h, (1,))
h = t.create_identity_hash(2);; t.identity_hash_get_item(h, [1, 2])
h = t.create_identity_hash(2);; t.identity_hash_set_item_default(h, 5, 1)
h = t.create_identity_hash(63);; t.identity_hash_get_item(h, (1,) * 63)
h = t.create_identity_hash(1);; k = "abcd";; r = [t.identity_hash_get_item(h, (k,)), t.identity_hash_set_item_default(h, (k,), 5), t.identity_hash_set_item_default(h, (k,), 6), t.identity_hash_get_item(h, (k,))];; r
h = t.create_identity_hash(1);; a, b = [1], [1];; t.identity_hash_set_item_default(h, (a,), 5);; (t.identity_hash_get_item(h, (a,)), t.identity_hash_get_item(h, (b,)))
""")
def test_identity_hash(line, late):
    same_line(T + line, late)


@pytest.mark.parametrize("length", [1, 2, 3, 6])
def test_identity_hash_random(length):
    t = module()
    table = t.create_identity_hash(length)
    pool = [object() for _ in range(20)]
    r = random.Random(length)
    known = {}
    for _ in range(3000):
        key = tuple(r.choice(pool) for _ in range(length))
        value = object()
        ids = tuple(map(id, key))
        assert t.identity_hash_get_item(table, key) is known.get(ids)
        if r.random() < 0.5:
            assert t.identity_hash_set_item_default(table, key, value) is known.setdefault(ids, value)


def test_identity_hash_owns():
    t = module()
    table = t.create_identity_hash(1)
    key, value = object(), object()
    counts = sys.getrefcount(key), sys.getrefcount(value)
    t.identity_hash_set_item_default(table, (key,), value)
    t.identity_hash_set_item_default(table, (key,), None)
    assert sys.getrefcount(key) > counts[0] and sys.getrefcount(value) == counts[1] + 1
    del table
    gc.collect()
    assert (sys.getrefcount(key), sys.getrefcount(value)) == counts


def test_no_leaks():
    """Memory that the interpreter counts stays the same."""
    t, n = module(), np()

    def work():
        a = n.arange(12.).reshape(3, 4)
        t.npy_resolve(t.npy_create_writebackifcopy(a.T))
        t.get_buffer_info(a, ["FULL"])
        t.get_c_wrapping_array(True)
        t.incref_elide(a)
        t.array_indexing(1, a, 0, 5)
        t.solve_diophantine((3, 4), (1, 2), 11)
        t.internal_overlap(a)
        t.extint_mul_64_64(5, 2**40)
        t.get_all_cast_information()
        t.run_intp_converter((1, 2))
        t.format_float_OSprintf_g(1.5, 3)
        t.npy_tan(1.0)
        for f, args in itertools.product((t.get_buffer_info, t.identity_hash_get_item), ((a, ["x"]), (a, 3))):
            with pytest.raises((ValueError, TypeError)):
                f(*args)

    for _ in range(5):
        work()
    gc.collect()
    before = sys.getallocatedblocks()
    for _ in range(2000):
        work()
    gc.collect()
    assert sys.getallocatedblocks() - before < 1000
