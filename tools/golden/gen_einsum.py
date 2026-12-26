"""Golden cases for `einsum`, `c_einsum` and `einsum_path`.

* `einsum_sums`, `einsum_layouts`: random subscripts, dtypes, shapes and memory layouts for
  `c_einsum`. All sums have to be the same bit by bit.
* `einsum_long`: sums over more elements than the buffers of the iterator have.
* `einsum_steps`: `einsum` with `optimize`. Steps that NumPy leaves to BLAS may round differently.
* `einsum_paths`: `einsum_path` with its reports.
* `einsum_errors`: mistakes of all kinds.
* `einsum_numpy_tests`: all calls that NumPy's own tests make.
* `einsum_objects`, `einsum_times`: arrays of objects and of dates.
* `einsum_calls`: the operations on objects, in their order.

NumPy takes the letters for `...` from a set, whose order differs from run to run. They are
sorted here, as in the port.
"""

import itertools
import warnings

from golden import *  # must come before numpy
import numpy as np
from numpy.lib.stride_tricks import as_strided
from numpy._core import einsumfunc
from numpy._core.multiarray import c_einsum

INTEGERS = "bBhHiIlLqQ"
FLOATS = "efdg"
COMPLEX = "FDG"
NUMBERS = "?" + INTEGERS + FLOATS + COMPLEX
LETTERS = einsumfunc.einsum_symbols


class SortedSymbols:
    def __sub__(self, used):
        return sorted(set(LETTERS) - used)


einsumfunc.einsum_symbols_set = SortedSymbols()


# --- operands -----------------------------------------------------------------------------

_POOLS = {}


def pool(dtype):
    """Random elements that all arrays share: this keeps the files small."""
    dtype = np.dtype(dtype)
    if dtype not in _POOLS:
        rng = np.random.default_rng(ord(dtype.char))
        n = 240
        if dtype.kind == "b":
            x = rng.random(n) < 0.6
        elif dtype.kind in "iu":
            x = sample(dtype, (n,), rng)
            x[::2] = rng.integers(0, 10, n)[::2]
        elif dtype.char in "gG":
            # Sums have to be exact in double precision, which is all that the port has.
            x = rng.integers(-9, 10, n) / 2
            if dtype.kind == "c":
                x = x + 1j * rng.integers(-9, 10, n)
        else:
            scale = 10.0 ** rng.integers(-3, 3 if dtype.char == "e" else 5, n)
            x = rng.normal(size=n) * scale
            if dtype.kind == "c":
                x = x + 1j * rng.normal(size=n) * scale[::-1]
        _POOLS[dtype] = x.astype(dtype)
    return _POOLS[dtype]


def elements(rng, dtype, shape):
    """An array of elements of the pool."""
    n = int(np.prod(shape, dtype=int))
    x = pool(dtype)
    start = 3 * int(rng.integers(0, 30))
    return np.resize(x[start : start + 48], n).reshape(shape) if n else np.zeros(shape, dtype)


def laid_out(rng, x, layout):
    """The elements of `x` in a new array with this memory layout."""
    if layout == "C" or x.ndim == 0 and layout in ("F", "reversed", "gaps", "gaps F", "broadcast"):
        return x.copy()
    if layout == "F":
        return x.copy(order="F")
    if layout == "reversed":
        flip = tuple(slice(None, None, int(s)) for s in rng.choice([1, -1, -1], x.ndim))
        return x[flip].copy()[flip]
    if layout in ("gaps", "gaps F"):
        steps = [int(s) for s in rng.choice([1, 2, 2, 3], x.ndim)]
        full = np.zeros([n * s for n, s in zip(x.shape, steps)], x.dtype, order=layout[-1:].replace("s", "C"))
        view = full[tuple(slice(None, None, s) for s in steps)]
        view[...] = x
        return view
    if layout == "broadcast":
        # The first element of one axis for all.
        axis = int(rng.integers(0, x.ndim))
        first = x.take([0], axis) if x.shape[axis] else x
        first = first.copy()
        strides = [0 if i == axis and x.shape[axis] else s for i, s in enumerate(first.strides)]
        return as_strided(first, x.shape, strides)
    if layout == "swapped":
        return x.astype(x.dtype.newbyteorder(">"))
    if layout in ("unaligned", "odd"):
        # A field of a structure: not aligned, or at a distance that is no multiple of the size.
        pad = "u1" if layout == "unaligned" else "u4"
        if x.dtype.char in "gG":
            return x.copy()
        out = np.zeros(x.shape, np.dtype([("p", pad), ("x", x.dtype)]))
        out["x"] = x
        return out["x"]
    raise ValueError(layout)


# --- random subscripts ---------------------------------------------------------------------


def random_shape(rng, used, sizes, most):
    """Labels of one operand. `sizes` has the lengths of all labels so far."""
    n = int(rng.choice([0, 1, 2, 3, 4], p=[0.05, 0.25, 0.4, 0.2, 0.1]))
    labels = ""
    for _ in range(n):
        if used and rng.random() < 0.65:
            labels += str(rng.choice(sorted(used)))
        else:
            labels += str(rng.choice(list("abcdeXYZ")))
        used.add(labels[-1])
        sizes.setdefault(labels[-1], int(rng.choice([1, 2, 3, 4, 5, 7, 9], p=[0.12, 0.22, 0.22, 0.16, 0.12, 0.08, 0.08])) if rng.random() > 0.03 else 0)
    return labels


def random_equation(rng, nop=None, most=4000):
    """Subscripts, and the shape of every operand."""
    while True:
        k = nop or int(rng.choice([1, 2, 3, 4], p=[0.3, 0.4, 0.2, 0.1]))
        used, sizes = set(), {}
        terms = [random_shape(rng, used, sizes, most) for _ in range(k)]
        if rng.random() < 0.12:
            # Longer runs, for the vector loops.
            for label in sorted(used):
                if rng.random() < 0.4:
                    sizes[label] = int(rng.integers(8, 40))
        extra = [int(n) for n in rng.integers(1, 4, 2)]
        shapes, texts, unlabeled = [], [], 0
        ellipsis = rng.random() < 0.2
        for term in terms:
            shape = [1 if rng.random() < 0.06 else sizes[c] for c in term]
            # Axes with the same label need the same length.
            shape = [shape[term.index(c)] for c in term]
            if ellipsis and rng.random() < 0.8:
                own = extra[: int(rng.integers(0, 3))][::-1]
                own = [1 if rng.random() < 0.2 else n for n in own]
                at = int(rng.integers(0, len(term) + 1))
                shape[at:at] = own
                term = term[:at] + "..." + term[at:]
                unlabeled = max(unlabeled, len(own))
            shapes.append(shape)
            texts.append(term)
        text = ",".join(texts)
        if rng.random() < 0.65:
            out = [c for c in sorted(used) if rng.random() < 0.55]
            rng.shuffle(out)
            if unlabeled or ellipsis and rng.random() < 0.65:
                out.insert(int(rng.integers(0, len(out) + 1)), "...")
            text += "->" + "".join(out)
        # NumPy may write outside of an empty result.
        inputs, _, output = text.partition("->")
        kept = output if "->" in text else [c for c in used if inputs.count(c) == 1]
        if 0 in [sizes[c] for c in kept if c != "."]:
            continue
        total = np.prod([max(sizes[c], 1) for c in used] + extra[:unlabeled], dtype=float)
        if total <= most * 10 and sum(np.prod(s) for s in shapes) <= most:
            return text, shapes


LAYOUTS = ["C", "F", "reversed", "gaps", "gaps F", "broadcast", "unaligned", "swapped", "odd"]


def operand(rng, dtype, shape, plain=False):
    x = elements(rng, dtype, shape)
    p = np.array([5, 3, 2, 3, 2, 1, 0 if plain else 1, 0 if plain else 1, 0 if plain else 1], float)
    layout = str(rng.choice(LAYOUTS, p=p / p.sum()))
    return laid_out(rng, x, layout)


def types(rng, n):
    first = str(rng.choice(list(NUMBERS + "ffddFD")))
    chars = [first] * n
    if rng.random() < 0.25:
        chars = [str(rng.choice(list(NUMBERS))) for _ in range(n)]
        # complex128 holds a longdouble in the port.
        if set(chars) & set("gG"):
            chars = [first] * n
    return chars


def run_quietly(fn):
    """`fn`, without warnings about the overflow of numbers that are chosen at random."""

    def call(*args, **kwargs):
        with np.errstate(all="ignore"):
            return fn(*args, **kwargs)

    return call


quiet_c_einsum = run_quietly(c_einsum)
quiet_einsum = run_quietly(np.einsum)


def gen_sums():
    """All kinds of subscripts, mostly with contiguous operands."""
    g = Golden("core", "einsum_sums", duplicates="skip")
    rng = g.rng
    for _ in range(1900):
        text, shapes = random_equation(rng, most=300)
        chars = types(rng, len(shapes))
        ops = [elements(rng, c, s) for c, s in zip(chars, shapes)]
        g.case("c_einsum", quiet_c_einsum, text, *ops)
    # One to four vectors of all lengths, contiguous or not, or single numbers.
    for char in NUMBERS:
        for n in [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 32, 39]:
            for terms in ["i", "i,i", "i,", ",i", "i,i,i", "i,i,i,i"]:
                if len(terms) > 4 and n not in (5, 8, 17):
                    continue
                for out in ["->", "->i"]:
                    if terms == "i" and out == "->i":
                        continue
                    ops = [elements(rng, char, (n,) if t else ()) for t in terms.split(",")]
                    g.case("c_einsum", quiet_c_einsum, terms + out, *ops)
    g.save()


def gen_layouts():
    """Random layouts, orders, dtypes to calculate in, and arrays for the result."""
    g = Golden("core", "einsum_layouts", duplicates="skip")
    rng = g.rng
    for _ in range(2300):
        text, shapes = random_equation(rng, most=100)
        chars = types(rng, len(shapes))
        ops = [operand(rng, c, s) for c, s in zip(chars, shapes)]
        kwargs = {}
        if rng.random() < 0.4:
            kwargs["order"] = str(rng.choice(list("CFAK")))
        if rng.random() < 0.3:
            char = str(rng.choice(list("?bhilefdFD")))
            if not set(chars) & set("gG"):
                kwargs["dtype"] = np.dtype(char)
                kwargs["casting"] = str(rng.choice(["safe", "same_kind", "unsafe", "unsafe"]))
        if rng.random() < 0.3:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    result = quiet_c_einsum(text, *ops, **kwargs)
                except (ValueError, TypeError):
                    result = None
            if result is not None:
                char = result.dtype.char
                if char not in "gG" and rng.random() < 0.4:
                    char = str(rng.choice(list("bilefdFD")))
                    kwargs.setdefault("casting", str(rng.choice(["safe", "same_kind", "unsafe"])))
                kwargs["out"] = operand(rng, char, result.shape)
                if not kwargs["out"].flags.writeable:
                    kwargs["out"] = kwargs["out"].copy()
        g.case("c_einsum", quiet_c_einsum, text, *ops, mutates=[k for k in kwargs if k == "out"], **kwargs)
    # The result shares memory with an operand.
    for text, make in [
        ("ij,jk->ik", lambda x: (x[:3], x[3:6], x[3:6])),
        ("ij,jk->ik", lambda x: (x[:3], x[3:6], x[1:4])),
        ("ij->j", lambda x: (x[:4], x[0])),
        ("ij->j", lambda x: (x[1:4], x[0])),
        ("ij->ij", lambda x: (x[1:], x[:-1])),
        ("ij->ji", lambda x: (x[:3], x[:3])),
        ("ij->ij", lambda x: (x, x)),
        ("i,i->i", lambda x: (x[0], x[1], x[0])),
        ("i,i->i", lambda x: (x[:, 0], x[:, 1], x[::-1, 0])),
        ("i,->i", lambda x: (x[0], x[0, 0:1].reshape(()), x[0])),
        ("ij->", lambda x: (x, x[1, 1:2].reshape(()))),
    ]:
        for char in "?ilefdgFD":
            for kwargs in [{}, {"dtype": np.dtype("d"), "casting": "unsafe"}, {"order": "F"}]:
                if char == "g" and "dtype" in kwargs:
                    continue
                x = elements(rng, char, (6, 3)).copy()
                *ops, out = make(x)
                g.case("c_einsum", quiet_c_einsum, text, *ops, out=out, mutates="out", **kwargs)
    # Elements of the result share memory.
    for char in "?bild":
        for text, shapes, out in [
            ("bbc,Xb,,Xb->bXc", [(1, 1, 2), (5, 1), (), (5, 1)], (1, 5, 2)),
            ("dd...d,...dZ->...Zd", [(2, 2, 2, 3, 2), (1, 3, 2, 2)], (2, 3, 2, 2)),
            ("ij,j,i->ij", [(4, 3), (3,), (4,)], (4, 3)),
            ("ij,j,k->ik", [(4, 3), (3,), (2,)], (4, 2)),
            ("ij,jk,kl->li", [(2, 3), (3, 4), (4, 2)], (2, 2)),
        ]:
            for axis in range(len(out)):
                ops = [elements(rng, char, s) for s in shapes]
                x = elements(rng, char, out).copy()
                strides = [0 if i == axis else n for i, n in enumerate(x.strides)]
                x = as_strided(x, strides=strides)
                g.case("c_einsum", quiet_c_einsum, text, *ops, out=x, mutates="out")
    # Operands that go backwards, with and without an array for the result.
    for char in "lfdF":
        x = elements(rng, char, (5, 7)).copy()
        y = elements(rng, char, (5, 7)).copy()
        for flip in [np.s_[::-1], np.s_[:, ::-1], np.s_[::-1, ::-1]]:
            for text, shape in [("ij->i", (5,)), ("ij->j", (7,)), ("ij->", ()), ("ij->ij", (5, 7))]:
                out = np.zeros(shape, char)
                g.case("c_einsum", c_einsum, text, x[flip], out=out, mutates="out")
                g.case("c_einsum", c_einsum, text, x[flip])
                out = np.asarray(np.flip(out))
                g.case("c_einsum", c_einsum, text, x[flip], out=out, mutates="out")
            for text, shape in [("ij,ij->i", (5,)), ("ij,ij->j", (7,)), ("ij,ij->", ()), ("ij,ij->ji", (7, 5))]:
                g.case("c_einsum", c_einsum, text, x[flip], y[flip])
                g.case("c_einsum", c_einsum, text, x[flip], y[flip], out=np.zeros(shape, char), mutates="out")
                g.case("c_einsum", c_einsum, text, x[flip], y, out=np.zeros(shape, char), mutates="out")
    g.save()


def gen_long():
    """Sums that take several runs of the loops."""
    g = Golden("core", "einsum_long", duplicates="skip")
    rng = g.rng

    def call(text, *ops, **kwargs):
        if sum(op.nbytes for op in ops if 0 not in op.strides) < 1_000_000:
            g.case("c_einsum", quiet_c_einsum, text, *ops, **kwargs)

    for char in "?blefdgFDG":
        for n in [8191, 8192, 8193, 16411]:
            x, y = elements(rng, char, (n,)), elements(rng, char, (n,))
            call("i->", x)
            call("i,i->", x, y)
            if n > 8192 and char in "lefdF":
                call("i,->", x, y[5])
                call(",i", x[3], y)
                call("i,i,i", x, y, x)
                call("i,i,i,i", x, y, x, y)
                call("i->", x[::2])
                call("i,i->", x[::-1], y)
                call("i,i->", x[::-1], y[::-1])
    for char in "lefdF":
        for shape in [(2, 8200), (8200, 2), (2, 4099, 2), (3, 3, 1031), (90, 100), (2, 3, 5, 300)]:
            letters = "ijkl"[: len(shape)]
            for order in "CF":
                x = np.asarray(elements(rng, char, shape), order=order)
                y = elements(rng, char, shape)
                for out in ["", letters[0], letters[-1], letters[1:], letters[-1] + letters[0]]:
                    if rng.random() < 0.82 or np.prod([shape[letters.index(c)] for c in out], dtype=int) > 9000:
                        continue
                    call(f"{letters}->{out}", x)
                    if char in "fd" or order == "F":
                        call(f"{letters},{letters}->{out}", x, y)
                    if char in "ed":
                        call(f"{letters},{letters},{letters}->{out}", x, y, x)
    # With conversions.
    for a, b in ["fd", "ef", "ld", "df", "bD"]:
        for shape in [(16411,), (4200, 2), (3, 3, 1031), (2, 8200)]:
            letters = "ijk"[: len(shape)]
            x = elements(rng, a, shape)
            y = elements(rng, b, shape)
            for out in ["", letters[0], letters[-1]]:
                call(f"{letters}->{out}", x, dtype=np.dtype(b), casting="unsafe")
                if rng.random() < 0.65:
                    continue
                call(f"{letters},{letters}->{out}", x, y)
                call(f"{letters},{letters[-1]}->{out}", x, y[(0,) * (len(shape) - 1)])
                call(f"{letters},{letters[0]}->{out}", x, y[(slice(None),) + (0,) * (len(shape) - 1)])
    for order in "CFAK":
        x = elements(rng, "f", (19, 21, 26))
        y = elements(rng, "d", (21, 19))
        call("ijk,ji->k", x, y, order=order)
        call("ijk,ji->ik", x, y, order=order)
        call("ijk->ji", x, order=order)
        call("ijk->ji", x.astype("d"), order=order)
    # The largest number of runs that a repeated number takes.
    call("i->", np.broadcast_to(np.array(1.0 + 2.0**-39), 1_000_000))
    g.save()


# --- steps ----------------------------------------------------------------------------------

EQUATIONS = """
a,ab,abc->abc | a,b,ab->ab | ea,fb,gc,hd,abcd->efgh | ea,fb,abcd,gc,hd->efgh | abcd,ea,fb,gc,hd->efgh
| acdf,jbje,gihb,hfac | cd,bdhe,aidb,hgca,gc | abhe,hidj,jgba,hiab,gab | bdhe,acad,hiab,agac,hibd
| ab,ab,c-> | ab,ab,c->c | ab,ab,cd,cd-> | ab,ab,cd,cd->ac | ab,ab,cd,cd->cd | ab,ab,cd,cd,ef,ef->
| ab,cd,ef->abcdef | ab,cd,ef->acdf | ab,cd,de->abcde | ab,cd,de->be | ab,bcd,cd->abcd | ab,bcd,cd->abd
| eb,cb,fb->cef | dd,fb,be,cdb->cef | bca,cdb,dbf,afc-> | dcc,fce,ea,dbf->ab | fdf,cdd,ccd,afe->ae
| abcd,ad | ed,fcd,ff,bcf->be | baa,dcf,af,cde->be | bd,db,eac->ace | fff,fae,bef,def->abd
| efc,dbc,acf,fd->abe | ba,ac,da->bcd | ab,ab | ab,ba | abc,abc | abc,bac | abc,cba
| aab,fa,df,ecc->bde | ecb,fef,bad,ed->ac | bcf,bbb,fbf,fc-> | bb,ff,be->e | bcb,bb,fc,fff->
| fbb,dfd,fc,fc-> | afd,ba,cc,dc->bf | adb,bc,fa,cfc->d | bbd,bda,fc,db->acf | dba,ead,cad->bce
| aef,fbc,dca->bde | ij,jk->ik | ij,jk->ki | ij,kj->ik | bij,bjk->bik | bij,bkj->bki | ijb,jkb->bik
| i,i-> | i,j->ij | ij,j->i | i,ij->j | ij,ij->i | ij,ij->ij | ii,i-> | iij,jk->ik | ijk,jil->kl
| ijk,ijl->kl | abij,cbj->iac | ij->ji | ijj->i | ij,jk,kl->il | ij,jk,kl,lm->im | z,mz,zm->
| i,ij,j-> | ij,jk,ki-> | ,i,ij->j | , | i, | ,i->i | ij,k->ijk | ij,kl->ki
"""


def equations():
    return [e.strip().replace("\n", "") for e in EQUATIONS.split("|")]


def shapes_for(rng, text, sizes=None, single=0.0):
    sizes = sizes or {c: int(rng.integers(1, 5)) for c in LETTERS}
    return [
        [1 if rng.random() < single else sizes[c] for c in term]
        for term in text.split("->")[0].split(",")
    ]


def small(rng, dtype, shape):
    """Small integers: all sums are exact, in any order."""
    x = np.asarray(rng.integers(0, 2 if np.dtype(dtype).kind == "b" else 4, shape)).astype(dtype)
    if x.dtype.kind == "c":
        x = x + np.asarray(1j * rng.integers(-2, 3, shape)).astype(dtype)
    return np.asarray(x)


def gen_steps():
    """Integers, or numbers that are integers; and random numbers, whose cases end in `~`."""
    g = Golden("core", "einsum_steps", duplicates="skip")
    rng = g.rng
    strategies = [True, "greedy", "optimal", ("greedy", 10), ("optimal", 6), None]
    for text in equations():
        for _ in range(9):
            shapes = shapes_for(rng, text, single=float(rng.choice([0, 0, 0.1])))
            # Axes with the same label need the same length.
            terms = text.split("->")[0].split(",")
            shapes = [[s[t.index(c)] for c in t] for t, s in zip(terms, shapes)]
            char = str(rng.choice(list("bilqfdgFD")))
            kwargs = {"optimize": strategies[int(rng.integers(0, len(strategies)))]}
            if rng.random() < 0.4:
                kwargs["order"] = str(rng.choice(list("CFAK")))
            if rng.random() < 0.15 and char != "g":
                kwargs["dtype"] = np.dtype(str(rng.choice(list("ildD"))))
                if rng.random() < 0.7:
                    kwargs["casting"] = str(rng.choice(["safe", "same_kind", "unsafe"]))
            ops = [laid_out(rng, small(rng, char, s), str(rng.choice(LAYOUTS[:6]))) for s in shapes]
            result = None
            if rng.random() < 0.3:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        result = np.einsum(text, *ops, **kwargs)
                    except (ValueError, TypeError):
                        pass
            if result is not None:
                kwargs["out"] = laid_out(rng, np.zeros_like(result), str(rng.choice(LAYOUTS[:5])))
            g.case("einsum", quiet_einsum, text, *ops, mutates=[k for k in kwargs if k == "out"], **kwargs)
        shapes = shapes_for(rng, text)
        for char in "fd":
            ops = [elements(rng, char, s) for s in shapes]
            g.case("einsum~", quiet_einsum, text, *ops, optimize=str(rng.choice(["greedy", "optimal"])))
    for _ in range(500):
        text, shapes = random_equation(rng, most=100)
        char = str(rng.choice(list("bldfD")))
        ops = [small(rng, char, s) for s in shapes]
        g.case("einsum", quiet_einsum, text, *ops, optimize=strategies[int(rng.integers(0, len(strategies)))])
    # Shapes that need care.
    for text, shapes in [
        ("ijp,ipq,ikq->ijk", [(3, 1, 1), (3, 1, 3), (1, 3, 3)]),
        ("jhcabhijaci,dfijejgh->fgje", [(1, 1, 1, 1, 3, 1, 1, 1, 1, 1, 1), (3, 1, 3, 1, 1, 1, 1, 2)]),
        ("baegffahgc,hdggeff->dhg", [(2, 1, 4, 1, 1, 1, 1, 2, 1, 1), (1, 1, 1, 1, 4, 1, 1)]),
        ("cehgbaifff,fhhdegih->cdghbi", [(1,) * 10, (2, 1, 1, 2, 4, 1, 1, 1)]),
        ("gah,cdbcghefg->ef", [(2, 3, 1), (1, 3, 1, 1, 1, 2, 1, 4, 1)]),
        ("cacc,bcb->", [(1, 1, 1, 1), (1, 4, 1)]),
        ("ij,jk->ik", [(3, 0), (0, 2)]),
        ("ij,jk->ik", [(0, 3), (3, 2)]),
        ("ij,jk->ik", [(3, 1), (4, 2)]),
        ("ij,jk->ik", [(3, 4), (1, 2)]),
        ("ii,ij->j", [(1, 3), (3, 2)]),
    ]:
        for optimize in [True, "optimal"]:
            for order in "CFK":
                g.case("einsum", np.einsum, text, *(small(rng, "d", s) for s in shapes), optimize=optimize, order=order)
    a, b, c = (small(rng, "l", (3, 3)) for _ in range(3))
    for out in [a, b, np.zeros((3, 3), "d"), np.zeros((3, 3), "b"), np.zeros((3, 4), "l"), np.zeros((1, 3, 3), "l"), np.zeros((1, 3), "l")]:
        for text in ["ij,jk->ik", "ij,jk->ki", "ij,ij->ij"]:
            for kwargs in [{}, {"casting": "unsafe"}, {"casting": "safe"}, {"dtype": np.dtype("d")}]:
                g.case("einsum", np.einsum, text, a.copy(), b, out=out.copy(), optimize=True, mutates="out", **kwargs)
                g.case("einsum", np.einsum, text + "", a.copy(), b, out=out.copy(), mutates="out", **kwargs)
        g.case("einsum", np.einsum, "ij,jk,kl->il", a.copy(), b, c, out=out.copy(), optimize=True, mutates="out")
        g.case("einsum", np.einsum, "ij,ij,ij->ij", a.copy(), b, c, out=out.copy(), optimize=True, mutates="out")
    g.case("einsum", np.einsum, "ij,jk->ik", a, b, out=b.copy(), optimize=False, mutates="out")
    x = small(rng, "l", (4, 3))
    g.case("einsum", np.einsum, "ij,kj->ik", x, x, out=x, optimize=True, mutates="out")
    y = small(rng, "l", (3, 3))
    g.case("einsum", np.einsum, "ij,jk->ik", y, y, out=y, optimize=True, mutates="out")
    # Given paths.
    ops = [small(rng, "l", s) for s in [(2, 3), (3, 4), (4, 2), (2, 5)]]
    for path in itertools.chain(
        itertools.product(itertools.combinations(range(4), 2), itertools.combinations(range(3), 2), [(0, 1)]),
        [
            [(0, 1, 2, 3)], [(3, 0, 1, 2)], [(0, 1, 2), (0, 1)], [(0,), (0, 1, 2, 3)], [(1,), (0, 1), (0, 1, 2)],
            [(-1, 0), (0, 1), (0, 1)], [(2, 3), (0, 1)], [], [(0, 7), (0, 1), (0, 1)], [(0, 0), (0, 1), (0, 1)],
            [(0, 1), (0, 1), (0, 1), (0, 1)], [(0, 1), (0, 1), (0, 1), (0,)], [()], [(0, 1, 2, 3), ()], [(0, 1, 2, 3), (0, 1)],
            [(1, 0), (2, 1), (1, 0)],
        ],
    ):
        path = ["einsum_path", *path]
        g.case("einsum", np.einsum, "ij,jk,kl,lm->im", *ops, optimize=path)
        g.case("einsum_path", np.einsum_path, "ij,jk,kl,lm->im", *ops, optimize=path)
    for path in [["einsum_path"], ["einsum_path", (0,)], ["einsum_path", (0,), (0,)]]:
        g.case("einsum", np.einsum, "ij->j", ops[0], optimize=path)
        g.case("einsum", np.einsum, "ij->j", ops[0], optimize=path, out=np.ones(3, "l"), mutates="out")
        g.case("einsum_path", np.einsum_path, "ij->j", ops[0], optimize=path)
    g.save()


def gen_paths():
    g = Golden("core", "einsum_paths", duplicates="skip")
    rng = g.rng
    ones = lambda shape: np.broadcast_to(np.array(1, "b"), shape)
    call = lambda *args, **kwargs: g.case("einsum_path", np.einsum_path, *args, **kwargs)
    strategies = [True, False, None, "greedy", "optimal", "unknown", ("greedy", 0), ("optimal", 0), ("optimal", 30), ("greedy", 25.7), ("greedy", 1e30), ("optimal", -5)]
    chars = dict(zip("abcdefghij", [2, 3, 4, 5, 4, 3, 2, 6, 5, 4]))
    chars |= dict(zip("klmnopqrstuvwxyz", itertools.cycle([7, 3, 5, 2])))
    for text in equations():
        for sizes in [chars, {c: 20 for c in LETTERS}, None]:
            ops = [ones(s) for s in shapes_for(rng, text, sizes)]
            for optimize in strategies:
                call(text, *ops, optimize=optimize)
            call(text, *ops)
    # From the documentation.
    a = ones((2, 2))
    call("ij,jk,kl->il", a, ones((2, 5)), ones((5, 2)), optimize="greedy")
    i, c = ones((10, 10)), ones((10, 10, 10, 10))
    call("ea,fb,abcd,gc,hd->efgh", i, i, c, i, i, optimize="greedy")
    big = ones((64,)).reshape(1, 64)[:, :1]
    call("ijk,ilm,njm,nlk,abc->", *[ones((2, 4, 8))] * 5, optimize="optimal")
    for text in ["acdf,jbje,gihb,hfac,gfac,gifabc,hfac", "chd,bde,agbc,hiad,bdi,cgh,agdb", "a,ac,ab,ad,cd,bd,bc->"]:
        for sizes in [chars, {c: 20 for c in LETTERS}]:
            ops = [ones(s) for s in shapes_for(rng, text, sizes)]
            call(text, *ops)
            if len(ops) < 7 or sizes is chars:
                call(text, *ops, optimize="optimal")
    # Random ones.
    for _ in range(700):
        text, shapes = random_equation(rng, int(rng.integers(1, 6)), most=5000)
        call(text, *(ones(s) for s in shapes), optimize=["greedy", "optimal", True, ("greedy", 20)][int(rng.integers(0, 4))])
    # Large numbers of operations.
    huge = {c: 2**20 + 7 for c in LETTERS}
    for text in ["ab,bc,cd,de->ae", "ab,cd,ef->", "ab,cd,ef,gh,ij,kl,mn,op->a", "ab,bc,ca,ad->d"]:
        for optimize in ["greedy", "optimal"]:
            if len(text) < 20 or optimize == "greedy":
                call(text, *(ones(s) for s in shapes_for(rng, text, huge)), optimize=optimize)
    vast = ones((2**60,))
    call(",".join(LETTERS[:20]) + "->", *[vast] * 20)
    call(",".join(LETTERS[:18]) + "->", *[vast] * 18, optimize=False)
    # Lists.
    call(a, [0, 1], a, [1, 2], a, [2, 3])
    call(a, [0, 1], a, [1, 2], a, [2, 3], [3, 0], optimize="optimal")
    call(a, [Ellipsis, 1], a, [1, Ellipsis], [Ellipsis])
    call(a, [51, 26], a, [25, 26], [25])
    call(a, [-1, 0], a, [0, -52], [-1])
    call(ones((1,) * 27), list(range(27)))
    # Empty axes.
    call("ij,jk,kl->il", ones((2, 0)), ones((0, 3)), ones((3, 4)))
    call("ij,jk,kl->il", ones((2, 0)), ones((0, 3)), ones((3, 4)), optimize="optimal")
    g.save()


def gen_errors():
    g = Golden("core", "einsum_errors", duplicates="skip")
    rng = g.rng
    x = np.arange(6).reshape(2, 3)
    v, n = np.arange(3), np.array(4)
    cube = np.arange(27).reshape(3, 3, 3)
    texts = [
        "", ",", "i", "j->", "ij", "ijk", "...", "i...", "...i", "i...j", "...ijk", "ij->ij->", "ij-", "ij>", "ij-j", "ij->>j",
        "ij-->j", "->", "->i", "i.", "i..", ".i...", "......", "....", "i... ...", "j->..j", "j->.j...", "ij->...", "...->", "...->...",
        "...->i", "...j->j", "i%...", "...j$", "i->&", "ij->i&", "i j", " i j -> j i ", "ij ->", "i- >j", "i->ij", "ij->jij",
        "ij->ii", "ij->k", "ii", "ii->i", "ii->", "iij", "ij,", "ij,j", "ij,j,", ",ij", "ij,jk", "ij,ij", "i,ij->j", "i,j", "i,i->i,", "ij,,",
        "é", "ijé", "éé", "i\u20acj", "i\U0001f600", "0", "i1", "i_", "i\nj", "i\0j", "ij\0->j", "\0", "ij->\0", "I,i", "Aa->aA",
        "a...a->...a", "...,...->...", "...i,...i->...", "...i,i...->...", "..,i", "ij->j ", "ij->...ij", "ij->ij...", "i...->i", "i...->j",
        "iii", "iii->i", "iij->ji", "ijk->...", "i...i", "i...i->...i", "jii->ij",
    ]
    operands = [(), (n,), (v,), (x,), (cube,), (v, v), (x, v), (v, x), (x, x), (x, x.T), (n, x), (x, n), (cube, x), (v, n, x), (v, v, v)]
    for text in texts:
        for ops in operands:
            g.case("c_einsum", c_einsum, text, *ops)
            if not (ops == () and text in ("",)):
                g.case("einsum", np.einsum, text, *ops, optimize=True)
            g.case("einsum_path", np.einsum_path, text, *ops)
    for text in [b"ij->ji", b"ii", b"\xe9i", b"i\0j", b""]:
        g.case("c_einsum", c_einsum, text, x)
    # Axes of different lengths.
    for a, b in itertools.product([(0,), (1,), (2,), (3,), (2, 3), (3, 2), (1, 3), (0, 3), (3, 0), (1, 1), (3, 3)], repeat=2):
        for text in ["i,i", "i,i->i", "ij,ij->ij", "ij,jk", "ij,j->i", "ij,jk->ki", "...,...", "i...,i...->...", "ii,ij->ij"]:
            ops = np.ones(a), np.ones(b)
            g.case("c_einsum", c_einsum, text, *ops)
            g.case("einsum", np.einsum, text, *ops, optimize=True)
    for shape in [(2, 3), (3, 0), (1, 2), (3, 1)]:
        for text in ["ii", "ii->i", "ii->"]:
            g.case("c_einsum", c_einsum, text, np.ones(shape))
    g.case("c_einsum", c_einsum, "aabcb,abc", np.ones((3, 3, 4, 5, 6)), np.ones((3, 4, 5)))
    # Lists.
    lists = [
        [], [0], [0, 1], [1, 0], [0, 0], [0, 1, 2], [51, 0], [52, 0], [-1, 0], [-52, 1], [-53, 1], [2**31, 0], [2**40, 0], [-(2**40), 0],
        [Ellipsis], [Ellipsis, 0], [0, Ellipsis], [Ellipsis, Ellipsis], [Ellipsis, 0, Ellipsis], [Ellipsis] * 3, [26, 25],
    ]
    for a in lists:
        g.case("c_einsum", c_einsum, x, a)
        g.case("einsum_path", np.einsum_path, x, a)
        g.case("einsum", np.einsum, x, a, optimize=True)
        for b in lists:
            g.case("c_einsum", c_einsum, x, a, b)
            g.case("einsum_path", np.einsum_path, x, a, b)
            g.case("c_einsum", c_einsum, x, [0, 1], v, a, b)
            g.case("einsum", np.einsum, x, [0, 1], v, a, b, optimize=True)
    for k in [62, 63, 64, 65, 128, 252, 253, 254, 255, 256, 300]:
        g.case("c_einsum", c_einsum, x, [0] * k)
        g.case("c_einsum", c_einsum, x, [0] * k + [Ellipsis])
        g.case("c_einsum", c_einsum, x, [0] * k + [60])
        g.case("c_einsum", c_einsum, "a" * k, x)
        for m in [1, 2, 3, 4]:
            g.case("c_einsum", c_einsum, x, [0] * k, x, [1] * m, [Ellipsis])
            g.case("c_einsum", c_einsum, x, [0] * k, [1] * m)
    for k in [60, 61, 62, 63]:
        many = np.ones((1,) * k)
        g.case("c_einsum", c_einsum, "i" * k + "->i", many)
        g.case("c_einsum", c_einsum, "i" * k + "->i", many, out=np.zeros(1), mutates="out")
        g.case("c_einsum", c_einsum, "i" * k + ",i->i", many, np.ones(3))
        g.case("c_einsum", c_einsum, "...,ijkl", many, np.ones((1, 1, 2, 1)))
        g.case("c_einsum", c_einsum, "...,ijkl->...i", many, np.ones((1, 1, 2, 1)))
        g.case("c_einsum", c_einsum, "...,ijkl->...", many, np.ones((1, 1, 2, 1)))
        g.case("c_einsum", c_einsum, "...,ijkl->ijkl...", many, np.ones((1, 1, 2, 1)))
        for op, fn in [("c_einsum", c_einsum), ("einsum_path", np.einsum_path)]:
            g.case(op, fn, ",".join(["i"] * k) + "->i", *[np.arange(2.0)] * k)
            g.case(op, fn, ",".join(["i"] * k) + "->i", *[np.arange(2.0)] * (k + 1))
    for k in [63, 64, 70]:
        for op, fn in [("c_einsum", c_einsum), ("einsum_path", np.einsum_path)]:
            g.case(op, fn, "," * (k - 1), *[1] * k)
            g.case(op, fn, *[1, []] * k)
    # Letters are counted in 8 bits.
    wide = [np.ones((1,) * 64, "b")] * 5
    for k in [127, 128, 129, 255, 256, 257]:
        parts = ["i" * 64] * (k // 64) + (["i" * (k % 64)] if k % 64 else [])
        for out in ["", "->", "->i"]:
            g.case("c_einsum", c_einsum, ",".join(parts) + out, *(np.ones((1,) * len(p), "b") for p in parts))
    # Options.
    y = np.arange(6.0).reshape(2, 3)
    for casting in ["no", "equiv", "safe", "same_kind", "unsafe", "same_value"]:
        for text, ops in [("ij->i", (y,)), ("ij,ij->j", (y, y)), ("ij->ij", (y,)), ("->", (np.array(1.5),)), (",ij->", (np.array(2.5), y)), ("ij,j", (x, y[0]))]:
            for dtype in ["f", "d", ">d", "l", "D", "?"]:
                if dtype != ">d":
                    g.case("c_einsum", c_einsum, text, *ops, casting=casting, dtype=np.dtype(dtype))
                    if casting != "same_value":
                        g.case("einsum", np.einsum, text, *ops, casting=casting, dtype=np.dtype(dtype), optimize=True)
                result = np.asarray(c_einsum(text, *ops))
                out = np.zeros(result.shape, dtype)
                g.case("c_einsum", c_einsum, text, *ops, casting=casting, out=out, mutates="out")
                out = np.zeros(result.shape, "f")
                g.case("c_einsum", c_einsum, text, *ops, casting=casting, dtype=np.dtype("l"), out=out, mutates="out")
    outs = [np.zeros(()), np.zeros(1), np.zeros(2), np.zeros(3), np.zeros((2, 3)), np.zeros((3, 2)), np.zeros((1, 3)), np.zeros((2, 1)), np.zeros(0)]
    for out in outs:
        for text in ["ij", "ij->", "ij->j", "ij->ji", "...->...", "...j->..."]:
            g.case("c_einsum", c_einsum, text, y, out=out.copy(), mutates="out")
            locked = out.copy()
            locked.flags.writeable = False
            g.case("c_einsum", c_einsum, text, y, out=locked)
            g.case("einsum", np.einsum, text, y, out=out.copy(), optimize=True, mutates="out")
    # Dtypes without a loop.
    others = [
        np.array([["a", "b"]]), np.array([[b"a", b"b"]]), np.array([[b"ab", b"cd"]], "V2"), np.zeros((1, 2), [("x", "i4"), ("y", "f8")]),
    ]
    for a in others:
        for text in ["ij", "ji", "ii", "ij->", "ij->i", "ij->j"]:
            g.case("c_einsum", c_einsum, text, a)
        g.case("c_einsum", c_einsum, "ij,ij", a, a)
        g.case("c_einsum", c_einsum, "ij,ij", a, x[:1, :2])
        g.case("c_einsum", c_einsum, "ij->", a[:, :0])
        g.case("c_einsum", c_einsum, "ij->i", a, out=np.zeros(1), mutates="out")
        g.case("c_einsum", c_einsum, "ij->i", a, dtype=np.dtype("d"), casting="unsafe") if a.dtype.kind in "V" else None
    # Too large.
    big = np.broadcast_to(np.array(1, "b"), (2**40,))
    g.case("c_einsum", c_einsum, "i,j->", big, big)
    g.case("c_einsum", c_einsum, "i,j->ij", big, big)
    g.case("c_einsum", c_einsum, "i,j", big, big, dtype=np.dtype("d"))
    # Numbers and nested lists.
    for ops in [(3, 4), (2.5, 3), (1j, 2), (True, 2), (2**63, 1), ([1, 2], 3), ([[1, 2], [3, 4]], 2.0)]:
        g.case("c_einsum", c_einsum, "...,...", *ops)
        g.case("einsum", np.einsum, "...,...", *ops, optimize=True)
        g.case("c_einsum", c_einsum, "...,...->", *ops)
    g.case("c_einsum", c_einsum, "", 0)
    g.case("c_einsum", c_einsum, "->", 5)
    g.save()


# --- NumPy's tests ----------------------------------------------------------------------------


def gen_numpy_tests():
    from numpy._core.tests import test_einsum

    g = Golden("core", "einsum_numpy_tests", duplicates="skip")
    objects = Golden("core", "einsum_objects", duplicates="skip")
    real = {"einsum": np.einsum, "einsum_path": np.einsum_path}

    def plain(value):
        return [int(i) if isinstance(i, np.integer) else i for i in value]

    def recorder(name):
        def recorded(*args, **kwargs):
            args = list(args)
            if args and not isinstance(args[0], str):
                for i in range(1, len(args), 2):
                    if isinstance(args[i], (np.ndarray, list, range)):
                        args[i] = plain(args[i])
                if len(args) % 2:
                    args[-1] = plain(args[-1])
            arrays = [a for a in [*args, kwargs.get("out")] if isinstance(a, np.ndarray)]
            kwargs = {k: v for k, v in kwargs.items() if v is not None}
            if isinstance(kwargs.get("dtype"), (str, type)):
                kwargs["dtype"] = np.dtype(kwargs["dtype"])
            size = sum(a.nbytes for a in arrays if a.strides != (0,))
            if size < 20_000 and all(encodable(a) for a in arrays):
                # The arrays are used again afterwards, so the recorded call gets copies.
                memo = {}
                copies = [copy_of(a, memo) for a in args]
                named = {k: copy_of(v, memo) for k, v in kwargs.items()}
                has_objects = any(a.dtype == object for a in arrays) or kwargs.get("dtype") == object
                approximate = any(a.dtype.kind in "fc" for a in arrays) and kwargs.get("optimize")
                op = name + "~" if approximate and name == "einsum" else name
                target = objects if has_objects else g
                target.case(op, real[name], *copies, mutates=[k for k in named if k == "out"], **named)
            return real[name](*args, **kwargs)

        return recorded

    def encodable(a):
        if a.dtype != object:
            return True
        return all(type(x) in (int, float, bool, complex, str) for x in a.flat)

    def copy_of(a, memo):
        """A copy that shares memory with the copies of other arrays like the original."""
        if not isinstance(a, np.ndarray) or a.strides == (0,):
            return a
        root = a
        while isinstance(root.base, np.ndarray):
            root = root.base
        if id(root) not in memo:
            memo[id(root)] = root, root.copy(order="K")
        new = memo[id(root)][1]
        if new.strides != root.strides:
            return a.copy()
        address = lambda x: x.__array_interface__["data"][0]
        view = np.ndarray(a.shape, a.dtype, new, address(a) - address(root), a.strides) if root.flags.contiguous else a.copy(order="K")
        view.flags.writeable = a.flags.writeable
        return view

    np.einsum, np.einsum_path = recorder("einsum"), recorder("einsum_path")
    try:
        np.random.seed(20)
        suite = test_einsum.TestEinsum()
        for optimize in [True, False]:
            for fn in [np.einsum, np.einsum_path]:
                errors(fn, optimize)
        for name in dir(suite):
            if not name.startswith("test_") or name in SKIPPED or "sums" in name:
                continue
            method = getattr(suite, name)
            if name == "test_different_paths":
                for char in np.typecodes["AllFloat"] + np.typecodes["AllInteger"]:
                    method(char)
            else:
                method()
        for char in "blfgD":
            suite.check_einsum_sums(char)
        suite.check_einsum_sums("i", True)
        suite.check_einsum_sums("d", True)
        suite.check_einsum_sums("O")
        suite.check_einsum_sums("O", True)
        suite = test_einsum.TestEinsumPath()
        for name in dir(suite):
            if name.startswith("test_"):
                getattr(suite, name)()
        test_einsum.test_overlap()
        test_einsum.test_einsum_chunking_precision()
    finally:
        np.einsum, np.einsum_path = real["einsum"], real["einsum_path"]
    g.save()

    # Without an object there is `None`; and results of several types.
    rng = objects.rng
    call = lambda *args, **kwargs: objects.case("c_einsum", c_einsum, *args, mutates=["out"] if "out" in kwargs else (), **kwargs)
    mixed = np.array([[1, 2.5, 3j], [True, 2**70, -4]], object)
    texts = np.array(["a", "bc"], object)
    for text in ["ij", "ij->", "ij->i", "ij->j", "ij->ji"]:
        call(text, mixed)
        call(text, mixed, dtype=np.dtype("D"), casting="unsafe")
        call(text, mixed[:, :0])
    for text in ["ij,ij", "ij,ij->ij", "ij,ij->i", "ij,kj->ik", "ij,ij->j"]:
        call(text, mixed, mixed)
        call(text, mixed, np.arange(6).reshape(2, 3))
    call("i->", texts)
    call("i,i->i", texts, np.array([2, 3], object))
    call("i,i->", np.array([1, None], object), np.array([1, 1], object))
    call("ij,ij,ij->i", mixed, mixed, mixed)
    call("ij,ij,ij,ij->", mixed, mixed, mixed, mixed)
    call("ij->i", np.arange(6).reshape(2, 3), dtype=np.dtype("O"))
    call("ij->i", mixed, out=np.zeros(2, object))
    call("ij->j", np.arange(6.0).reshape(2, 3), out=np.zeros(3, object))
    call("ij->i", np.arange(6, dtype=object).reshape(2, 3), out=np.zeros(2), casting="unsafe")
    call("ij->i", np.arange(6, dtype=object).reshape(2, 3), out=np.zeros(2))
    ints = np.arange(9, dtype=object).reshape(3, 3)
    call("ij,jk->ik", ints, ints, out=ints)
    call("ij->j", ints, out=ints[0])
    objects.save()


# Tests that are recorded in another way, or use objects of their own classes.
SKIPPED = {
    "test_einsum_errors", "test_einsum_specific_errors", "test_einsum_object_errors", "test_object_loop",
}


def errors(fn, optimize):
    """The mistakes of `test_einsum_errors` and `test_einsum_specific_errors` that the core sees."""
    for args in [
        ("",), ("", 0, 0), (",", 0, [0], [0]), (",", [0]), ("i", 0), ("ij", [0, 0]), ("...i", 0), ("i...j", [0, 0]), ("i...", 0),
        ("ij...", [0, 0]), ("i..", [0, 0]), (".i...", [0, 0]), ("j->..j", [0, 0]), ("j->.j...", [0, 0]), ("i%...", [0, 0]),
        ("...j$", [0, 0]), ("i->&", [0, 0]), ("i->ij", [0, 0]), ("ij->jij", [[0, 0], [0, 0]]), ("ii", np.arange(6).reshape(2, 3)),
        ("ii->i", np.arange(6).reshape(2, 3)), ("aabcb,abc", np.ones((3, 3, 4, 5, 6)), np.ones((3, 4, 5))),
        ("i", np.arange(6).reshape(2, 3)),
    ]:
        try:
            fn(*args, optimize=optimize)
        except ValueError:
            pass


def gen_times():
    g = Golden("core", "einsum_times", duplicates="skip")
    call = lambda *args, **kwargs: g.case("c_einsum", c_einsum, *args, mutates=["out"] if "out" in kwargs else (), **kwargs)
    dates = np.array([["2020-01-01", "2021-02-03"]], "M8[D]")
    spans = np.array([[1, 2]], "m8[s]")
    for a in [dates, spans]:
        for text in ["ij", "ji", "ij->", "ij->i", "ij->j"]:
            call(text, a)
        call("ij->", a[:, :0])
        call("ij,ij", a, a)
        call("ij,ij", a, np.array([[1, 2]]))
        call("ij,ij", a, np.array([[1.5, 2]]))
        call("ij->i", a, dtype=np.dtype("l"), casting="unsafe")
        call("ij->i", a, dtype=np.dtype("l"))
        # With `out`, NumPy returns it and an error for time spans: a SystemError.
        if a is dates:
            call("ij->i", a, out=np.zeros(1, "l"), casting="unsafe")
            call("ij->i", a, out=np.zeros(1, a.dtype))
    call("ij,ij", dates, spans)
    g.save()


def object_calls():
    """Sums of objects that write formulas."""

    class Formula(str):
        def __mul__(self, other):
            return Formula(f"{str(self)}{str(other)}")

        def __add__(self, other):
            sums.append(f"{str(self)}+{str(other)}")
            return Formula(f"({str(self)}+{str(other)})")

        def __radd__(self, other):
            sums.append(f"{other}+{str(self)}")
            return Formula(f"({other}+{str(self)})")

    def letters(first, shape):
        a = np.empty(shape, object)
        a.ravel()[:] = [Formula(chr(ord(first) + i)) for i in range(a.size)]
        return a

    for text, *shapes in [
        ("i->", (3,)),
        ("ij->", (2, 3)),
        ("ij->i", (2, 3)),
        ("ij->j", (2, 3)),
        ("ii->", (3, 3)),
        ("i,i->", (3,), (3,)),
        ("i,i->i", (3,), (3,)),
        ("ij,jk->ik", (2, 3), (3, 2)),
        ("ij,kj->ki", (2, 3), (2, 3)),
        ("ij,j->i", (2, 2), (2,)),
        (",i->", (), (3,)),
        ("ij,ij->j", (2, 3), (2, 3)),
        ("i,i,i->", (2,), (2,), (2,)),
        ("ij,jk,k->i", (2, 2), (2, 2), (2,)),
        ("i,j,ij,i->j", (2,), (2,), (2, 2), (2,)),
    ]:
        sums = []
        ops = [letters(first, shape) for first, shape in zip("amsw", shapes)]
        result = np.asarray(c_einsum(text, *ops), object)
        yield {
            "subscripts": text,
            "shapes": shapes,
            "result": [str(x) for x in result.flat],
            "shape": result.shape,
            "sums": sums,
        }


if __name__ == "__main__":
    gen_sums()
    gen_layouts()
    gen_long()
    gen_steps()
    gen_paths()
    gen_errors()
    gen_times()
    gen_numpy_tests()
    write_records("core", "einsum_calls", object_calls())
