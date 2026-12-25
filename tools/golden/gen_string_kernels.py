"""Golden records for the string kernels (rustynumpy-core::strings)."""

import golden  # noqa: I001  (must come before numpy)

import random

import numpy as np
from numpy._core import umath as um

T = np.dtypes.StringDType()
MIN, MAX = -(2**63), 2**63 - 1
SIZE = 0x110000
rng = random.Random(20250917)


# --- classes and mappings of every character ----------------------------------


def runs(predicate):
    """Start and length of every run of characters for which `predicate` holds."""
    out, start = [], None
    for code in range(SIZE + 1):
        yes = code < SIZE and predicate(chr(code))
        if yes and start is None:
            start = code
        elif not yes and start is not None:
            out += [start, code - start]
            start = None
    return out


def unicode_records():
    for name in ["isalpha", "isalnum", "isdigit", "isdecimal", "isnumeric", "isspace", "islower",
                 "isupper"]:
        yield {"class": name, "runs": runs(lambda c: getattr(c, name)())}
    yield {"class": "istitle", "runs": runs(lambda c: c.istitle() and not c.isupper())}
    # Properties that only show in the context of other characters.
    yield {"class": "final sigma after A", "runs": runs(lambda c: f"A{c}Σ".lower()[-1] == "ς")}
    yield {"class": "final sigma alone", "runs": runs(lambda c: f"{c}Σ".lower()[-1] == "ς")}
    yield {"class": "final sigma before", "runs": runs(lambda c: f"AΣ{c}".lower()[1] == "ς")}
    yield {"class": "continues word", "runs": runs(lambda c: f"{c}A".title()[-1] == "a")}
    for name in ["upper", "lower", "title", "casefold", "swapcase", "capitalize"]:
        # Differences between keys compress better than the keys themselves.
        keys, values, previous = [], [], 0
        for code in range(SIZE):
            text = getattr(chr(code), name)()
            if text != chr(code):
                keys.append(code - previous)
                previous = code
                values.append([ord(c) - code for c in text])
        yield {"map": name, "keys": keys, "values": values}


# --- whole strings ------------------------------------------------------------

CASED = "aAzZßŉǅǆǄΣσςΆΐﬁİıſK𐐀𐐨ʰªⅠⓐ"
IGNORABLE = "'.:\u00ad\u0301\u0345\u200d^`"
OTHER = " 1-\u4e00\u2003²ƻ"


def case_records():
    methods = ["upper", "lower", "swapcase", "capitalize", "title", "casefold"]
    texts = [""] + ["".join(p) for n in (1, 2, 3) for p in _products("AaΣ. ", n)]
    texts += ["".join(rng.choice(rng.choice([CASED, CASED, IGNORABLE, OTHER, "Σ"]))
                      for _ in range(rng.randrange(1, 14))) for _ in range(1200)]
    texts += ["\ud800A\udfff", "A\ud800Σ"]
    for text in texts:
        yield {"text": [ord(c) for c in text], "istitle": text.istitle(),
               **{m: [ord(c) for c in getattr(text, m)()] for m in methods}}
    texts = [bytes([c]) for c in range(256)] + [bytes(range(256)), b""]
    texts += [bytes(rng.choice(b"aAzZ@[`{ '1\xe9\xc9\0") for _ in range(rng.randrange(14)))
              for _ in range(300)]
    for text in texts:
        yield {"bytes": golden.raw_bytes(text), "istitle": text.istitle(),
               **{m: golden.raw_bytes(getattr(text, m)()) for m in methods[:-1]}}


def _products(alphabet, n):
    if n == 0:
        yield ()
        return
    for head in alphabet:
        for tail in _products(alphabet, n - 1):
            yield (head, *tail)


# --- search in long texts, built from recipes that the test repeats -----------


class Lcg:
    def __init__(self, seed):
        self.state = seed

    def below(self, n):
        self.state = (self.state * 6364136223846793005 + 1442695040888963407) % 2**64
        return (self.state >> 33) % n


def recipe_text(seed, letters, period, n):
    """`n` small numbers; with a period, the text repeats but for rare exceptions.
    Period -1 gives the Fibonacci word and -2 the Thue-Morse word."""
    if period == -1:
        word, previous = b"\0", b"\1"
        while len(word) < n:
            word, previous = word + previous, word
        return word[:n]
    if period == -2:
        return bytes(i.bit_count() & 1 for i in range(n))
    r = Lcg(seed)
    if period == 0:
        return bytes(r.below(letters) for _ in range(n))
    unit = bytes(r.below(letters) for _ in range(period))
    text = bytearray((unit * (n // period + 1))[:n])
    for _ in range(n // 1500):
        at = r.below(n)
        text[at] = r.below(letters)
    return bytes(text)


def recipe_needle(text, at, m, change):
    """`m` characters of the endless repetition of the text; one may be different."""
    needle = bytearray((text[at:at + m] + text * (m // max(len(text), 1) + 1) + bytes(m))[:m])
    if change >= 0:
        needle[change] ^= 1
    return bytes(needle)


def search_records():
    shapes = []
    for n in list(range(0, 40)) + [63, 64, 65, 66, 97, 128, 200, 500]:
        for m in sorted({1, 2, 3, rng.randrange(1, 9), max(n // 2, 1), max(n - 1, 1), max(n, 1),
                         n + 1}):
            shapes.append((n, m))
    for n in [2499, 2500, 2501, 4097, 9000, 29999, 30000, 30001, 45000]:
        for m in [1, 2, 5, 6, 7, 40, 99, 100, 101, 254, 255, 256, 257, 300,
                  n // 12, n // 3 - 4, n // 3, n // 3 + 5, n // 2, n - 2100, n - 1, n]:
            if 0 < m <= n:
                shapes.append((n, m))
    for n, m in shapes:
        big = n > 1000
        for _ in range(3 if big else 5):
            letters = rng.choice([1, 2, 2, 2, 3, 4])
            period = rng.choice([0, 0, 1, 2, 3, 7, 60, 90, 130, 400, max(m // 2, 1), max(m - 1, 1)])
            at = rng.choice([0, rng.randrange(n + 1), max(n - m, 0)])
            change = rng.choice([-1, -1, 0, m - 1, m // 2, rng.randrange(m)])
            seed = rng.randrange(2**63)
            text = recipe_text(seed, letters, period, n)
            needle = recipe_needle(text, at, m, change)
            yield {"r": [seed, letters, period, n, at, m, change],
                   "e": [text.find(needle), text.rfind(needle), text.count(needle)]}
    # Words without simple periods, whose parts nearly repeat all the time.
    for n in [50, 2600, 10000, 31000]:
        for period in [-1, -2]:
            text = recipe_text(0, 2, period, n)
            for m in [2, 8, 34, 90, 144, 233, 300, n // 5, n // 3, n // 2]:
                if m > n:
                    continue
                for change in [-1, 0, m // 2, m - 1]:
                    at = rng.randrange(n - m + 1)
                    needle = recipe_needle(text, at, m, change)
                    yield {"r": [0, 2, period, n, at, m, change],
                           "e": [text.find(needle), text.rfind(needle), text.count(needle)]}


# --- numpy.strings ------------------------------------------------------------

ALPHABETS = {
    "S": [b"ab", b"ab", b"a\0b", b"aAbB ", b"\t\n a\x0b\x0c\r\x1c", b"aB1- +\xe9\xb2", bytes(range(256))],
    "U": ["ab", "ab", "a\0b", "aé", "aĀ\U00020061", "aéあ😀", "aAß \u2003", "\t\n a\x1c\x85\xa0\u3000", "aB1²½- +ǅ一Ⅻ٣"],
}
ALPHABETS["T"] = ALPHABETS["U"]
KINDS = ["S", "U", "T"]


def text_of(kind, alphabet, n):
    chars = [rng.choice(alphabet) for _ in range(n)]
    return bytes(chars) if kind == "S" else "".join(chars)


def length(small=7):
    return rng.choice([0, 1, 2, 3, rng.randrange(small), rng.randrange(small), rng.randrange(12),
                       rng.randrange(12), rng.randrange(20)])


def array(kind, texts, extra=0):
    if kind == "T":
        return np.array(texts, dtype=T)
    width = max([len(t) for t in texts] + [1]) + extra
    return np.array(texts, dtype=f"{kind}{width}")


def encode(texts):
    return [t.decode("latin-1") if isinstance(t, bytes) else t for t in texts]


def column(value):
    value = np.asarray(value)
    if value.dtype.kind in "SUT":
        return encode(value.tolist())
    return [int(v) for v in value.tolist()]


def record(op, kind, inputs, results, **more):
    """Fixed-width inputs are stored in fields of `width` characters."""
    out = {"op": op, "enc": kind, **more, "in": [], "width": []}
    for a in inputs:
        a = np.asarray(a)
        out["in"].append(column(a))
        out["width"].append(a.itemsize // (4 if kind == "U" else 1) if a.dtype.kind in "SU" else 0)
    out["out"] = [column(r) for r in (results if isinstance(results, tuple) else (results,))]
    return out


def pairs(kind, count, needle=4):
    """Texts and candidates for parts of them."""
    a, b = [], []
    for _ in range(count):
        alphabet = rng.choice(ALPHABETS[kind])
        a.append(text_of(kind, alphabet, length()))
        if rng.random() < 0.3 and a[-1]:
            i = rng.randrange(len(a[-1]))
            b.append(a[-1][i:i + rng.randrange(1, 6)])
        else:
            b.append(text_of(kind, alphabet, rng.randrange(needle)))
    return array(kind, a, rng.randrange(3)), array(kind, b, rng.randrange(3))


def bounds(count):
    pick = lambda: rng.choice([0, MAX, MIN, MIN + 1, MAX - 1] + list(range(-22, 23)))  # noqa: E731
    return (np.array([rng.choice([0, 0, pick()]) for _ in range(count)]),
            np.array([rng.choice([MAX, MAX, pick()]) for _ in range(count)]))


def find_records(kind):
    ops = {"find": np.strings.find, "rfind": np.strings.rfind, "count": np.strings.count,
           "startswith": np.strings.startswith, "endswith": np.strings.endswith}
    # Every combination of bounds for some small texts.
    edges = np.array([MIN, *range(-7, 8), MAX])
    e = "" if kind != "S" else b""
    small = [("abab", "ab"), ("abab", ""), ("", ""), ("", "a"), ("aéa😀é", "é"), ("aéa😀é", "a😀"),
             ("aaaaa", "aa"), ("a\0b\0", "\0"), ("abab", "ababa")]
    start, end = (x.ravel() for x in np.meshgrid(edges, edges))
    for a, b in small:
        if kind == "S":
            a, b = a.encode("latin-1", "replace"), b.encode("latin-1", "replace")
        a, b = array(kind, [a]), array(kind, [b])
        for name, f in ops.items():
            yield record(name, kind, [a, b, start, end], f(a, b, start, end))
    for _ in range(4):
        a, b = pairs(kind, 250)
        start, end = bounds(len(a))
        for name, f in ops.items():
            yield record(name, kind, [a, b, start, end], f(a, b, start, end))
    # Long enough for the vectorised single character search.
    texts = [text_of(kind, ALPHABETS[kind][0], n) + e.join([ALPHABETS[kind][0][:1]] * n)
             for n in range(14, 60)]
    a, b = array(kind, texts), array(kind, [ALPHABETS[kind][0][1:2]])
    zero, big = np.array([0]), np.array([MAX])
    for name, f in ops.items():
        yield record(name, kind, [a, b, zero, big], f(a, b))


def class_records(kind):
    texts = [text_of(kind, rng.choice(ALPHABETS[kind]), rng.randrange(6)) for _ in range(700)]
    texts += [bytes([c]) if kind == "S" else chr(c) for c in range(1, 256)]
    words = ["Ab Cd", "Ab cD", "A1B", "a1B", "ǅa", "aǅ", "ǅǅ", "Aa\u0301a", "AB C", "ab\0c", "\0", "a\0",
             "一", "1一", "१२", "²", "½", " \t", "\u2003\x1f"]
    texts += [w.encode("utf-8") if kind == "S" else w for w in words]
    a = array(kind, texts, 2)
    names = ["isalpha", "isdigit", "isspace", "isalnum", "islower", "isupper", "istitle", "str_len"]
    if kind != "S":
        names += ["isdecimal", "isnumeric"]
    results = tuple(getattr(np.strings, name)(a) for name in names)
    yield record("classes", kind, [a], results, names=names)


def compare_records(kind):
    for _ in range(3):
        texts = [text_of(kind, rng.choice(ALPHABETS[kind]), rng.randrange(5)) for _ in range(150)]
        near = [t if rng.random() < 0.3 else t[:-1] + text_of(kind, ALPHABETS[kind][4], 1) for t in texts]
        near += [t + (b" \0\t \0" if kind == "S" else " \0\t \0")[:rng.randrange(6)] for t in texts]
        a, b = array(kind, texts * 2, rng.randrange(3)), array(kind, near, rng.randrange(3))
        yield record("compare", kind, [a, b], (a == b, a < b, a >= b), rstrip=False)
        results = tuple(np.char.compare_chararrays(a, b, op, True) for op in ["==", "<", ">="])
        yield record("compare", kind, [a, b], results, rstrip=True)


def strip_records(kind):
    for side in ["lstrip", "rstrip", "strip"]:
        f = getattr(np.strings, side)
        a, b = pairs(kind, 500, 5)
        yield record(side, kind, [a], f(a))
        yield record(side, kind, [a, b], f(a, b))
        a, b = pairs(kind, 100, 40)
        yield record(side, kind, [a, b], f(a, b))


def replace_records(kind):
    for _ in range(4):
        a, old = pairs(kind, 300, 3)
        new, _ = pairs(kind, 300)
        count = np.array([rng.choice([-1, -1, MIN, MAX, 0, 1, 2, 3, 30]) for _ in range(300)])
        yield record("replace", kind, [a, old, new, count], np.strings.replace(a, old, new, count))


def tab_records(kind):
    alphabet = "\t\ta\r\n é" if kind != "S" else b"\t\ta\r\n \0"
    texts = [text_of(kind, alphabet, length()) for _ in range(300)]
    tabs = np.array([rng.choice([-3, 0, 1, 2, 3, 4, 7, 8, 8, 20]) for _ in texts])
    a = array(kind, texts, 1)
    results = (np.strings.expandtabs(a, tabs),)
    if kind != "T":
        results += (um._expandtabs_length(a, tabs),)
    yield record("expandtabs", kind, [a, tabs], results)


def pad_records(kind):
    a, _ = pairs(kind, 300)
    width = np.array([rng.choice([-1, MIN, 0, *range(1, 25)]) for _ in range(300)])
    fills = b" *\xff0" if kind == "S" else " *é0😀あ"
    fill = array(kind, [text_of(kind, fills, 1) for _ in range(300)])
    for side in ["center", "ljust", "rjust"]:
        yield record(side, kind, [a, width, fill], getattr(np.strings, side)(a, width, fill))
    signs = b"+-+-1a \xe9" if kind == "S" else "+-+-1a é−"
    texts = [text_of(kind, signs, rng.randrange(6)) for _ in range(300)]
    texts += [b"" if kind == "S" else ""]
    a = array(kind, texts, 1)
    width = np.append(width, 4)
    yield record("zfill", kind, [a, width], np.strings.zfill(a, width))


def partition_records(kind):
    for name in ["partition", "rpartition"]:
        a, b = pairs(kind, 500)
        keep = np.strings.str_len(b) > 0
        a, b = a[keep], b[keep]
        yield record(name, kind, [a, b], getattr(np.strings, name)(a, b))


def slice_records(kind):
    def some():
        return rng.choice([MIN, MAX, MIN + 1, *range(-9, 10), *range(-9, 10)])

    n = 700
    a, _ = pairs(kind, n)
    start = np.array([some() for _ in range(n)])
    stop = np.array([some() for _ in range(n)])
    step = np.array([rng.choice([1, 1, 2, 3, -1, -1, -2, -3, MAX, MIN, MIN + 1]) for _ in range(n)])
    yield record("slice", kind, [a, start, stop, step], np.strings.slice(a, start, stop, step))


def join_records(kind):
    a, b = pairs(kind, 300, 6)
    yield record("add", kind, [a, b], np.strings.add(a, b))
    reps = np.array([rng.choice([-1, MIN, 0, 1, 2, 3, 7]) for _ in range(300)])
    yield record("multiply", kind, [a, reps], np.strings.multiply(a, reps))
    if kind != "T":
        # A destination of 7 characters cuts the product off.
        reps[::9] = 2**40
        out = np.empty(300, f"{kind}7")
        yield record("multiply", kind, [a, reps], um.multiply(a, reps, out=out), cut=7)


def long_records(kind):
    """Texts of some hundred characters, which take other paths than short ones."""
    n = 40
    texts = [text_of(kind, rng.choice(ALPHABETS[kind]), rng.randrange(100, 400)) for _ in range(n)]
    a = array(kind, texts)
    b = array(kind, [t[i:i + rng.randrange(1, 9)] for t in texts for i in [rng.randrange(90)]])
    start, end = (np.array([rng.randrange(-450, 450) for _ in range(n)]) for _ in range(2))
    step = np.array([rng.choice([1, 2, 7, 150, -1, -3, -150]) for _ in range(n)])
    start[::3], end[::3] = np.where(step > 0, 0, MAX)[::3], np.where(step > 0, MAX, MIN)[::3]
    yield record("slice", kind, [a, start, end, step], np.strings.slice(a, start, end, step))
    for name in ["find", "rfind", "count", "startswith", "endswith"]:
        yield record(name, kind, [a, b, start, end], getattr(np.strings, name)(a, b, start, end))
    count = np.array([rng.choice([-1, 1, 5]) for _ in range(n)])
    new = b[::-1]
    yield record("replace", kind, [a, b, new, count], np.strings.replace(a, b, new, count))
    yield record("strip", kind, [a, b], np.strings.strip(a, b))


def code_records():
    """UTF-32 units that are not characters: arrays can hold them, `str` can not."""
    codes = [0, 0, 32, 97, 97, 65, 0xd800, 0xdfff, 0x110000, 0x110041, 0x10ffff, 2**31, 2**32 - 1]
    n = 200

    def some(width):
        rows = [[rng.choice(codes) if i < used else 0 for i in range(width)]
                for used in (rng.randrange(width + 1) for _ in range(n))]
        return rows, np.array(rows, dtype="u4").view(f"U{width}").ravel()

    (a, x), (b, y) = some(6), some(2)
    f = np.strings
    names = ["isalpha", "isdigit", "isspace", "isalnum", "islower", "isupper", "istitle",
             "isdecimal", "isnumeric", "str_len"]
    out = {name: getattr(f, name)(x) for name in names}
    out |= {"find": f.find(x, y), "rfind": f.rfind(x, y), "count": f.count(x, y),
            "equal": x == y, "less": x < y}
    yield {"op": "codes", "a": a, "b": b, **{k: [int(e) for e in v] for k, v in out.items()},
           "strip": f.strip(x, y).view("u4").reshape(n, 6).tolist(),
           "add": f.add(x, y).view("u4").reshape(n, 8).tolist()}


def adjust_records():
    """`slice.indices` for every small case, and extreme values."""
    edges = [MIN, MIN + 1, *range(-6, 7), MAX]
    rows = []
    for n in [0, 1, 2, 5]:
        for start in edges:
            for stop in edges:
                for step in [1, 2, 3, 7, MAX, -1, -2, -3, -MAX]:
                    rows.append([n, start, stop, step, *slice(start, stop, step).indices(n)[:2],
                                 len(range(n)[start:stop:step])])
    yield {"op": "indices", "rows": rows}


def utf8_records():
    """Which bytes are UTF-8 according to NumPy, and which characters it can encode."""
    texts = [b"", b"\0\0", b"a\0b\0", "aé€😀".encode(), "aé€😀".encode()[:-1], b"\xc0\x80",
             b"\xed\xa0\x80", b"\xed\x9f\xbf", b"\xf4\x8f\xbf\xbf", b"\xf4\x90\x80\x80",
             b"\xe0\x9f\xbf", b"\xe0\xa0\x80", b"\xf0\x8f\xbf\xbf", b"\xf0\x90\x80\x80",
             b"\xf5\x80\x80\x80", b"\xff", b"\x80", b"\xe9\x80\x80\0\0", b"\xe9\x80\0\0"]
    leads = [0x41, 0x7f, 0x80, 0xbf, 0xc1, 0xc2, 0xdf, 0xe0, 0xe1, 0xed, 0xef, 0xf0, 0xf3, 0xf4]
    tails = [0x7f, 0x80, 0x8f, 0x90, 0x9f, 0xa0, 0xbf, 0xc0]
    texts += [bytes([a, b]) for a in leads for b in tails]
    texts += [bytes([a, b, rng.choice(tails), rng.choice(tails)]) for a in leads for b in tails]
    texts += [bytes([a, b, 0x80, 0xbf]) for a in leads for b in tails]
    sizes = []
    for text in texts:
        try:
            result = np.array([text], dtype=f"S{len(text) + 2}").astype(T)[0]
            sizes.append([len(result.encode()), len(result)])
        except TypeError:
            sizes.append(None)
    yield {"op": "valid", "in": encode(texts), "out": sizes}
    codes = [0, 0x41, 0x7f, 0x80, 0x7ff, 0x800, 0xd7ff, 0xd800, 0xdfff, 0xe000, 0xffff, 0x10000,
             0x10ffff, 0x110000, 0xffffffff]
    texts = [[c] for c in codes] + [[rng.choice(codes) for _ in range(3)] for _ in range(60)]
    texts += [[0x41, 0, 0x7ff, 0, 0], []]
    sizes = []
    for text in texts:
        padded = np.array(text + [0], dtype="u4").view(f"U{len(text) + 1}")
        try:
            result = padded.astype(T)[0]
            sizes.append([len(result), len(result.encode())])
        except TypeError:
            sizes.append(None)
    yield {"op": "encodable", "in": texts, "out": sizes}


def error_records():
    def attempt(name, f):
        try:
            f()
        except Exception as e:
            return {"op": "error", "name": name, "type": type(e).__name__, "message": str(e)}
        raise AssertionError(name)

    ab = np.array(["ab"])
    yield attempt("index", lambda: np.strings.index(ab, "c"))
    yield attempt("rindex", lambda: np.strings.rindex(ab, "c"))
    yield attempt("partition", lambda: np.strings.partition(ab, ""))
    yield attempt("slice", lambda: um._slice(ab, 0, 1, 0))
    yield attempt("expandtabs", lambda: np.strings.expandtabs(np.array(["\t"]), 2**31))
    yield attempt("expandtabs wrap", lambda: np.strings.expandtabs(np.array(["a\t\t"]), MAX))
    yield attempt("multiply fixed", lambda: um.multiply(ab, 2**62, out=np.empty(1, "U5")))
    yield attempt("multiply variable", lambda: np.strings.multiply(ab.astype(T), 2**62))
    dt = np.dtypes
    signature = (dt.BytesDType, dt.Int64DType, dt.StrDType, dt.BytesDType)
    yield attempt("fill", lambda: um._center(np.array([b"a"]), 5, np.array("é"),
                                             out=np.empty(1, "S9"), signature=signature))


def ops_records():
    for kind in KINDS:
        for f in [find_records, class_records, strip_records, replace_records, tab_records,
                  pad_records, partition_records, slice_records, join_records]:
            yield from f(kind)
        if kind != "T":
            yield from compare_records(kind)
    yield from adjust_records()
    yield from utf8_records()
    yield from error_records()
    for kind in KINDS:
        yield from long_records(kind)
    yield from code_records()


golden.write_records("core", "string_unicode", unicode_records())
golden.write_records("core", "string_case", case_records())
golden.write_records("core", "string_search", search_records())
golden.write_records("core", "string_ops", ops_records())
