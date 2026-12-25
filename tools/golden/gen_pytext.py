"""Golden records for crates/core/src/pytext.rs; the expected values come from Python 3.13.

A result is a string, a list of code points if it contains surrogates, or
{"e": "ErrorType: message"}. "crc" lists hold the CRC-32 of many results, joined by newlines.
"""

import ctypes
import itertools
import math
import random
import sys
import zlib
from fractions import Fraction

import golden
import numpy as np

if sys.version_info[:2] != (3, 13):
    raise SystemExit("run this with Python 3.13")

rng = random.Random(71)
INF, NAN = math.inf, math.nan


def attempt(f, *args):
    try:
        return f(*args)
    except Exception as e:
        return e


def show(r):
    return f"{type(r).__name__}: {r}" if isinstance(r, Exception) else r


def encode(r):
    if isinstance(r, Exception):
        return {"e": show(r)}
    return text(r)


def text(s):
    return [ord(c) for c in s] if any(0xD800 <= ord(c) < 0xE000 for c in s) else s


def crc(results):
    joined = "\n".join(map(show, results))
    return zlib.crc32(joined.encode("utf-8", "surrogatepass"))


def value(v):
    """A FormatArg."""
    match v:
        case bool():
            return {"bool": v}
        case int():
            return {"int": hex(v)}
        case float():
            return {"float": golden.raw([v])}
        case complex():
            return {"complex": golden.raw([v])}
        case str():
            return {"str": [ord(c) for c in v]}
        case bytes():
            return {"bytes": golden.raw_bytes(v)}


INTS = [0, 1, -1, 7, 12, -123, 999, 1000, 1234, -98765, 1234567, 2**63, -12345678901234567890, 10**30,
        65, 0x1F600, 0x10FFFF, 0x110000, 0xD800, 2**53 + 1, 2**64 - 2**10, 10**400]
FLOATS = [0.0, -0.0, 1.0, -1.0, 0.5, 1.5, 2.5, 0.25, 0.1, -1 / 3, 2 / 3, 9.5, 9.96, 99.99, 0.00012345, 1e-5,
          123456789.0, 1234567.891, -9999999.5, 1e15, 1e16, 1e17, 1e22, 1.5e300, 5e-324, 2.2250738585072014e-308,
          sys.float_info.max, INF, -INF, NAN, 0.045, 0.99995, -0.0004, 1e100]
COMPLEXES = [0j, complex(-0.0, 0.0), complex(0.0, -0.0), complex(-0.0, -0.0), 1 + 2j, -1.5 - 2.25j, 3j, -3j,
             complex(INF, NAN), complex(NAN, -INF), complex(0.0, INF), complex(0.0, NAN), 1e16 + 1e-5j, 1234567.125 - 0.001j]
STRS = ["", "a", "abc", "h\xe9llo", "\ud800x", "\U0001F600", "it's", 'both " and \'', "a longer text\n", "\u200b\x7f"]
BYTES = [b"", b"abc", b"it's\x00\xff"]
VALUES = [*INTS, *FLOATS, *COMPLEXES, True, False, *STRS, *BYTES, 10**4300 - 1, -(10**4300 - 1), 10**4300]


def specs():
    aligns = ["", "", "", "<", ">", "^", "=", "*<", "*>", "*^", "*=", "0=", "0<", "\xe9^", "\u4e2d=", "<<", "-^", "\U0001F600>"]
    types = "bcdeEfFgGnosxX%"
    seen = {"", " ", "z", "#", "0", "00", "01", "-05", "+", ",", "_", ",_", "_,", ",,", "__", ".", ".5", "5.", "10.s", "5.3.2", "abc",
            "10 ", "{}", "\t", "d ", "\xe9", "\x7f", "\x01", "!", "~", "_\xe9", ",\x01", "_n", ",n", ",b", "_b", "_s", ",s", "_c", ",c",
            "=s", "=", "0s", "010", "010s", "^010s", "<010", "z.0f", "zd", "zs", "#s", " s", "+s", "#c", "+c", "5c", "=5c", "05c",
            "\u0661\u0660.\u0662f", "9223372036854775807", "9223372036854775808", ".9223372036854775808f", ".2147483648f", ".2147483648",
            ".2147483648d", ".2147483648s", "99999999999999999999", "=\u0663", "d5", "5d5", "\u0664", "<\u0664d", "a\U0001F600"}
    # Every combination of a small grid, then random picks from a large one.
    for flags, width, group, prec, kind in itertools.product(
        ("", "+", " ", "#", "0", "+#0"), ("", "3", "12"), ("", ",", "_"), ("", ".0", ".3"), ["", *types]
    ):
        if rng.random() < 0.35:
            zero = "0" if "0" in flags else ""
            seen.add(flags.replace("0", "") + zero + width + group + prec + kind)
    while len(seen) < 4600:
        seen.add(rng.choice(aligns) + rng.choice(["", "", "", "+", "-", " "]) + rng.choice(["", "", "", "z"])
                 + rng.choice(["", "", "", "#"]) + rng.choice(["", "", "0"])
                 + rng.choice(["", "", "1", "2", "5", "6", "7", "8", "9", "10", "11", "13", "20", "33"])
                 + rng.choice(["", "", ",", "_"]) + rng.choice(["", "", "", ".0", ".1", ".2", ".5", ".10", ".17", ".30"])
                 + rng.choice(["", "", *types, *types, "y"]))
    return sorted(seen)


def format_records():
    yield {"values": [value(v) for v in VALUES]}
    for spec in specs():
        results = [attempt(format, v, spec) for v in VALUES]
        # One result in clear text, preferably not an error, and a checksum of all.
        fine = [i for i, r in enumerate(results) if not isinstance(r, Exception)]
        i = rng.choice(fine if fine and rng.random() < 0.9 else range(len(VALUES)))
        clear = encode(results[i])
        if isinstance(clear, str) and len(clear) > 100:
            clear = None
        yield {"s": spec, "i": i, "r": clear, "crc": crc(results)}
    # Precisions beyond every buffer.
    for spec in (".400f", ".1100f", ".800e", ".3000g", "#.900g", ",.400f", "020000.17000f", ".1100%"):
        yield {"s": spec, "i": 0, "r": None, "crc": crc([attempt(format, v, spec) for v in VALUES])}


def percent_formats():
    kinds = "diuoxXeEfFgGcrsa"
    fixed = ["", "%", "%%", "100%%", "%5%", "%5", "%-", "%.", "%.5", "%y", "%\xe9", "%\x01", "%\x7f", "%~", "%\U0001F600", "%5.3y", "abc %d def",
             "%d%%", "\xe9%s\U0001F600", "%(a)s", "%(a", "%ld", "%hd", "%Ld", "%lld", "%l", "%5l%", "%.-3f", "%.3-f", "% +d", "%+ d", "%-05d",
             "%0-5d", "%+-08.3f|", "%.99999999999d", "%99999999999999999999d", "%.2147483648f", "%9223372036854775807d", "%z", "%n", "%b",
             "%,d", "%_d", "%'d", "%.f", "%.e", "%#.0f", "%#.0e", "%#g", "%#o", "%#x", "%#X", "%#010x", "%-#10x", "%+#010x", "%#10.5x", "%#.5o",
             "%.400f", "%.1100f", "%.0f", "%5c", "%-5c", "%05c", "%.0c", "%+c", "%05s", "%.2s", "%.2r", "%.2a", "%+s", "%#s", "% s", "a%nb", "%\ud800"]
    seen = dict.fromkeys(fixed)
    while len(seen) < 2600:
        flags = "".join(rng.sample("-+ #0", rng.choice([0, 0, 1, 1, 2, 3])))
        seen["%" + flags + rng.choice(["", "", "1", "3", "7", "12", "20"])
             + rng.choice(["", "", "", ".", ".0", ".1", ".3", ".6", ".10", ".17", ".25"]) + rng.choice(["", "", "", "", "l", "h", "L"])
             + rng.choice(kinds)] = None
    return list(seen)


def percent_records():
    yield {"values": [value(v) for v in VALUES]}
    for fmt in percent_formats():
        results = [attempt(lambda v=v: fmt % (v,)) for v in VALUES]
        fine = [i for i, r in enumerate(results) if not isinstance(r, Exception)]
        i = rng.choice(fine if fine and rng.random() < 0.9 else range(len(VALUES)))
        clear = encode(results[i])
        if isinstance(clear, str) and len(clear) > 100:
            clear = None
        yield {"f": text(fmt), "a": [i], "r": clear, "crc": crc(results)}
    # Several conversions, `*`, and wrong numbers of arguments.
    small = [i for i, v in enumerate(VALUES) if not isinstance(v, int) or abs(v) < 2000]
    ints = [i for i, v in enumerate(VALUES) if isinstance(v, int) and abs(v) < 100]
    big = [VALUES.index(v) for v in (2**63, -12345678901234567890, 10**30, 2**53 + 1)]
    for _ in range(1500):
        fmt, args = "", []
        for _ in range(rng.choice([1, 1, 2, 3])):
            fmt += rng.choice(["", "", "x", ", ", "%%"]) + "%" + rng.choice(["", "", "-", "0", "+", "#"])
            if rng.random() < 0.4:
                fmt += "*"
                args.append(rng.choice(ints if rng.random() < 0.9 else small + big))
            if rng.random() < 0.3:
                fmt += ".*"
                args.append(rng.choice(ints if rng.random() < 0.9 else small + big))
            fmt += rng.choice("dxeEfgGcrsa")
            args.append(rng.choice(small))
        if rng.random() < 0.05:
            fmt += rng.choice(["%*%", "%5%", "%-l%"])
        if rng.random() < 0.1:
            args.append(0)
        if rng.random() < 0.1:
            args.pop()
        yield {"f": fmt, "a": args, "r": encode(attempt(lambda: fmt % tuple(VALUES[i] for i in args)))}


def lcg(n, state=20260):
    for _ in range(n):
        state = (state * 6364136223846793005 + 1442695040888963407) % 2**64
        yield state


def repr_records():
    # Random bit patterns, implied by the generator.
    xs = np.array(list(lcg(50000)), dtype=np.uint64).view(np.float64).tolist()
    yield {"random": 500, "crc": [crc(map(repr, xs[i : i + 500])) for i in range(0, len(xs), 500)]}
    xs = [math.ldexp(1, e) for e in range(-1074, 1024)]
    xs += [math.nextafter(x, d) for x in xs for d in (0, INF)]
    with np.errstate(all="ignore"):
        xs += [float(f"{d}e{e}") for e in range(-324, 309) for d in ("1", "5", "9.5", "2.5")]
    xs += [rng.randint(0, 10 ** rng.randint(3, 24)) * 5.0 for _ in range(4000)]
    xs += [rng.randint(-(10**6), 10**6) / 10 ** rng.randint(0, 9) for _ in range(4000)]
    xs += [float(rng.getrandbits(rng.randint(1, 52))) * 5e-324 for _ in range(400)]
    yield {"x": golden.raw(xs), "block": 200, "crc": [crc(map(repr, xs[i : i + 200])) for i in range(0, len(xs), 200)]}
    yield {"x": golden.raw(FLOATS), "r": list(map(repr, FLOATS))}
    parts = [0.0, -0.0, 1.0, -1.0, 0.1, 1e16, -1e-5, INF, -INF, NAN, -NAN]
    zs = [complex(a, b) for a in parts for b in parts]
    yield {"z": golden.raw(zs), "r": list(map(repr, zs))}

    alphabet = "ab '\"\\\t\n\r\x00\x07\x1b\x7f\x80\xa0\xad\xe9\u0378\u200b\u2028\u4e2d\ud800\udfff\ufeff\uffff\U0001F600\U0010FFFF\U000E0001"
    for n in range(300):
        s = "".join(rng.choices(alphabet, k=rng.randint(0, 6))) if n else ""
        yield {"s": [ord(c) for c in s], "r": repr(s)}
    for b in [b"", b"'", b'"', b"'\"", *(bytes([i]) for i in range(256)), *(rng.randbytes(9) for _ in range(20))]:
        yield {"b": golden.raw_bytes(b), "r": repr(b)}

    # Character classes: printable, white space and decimal digits as int() and float() see them.
    def kind(c):
        ch = chr(c)
        digit = attempt(int, ch)
        space = not isinstance(attempt(float, ch + "1"), Exception) and not ch.isdecimal() and ch not in "+-."
        return ("p" if ch.isprintable() else "n") + ("s" if space else "") + (str(digit) if isinstance(digit, int) else "")

    yield {"classes": [zlib.crc32("".join(map(kind, range(i, i + 1024))).encode()) for i in range(0, 0x110000, 1024)]}


def double_to_string_records():
    fn = ctypes.pythonapi.PyOS_double_to_string
    fn.restype = ctypes.c_void_p
    fn.argtypes = [ctypes.c_double, ctypes.c_char, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    free = ctypes.pythonapi.PyMem_Free
    free.argtypes = [ctypes.c_void_p]

    def call(v, code, precision, flags):
        p = fn(v, code.encode(), precision, flags, None)
        s = ctypes.string_at(p).decode()
        free(p)
        return s

    xs = [*FLOATS, *(rng.uniform(-10, 10) * 10.0 ** rng.randint(-8, 20) for _ in range(20)),
          *(rng.randint(-9999, 9999) / 1000 for _ in range(20))]
    yield {"x": golden.raw(xs)}
    for code, precision, flags in itertools.product("eEfFgG", (0, 1, 2, 6, 15, 17, 40), range(16)):
        yield {"code": code, "precision": precision, "flags": flags, "crc": crc(call(x, code, precision, flags) for x in xs)}


def number_text():
    digits = lambda n: "".join(rng.choices("0123456789", k=rng.randint(0, n)))
    s = rng.choice(["", "", "-", "+"])
    if rng.random() < 0.08:
        s += rng.choice(["inf", "nan", "INF", "Infinity", "NaN", "infin", "nan(12)", "nan(ab_", "iNfInItY"])
    else:
        s += digits(rng.choice([1, 3, 25])) + rng.choice(["", "", ".", ".", "_"]) + digits(rng.choice([1, 3, 25]))
        if rng.random() < 0.4:
            s += rng.choice("eE") + rng.choice(["", "-", "+"]) + digits(3)
    return s


def mutate(s):
    alphabet = "0123456789+-.eE_ \t\n\v\x1c\x00infatyjJ()xobXOB\u0661\uff15\U0001D7D8\u3000\x85\xe9\u2212az\ud800"
    s = list(s)
    for _ in range(rng.choice([0, 0, 1, 1, 2])):
        i = rng.randint(0, len(s))
        s[i : i + rng.randint(0, 1)] = rng.choice(alphabet)
    s = "".join(s)
    if rng.random() < 0.2:
        s = rng.choice([" ", "\t\n", "\u3000", "\x0b\x0c"]) + s + rng.choice(["", " ", "\r\n", "\u2003"])
    return s


def hard_decimals():
    """Text exactly half way between two floats, a little above and below, and extreme lengths."""
    out = []
    for _ in range(250):
        x = abs(np.array([rng.getrandbits(64)], dtype=np.uint64).view(np.float64)[0].item())
        if rng.random() < 0.5:
            x = rng.random() * 10.0 ** rng.randint(-20, 25)
        if not math.isfinite(x) or x == sys.float_info.max:
            continue
        middle = (Fraction(x) + Fraction(math.nextafter(x, INF))) / 2
        exponent = middle.denominator.bit_length() - 1
        digits = str(middle.numerator * 5**exponent)
        out += [f"{digits}e-{exponent}", f"{digits}0000001e-{exponent + 7}", f"{int(digits) - 1}e-{exponent}"]
    zeros = "0" * 70000
    out += [f"0.{zeros}1e70001", f"1{zeros}e-70000", f"0.{zeros}123e70000", f"-{zeros}5", f"1{zeros}", "1e99999999999999999999",
            "1e-99999999999999999999", "0e99999999999999999999", "1.7976931348623157e308", "1.7976931348623158e308", "1.7976931348623159e308",
            "2.4703282292062327e-324", "2.4703282292062328e-324", "4.9406564584124654e-324", "9007199254740993", "9007199254740992.5",
            "0." + "1" * 900, "9" * 900, "9" * 900 + "e-900", "." + "0" * 390 + "1e391"]
    return out


def outcome(rs, dtype):
    """Raw numbers and the positions of failures."""
    zero = np.zeros(1, dtype)[0]
    ok = [zero if isinstance(r, Exception) else r for r in rs]
    return {"r": golden.raw(ok, dtype), "bad": [i for i, r in enumerate(rs) if isinstance(r, Exception)]}


def errors(name, f, texts, write):
    results = [attempt(f, s) for s in texts]
    return {"errors": name, "s": list(map(write, texts)), "e": [show(r) if isinstance(r, Exception) else None for r in results]}


def parse_records():
    edge = ["", " ", "+", "-", ".", "-.", "e", "e5", ".e5", "1e", "1e+", "1.", ".5", "+.5e-3", "1_000", "1__0", "_1", "1_", "1_.5", "1._5", "1e_5",
            "1_0e1_0", "1 2", "- 1", "0x10", "1,5", "infinity", "+inf", "-nan", "infx", "in", "nan1", "1\x00", "\x001", "\x1c1", "1\x1f", "\u0661\u0662.\u0663",
            "\u30001\u3000", "1\xe9", "\ud800", "inf_", "i_nf", "1e5_", "\x7f1", "\x851", "1d5", "1.0f", "\u22121", "\xb2", "\u2460"]
    texts = edge + [mutate(number_text()) for _ in range(2500)] + hard_decimals()
    results = [attempt(float, s) for s in texts]
    yield {"float": [text(s) for s in texts], **outcome(results, "f8")}
    yield errors("float", float, edge + ["it's bad"], text)

    raws = [s.encode("utf-8", "surrogatepass") for s in texts]
    yield {"float_bytes": [golden.raw_bytes(b) for b in raws if len(b) < 500], **outcome([attempt(float, b) for b in raws if len(b) < 500], "f8")}
    yield errors("float_bytes", float, [b"", b"abc", b"1 2\xff", b"1\x00", b" 1 "], golden.raw_bytes)

    # NumPyOS_ascii_strtod is not exported: its few lines around PyOS_string_to_double are repeated here.
    inner = ctypes.pythonapi.PyOS_string_to_double
    inner.restype = ctypes.c_double
    inner.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]

    def strtod(b):
        b = b.split(b"\0")[0]
        start = len(b) - len(b.lstrip(b" \f\n\r\t\v"))
        s = b[start:]
        p = s[1:] if s[:1] in (b"+", b"-") else s
        if p[:3].lower() == b"nan":
            n = 3
            if p[n : n + 1] == b"(":
                n += 1
                while p[n : n + 1].isalnum() or p[n : n + 1] == b"_":
                    n += 1
                n += p[n : n + 1] == b")"
            return NAN, start + len(s) - len(p) + n
        if p[:3].lower() == b"inf":
            n = 8 if p[:8].lower() == b"infinity" else 3
            return (-INF if s[:1] == b"-" else INF), start + len(s) - len(p) + n
        buffer = ctypes.create_string_buffer(s)
        begin = ctypes.addressof(buffer)
        end = ctypes.c_void_p(begin)
        try:
            v = inner(ctypes.cast(buffer, ctypes.c_char_p), ctypes.byref(end), None)
        except ValueError:
            v, end.value = -1.0, begin
        return v, start + end.value - begin

    tails = ["", " 5", ",1", "abc", "e", "e+", ".", "(", "(a1_)x", "(a b)", "inity", "\x00", "_1"]
    raws = [(rng.choice(["", " ", "\t\v "]) + number_text() + rng.choice(tails)).encode() for _ in range(2500)]
    raws += [s.encode("utf-8", "surrogatepass") for s in edge + ["nan(", "nan()", "-NaN(x)y", "+iNf", "-infinit", "infinity1", " \x0b", "1e400", "-1e400", "1e-400"]]
    pairs = [strtod(b) for b in raws]
    yield {"strtod": [golden.raw_bytes(b) for b in raws], "r": golden.raw([v for v, _ in pairs], "f8"), "n": [n for _, n in pairs]}

    # complex
    texts = ["", "j", "-j", "+J", "()", "(", "(1", "1)", "(1)", "((1))", "(1+2j)", " ( 1+2j ) ", "1+2j", "1 +2j", "1+ 2j", "1+j", "1-j", "1+2", "1j+2", "2j", "infj",
             "inf+nanj", "nan-infinityj", "infinityj", "1e5+1e-5j", "1_0+2_0j", "1_+2j", "_1j", "1+_2j", "1+2jj", "1++2j", "1+-2j", "\u0661+\u0662j", "\u3000(1+2j)\u3000", "1+2\xe9",
             "1\x00", "j1", "+", "-", "1e400+1j", "-0.0-0.0j", "-0j", "(1+2j", "1+2j)", "(j)", "( )", "it's 1_"]
    yield errors("complex", complex, texts, text)
    for _ in range(1500):
        s = number_text() + rng.choice(["+", "-", "j", ""]) + number_text() + rng.choice("jjJ ")
        texts.append(mutate(f"({s})" if rng.random() < 0.3 else s))
    yield {"complex": [text(s) for s in texts], **outcome([attempt(complex, s) for s in texts], "c16")}
    # Two different messages, depending on underscores in front of the first NUL or, unless the
    # text is ASCII, in front of the first character that is neither ASCII nor a digit nor a space.
    own = random.Random(72)
    texts = ["1_0\x00", "1\x00_", "\x00_1", "?1__0", "1__0?", "?1__0\xe9", "\xe91__0", "1__0\xe9", "\x7f1__0", "\x7f1__0\xe9", "1__0\x7f\xe9"]
    texts += ["".join(own.choices("1_\x00?j+\x7f\u0661\xe9 ", (6, 4, 1, 1, 2, 1, 1, 1, 1, 1), k=own.randint(1, 7))) for _ in range(600)]
    yield errors("complex", complex, texts, text)

    # int
    cases = [(s, b) for s in ["", " ", "0", "-0", "00", "0_0", "017", "0_7", "-00", "1_000", "1__0", "_1", "1_", "0x1F", "0X_1f", "0x__1", "0x", "0b101", "0b2", "0o17", "0O_7", "1F", "zz", "Zz9",
                              " 12 ", "\t-12\n", "- 1", "--1", "+5", "1.0", "1e5", "\u0661\u0662", "\u30005", "\x1c5", "5\x00", "\xe9", "\ud800", "-0x1f", "0b", "b1", "0_x1", "12\x001", "9" * 30, "-" + "9" * 30,
                              "9223372036854775807", "9223372036854775808", "-9223372036854775808", "-9223372036854775809", "it's"]
             for b in (0, 2, 8, 10, 16, 36, 1, 37)]
    cases += [("1" * n, b) for n in (4299, 4300, 4301) for b in (10, 16, 7, 0, 32)]
    cases += [("0" * 4301, 10), ("0" * 4301, 0), ("-" + "1_" * 4300 + "1", 10), ("1" * 4301 + "x", 10), ("1" * 4301 + "_", 10), ("1" * 4300 + "x", 10), ("0x" + "f" * 5000, 0), (" " + "7" * 250 + "?", 10),
              ("1" * 4301 + " \0", 10), ("1" * 4301 + "\0x", 7), ("1" * 4301 + " x", 10), ("12\x00", 10)]
    for _ in range(1500):
        base = rng.choice([0, 0, 2, 8, 10, 10, 10, 16, 16, rng.randint(2, 36)])
        s = rng.choice(["", "", "", "-", "+"]) + rng.choice(["", "", "", "", "0x", "0b", "0O", "0"])
        alphabet = "0123456789abcdefghijklmnopqrstuvwxyz"[: base or 10]
        s += "".join(rng.choices(alphabet + alphabet.upper(), k=rng.randint(0, 24)))
        cases.append((mutate(s), base))
    for s, b in cases:
        r = attempt(int, s, b)
        yield {"int": text(s), "base": b, **({"e": show(r)} if isinstance(r, Exception) else {"r": hex(r)})}


golden.write_records("core", "pytext_format", format_records())
golden.write_records("core", "pytext_percent", percent_records())
golden.write_records("core", "pytext_repr", repr_records())
golden.write_records("core", "pytext_float", double_to_string_records())
golden.write_records("core", "pytext_parse", parse_records())
