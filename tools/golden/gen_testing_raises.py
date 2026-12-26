"""Which exceptions and warnings are subclasses of others, and which texts match a pattern, for
assert_raises, assert_raises_regex and assert_warns."""

import pickle
import re
import tokenize
import warnings
import zipfile
import zlib

import golden
import numpy as np
from numpy._core import _exceptions
from numpy.lib import _npyio_impl
from numpy.testing import assert_no_warnings, assert_raises, assert_raises_regex, assert_warns

records = []

EXCEPTIONS = [
    ValueError, TypeError, IndexError, KeyError, AttributeError, NameError, np.exceptions.AxisError, ZeroDivisionError,
    OverflowError, FloatingPointError, MemoryError, NotImplementedError, RuntimeError, RecursionError, BufferError,
    OSError, FileNotFoundError, EOFError, LookupError, SyntaxError, SystemError, StopIteration, UnicodeError,
    UnicodeEncodeError, UnicodeDecodeError, AssertionError, zipfile.BadZipFile, zlib.error, pickle.UnpicklingError,
    tokenize.TokenError, np.linalg.LinAlgError, np.ma.MaskError, np.ma.MAError,
    np.exceptions.TooHardError, np.exceptions.DTypePromotionError, _exceptions._UFuncNoLoopError,
    _exceptions._UFuncBinaryResolutionError, _exceptions._UFuncInputCastingError, _exceptions._UFuncOutputCastingError,
    Warning, Exception,
]  # fmt: skip
CATEGORIES = [
    RuntimeWarning, DeprecationWarning, PendingDeprecationWarning, FutureWarning, UserWarning, SyntaxWarning,
    ImportWarning, np.exceptions.ComplexWarning, np.exceptions.VisibleDeprecationWarning, np.exceptions.RankWarning,
    _npyio_impl.ConversionWarning,
]  # fmt: skip


def f():
    pass


def message(check, *args):
    try:
        check(*args)
    except AssertionError as e:
        return str(e)
    raise ValueError("the check passes")


def raiser(e):
    def g():
        raise e

    return g


for kind in EXCEPTIONS:
    records.append(
        {
            "kind": "error",
            "name": kind.__qualname__,
            "bases": [base.__qualname__ for base in EXCEPTIONS if issubclass(kind, base)],
            "one": message(assert_raises, kind, f),
            "tuple": message(assert_raises, (kind,), f),
            "two": message(assert_raises, (kind, ValueError), f),
            "regex": message(assert_raises_regex, kind, "b.d", f),
        }
    )
for category in CATEGORIES:
    records.append(
        {
            "kind": "warning",
            "name": category.__name__,
            "bases": [base.__name__ for base in CATEGORIES if issubclass(category, base)],
        }
    )
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    records.append({"kind": "message", "op": "warns", "text": message(assert_warns, UserWarning, f)})
assert_no_warnings(f)
for pattern, text in [("b.d", "abc"), ('"', "a\nb"), (r"\d", "é")]:
    text = message(assert_raises_regex, ValueError, pattern, raiser(ValueError(text)))
    records.append({"kind": "message", "op": "regex", "pattern": pattern, "text": text})

TEXTS = [
    "", "a", "b", "ab", "ba", "aab", "abc", "aaa", "a1", "1", "12 34", " ", "\n", "a\n", "\na", "a\nb", "a\n\n", "ab\nab\n",
    "a.b", "a_b", "é", "É1", "漢字", "x-y", "[a]", "(a)", "a{2}", "a{", "{", "^", "$", "\\", "\t", "\x00", "\x08", "\x1f", "\xa0", "٣", "²", "^_", "]", "-",
    "shapes (3,) (4,) could not be broadcast", "Arrays are not equal\n\nMismatched elements: 1 / 3 (33.3%)",
]  # fmt: skip
PATTERNS = r"""
a|a*|a+|a?|ab|a.b|a.+b|^a|a$|^a$|\Aa|a\Z|^$|^|$|(a|b)c|(?:a|b)+c|a|b|a||a|(a|)|()|(?:)|[ab]|[^ab]|[a-c1]|[]a]|[^]a]|[a-]|[-a]|[\d-]|[\]]
\d|\D|\w|\W|\s|\S|\d+ \d+|[\d\s]+|[^\w]|[\W\d]|\ba|a\b|\Ba|a\B|\b|\B|\.|\\|\(a\)|\[a\]|a\{|a{|{|a{2}|a{2,}|a{,2}b|a{1,2}b|a{0}b|a{}|a{,}|a{2,x}|x{2
a??b|a*?b|a+?b|a{1,2}?b|(a*)*b|(a+)+$|(?:a?){3}b|(a|ab)(c|bc)|(?=a)|(?=ab)a|(?!a)|(?!a).|a(?!b)|a(?=b)|(?<=a)b|(?<!a)b|(?<=ab)c|(?<=^)a|(?<=a|b)c|(?<=(?:ab))\n|(?<!^)a|(?=a)*b|(?!)|(?<=)a|(?:(?=a))+a
(?s)a.b|(?m)^b|(?m)a$|(?m)^$|(?ms)^a.b$|(?s:a.)b|(?s:.)(?-s:.)|(?m:^b)|(?m:a$)|(?s)(?m)^b|(?s)(?-s:a.b)|(?s-m:.)|(?u)\w|(?#comment)a|a(?#x)*b|(?P<n>a)b|(?P<n>a)|(?P<é>a)
\x61|\u0061|\U00000061|\141|\0|[\0]|[\x00-\x1f]|[\141]|\t|\n|[\n]|[\b]|\a|\-|\ |\é|[\-a]|[\\]|[+--]|[!-/]|[^\n]|\_|[a-a]
shapes \(\d,\) \(\d,\)|not equal\n\nMismatched|\(33\.3%\)|could not .* broadcast$|^could|elements: \d+ / \d+|a.{,5}l$|(?:Arrays|arrays) are
""".strip().split("\n")  # fmt: skip
PATTERNS = [p for line in PATTERNS for p in [line, *line.split("|")]]
PATTERNS += [
    "a**", "*a", "a{3,2}", "[a", "(a", "a)", "\\q", "(?z)a", "[b-a]", "(?P<1>a)", "a(?s)b", "(?<=a+)b", "\\", "a\\", "(?P<a>.)(?P<a>.)",
    "{2}", "a{2}{3}", "[\\d-z]", "[a-\\d]", "(?:", "(?", "(?#a", "[\\q]", "\\x1", "\\u12", "[\\x1]", "(?<a)", "(?s", "^*", "\\b*", "$?",
    "(?P", "(?P=a)", "(?P>a)", "\\400", "\\08", "\\8", "[\\1]", "[\\400]", "(?m-s)", "(?s-:a)", "(?s-s:a)", "a{99999999999}", "[a-",
    "\\U00110000", "[z-\\b]", "(?P<a", "(?P<>a)", "(?P<", "(?L)a", "(?ss)a", "(?-u:a)", "(?s:a", "[\\A]", "[\\8]", "\\1", "(|a", "a|*", "(*a)",
    "(?s)*", "()*", "(?sQ)", "(?s!)", "(?-", "(?-Q:a)", "(?-!:a)", "(?s-sQ)", "(?s-m", "(?s-m!", "(?<", "(?<=a", "(?<=a*)", "(?<=a|bc)d", "[", "[]", "[^]", "[^", "[]-a]", "a|(?s)b",
    "\\Z*", "(?P<a b>c)", "(?=a", "(?!", "a+*", "a{1}*", "a?{2}", "(?#", "\\z", "\\_", "[a\\", "(\\", "(?P<n\\>a)",
]  # fmt: skip


def search(pattern, texts=TEXTS):
    record = {"kind": "search", "pattern": pattern}
    try:
        regex = re.compile(pattern)
        # Characters: "1" for a match
        record["found"] = "".join(str(int(regex.search(text) is not None)) for text in texts)
    except (re.PatternError, OverflowError) as e:
        record["error"] = str(e)
    return record


rng = np.random.default_rng(5)
PARTS = ["a", "b", ".", "\n", "[ab]", "[^a]", "\\w", "\\W", "\\s", "\\b", "\\B", "^", "$", "(?=a)", "(?!b)", "(?<=a)", "(?<!b.)", "\\Z", "\\d"]


def random_pattern(depth):
    parts = []
    for _ in range(rng.integers(0 if depth else 1, 4)):
        part = str(rng.choice(PARTS))
        if depth < 3 and rng.random() < 0.35:
            prefix = str(rng.choice(["", "?:", "?s:", "?m:", "?=", "?!"]))
            part = f"({prefix}{random_pattern(depth + 1)})"
        if part not in ("\\b", "\\B", "^", "$", "\\Z") and rng.random() < 0.4:
            part += str(rng.choice(["*", "+", "?", "{2}", "{1,}", "{,2}", "*?", "{0}"]))
        parts.append(part)
    text = "".join(parts)
    return text + "|" + random_pattern(depth + 1) if rng.random() < 0.2 and depth < 3 else text


with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    records.append({"kind": "texts", "texts": TEXTS})
    records += [search(p) for p in dict.fromkeys(PATTERNS)]
    # Python may need very long for these with longer texts.
    records += [search(p, TEXTS[:-2]) for p in dict.fromkeys(random_pattern(0) for _ in range(1500))]
golden.write_records("lib", "testing_raises", records)
