"""Random `.npy` and `.npz` files, headers and memory maps: valid ones, and valid ones with
small changes. The other `gen_npy_*.py` have the cases that somebody thought of.

`gen_npy_random.py [seed [scale]] [part ..]` makes other and more cases for a longer search.
"""

import ast
import io
import os
import random
import re
import sys
import tempfile
import warnings
import zipfile
import zlib

import golden
from golden import *
import numpy as np
import numpy.lib._format_impl as impl
from numpy.lib import format as fmt

ARGS = [int(a) for a in sys.argv[1:] if a.isdigit()]
SEED, SCALE = (ARGS + [7120, 1][len(ARGS):])[:2]
ALL_PARTS = ("headers", "files", "archives", "maps")
PARTS = {a for a in sys.argv[1:] if a in ALL_PARTS} or set(ALL_PARTS)
rng = random.Random(SEED)
nrng = np.random.default_rng(SEED)
WORK = tempfile.TemporaryDirectory()
g = Golden("core", "npy_random", duplicates="skip")


def times(part, n):
    return range(n * SCALE if part in PARTS else 0)


# --- dtypes ---------------------------------------------------------------------------------

SIMPLE = ["?", "i1", "u1", "<i2", ">i2", "<u4", ">i8", "<u8", "<f2", ">f4", "<f8", "<c8", ">c16",
          "S1", "S7", "<U1", ">U3", "<M8[ns]", ">M8[7D]", "<m8[25us]", "<m8", "V1", "V5", "q", "Q"]
NAMES = ["a", "b", "f0", "f1", "f2", "é", "λx", "日本", "with space", "it's", '"', "\\", "\n", "\x7f",
         "\x85", "\u200b", "\U0001f600", "{'a': 1}", "'\"", "None", "x" * 30]


def random_dtype(depth=0, padding=True):
    if depth > 2 or rng.random() < 0.4:
        return np.dtype(rng.choice(SIMPLE))
    names = rng.sample(NAMES, rng.randint(1, 4))
    formats = []
    for _ in names:
        d = random_dtype(depth + 1, padding)
        if rng.random() < 0.25:
            d = np.dtype((d, rng.choice([(1,), (2,), (2, 1), (3,), 2, (1, 1, 2)])))
        formats.append(d)
    titles = [rng.choice([None, None, None, f"t{i} '\u00fc"]) for i in range(len(names))]
    offsets, end = [], 0
    for d in formats:
        end += rng.choice([0, 0, 0, 1, 2, 5]) if padding else 0
        offsets.append(end)
        end += d.itemsize
    end += rng.choice([0, 0, 1, 4]) if padding else 0
    return np.dtype({"names": names, "formats": formats, "titles": titles, "offsets": offsets,
                     "itemsize": end})


def random_array(dtype, contiguous):
    """Any bytes that are valid elements, in some layout."""
    shape = tuple(rng.choice([0, 1, 1, 2, 3, 4, 5]) for _ in range(rng.randint(0, 4)))
    if contiguous:
        a = np.zeros(shape, dtype, order=rng.choice("CF"))
    else:
        a = np.zeros([2 * n + 1 for n in shape], dtype, order=rng.choice("CF"))
        a = a[tuple(slice(rng.randint(0, 1), None, 1 + rng.randint(0, 1))
                    if rng.random() < 0.8 else slice(None, None, -1) for _ in shape) + (...,)]
        a = a.transpose(rng.sample(range(a.ndim), a.ndim))
        while a.ndim and a.size > 60:
            a = a[tuple(slice(0, max(1, n - 2)) for n in a.shape)]
    a[...] = golden.sample(dtype, a.shape, nrng)
    return a


# --- headers --------------------------------------------------------------------------------

ALLOWED = (ast.Expression, ast.Constant, ast.UnaryOp, ast.UAdd, ast.USub, ast.BinOp, ast.Add,
           ast.Sub, ast.Tuple, ast.List, ast.Dict, ast.Load, ast.Name, ast.JoinedStr)


def is_literal(text):
    """`False` if the text has syntax that no literal has: then only the type of the error is the
    same. `None` if it is not Python. Sets are left out because of their order.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            tree = ast.parse(text.lstrip(" \t"), mode="eval")
        except (SyntaxError, ValueError, MemoryError):
            return None
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED) or isinstance(node, ast.Dict) and None in node.keys:
            return False
    return True


def read_header(version, text):
    data = len(text).to_bytes(2 if version[0] == 1 else 4, "little") + text
    try:
        return impl._read_array_header(io.BytesIO(data), version, 10000)
    except ValueError as e:
        if type(e) is not ValueError:
            raise
        raise ValueError(re.sub(r" object at 0x[0-9a-f]+>", " object>", str(e))) from None


def read_header_repr(version, text):
    shape, fortran, dtype = read_header(version, text)
    return shape, fortran, repr(dtype)


# Python warns about these while it parses. In broken headers it depends on the way the parser goes
# how often it does, so those are left out.
WARNS = re.compile(r"""\\[^\\'"abfnrtvxuUN0-7\r\n]|\d[\w.]*(and|else|for|if|in|is|or|not)""")


def rejected(version, text):
    try:
        read_header(version, text)
    except ValueError:
        return True


def header(text, version):
    try:
        data = text.encode("utf8" if version == (3, 0) else "latin1")
    except UnicodeEncodeError:
        return
    if re.search("[fF][rR]?['\"]", text) and version != (3, 0):
        return  # `tokenize` looks at more details of f-strings than the port
    simple = is_literal(text)
    if not simple and WARNS.search(text):
        return
    if simple is None and version != (3, 0):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                simple = is_literal(impl._filter_header(text))
            except Exception:
                pass
    if simple is False:
        try:
            read_header(version, data)
        except ValueError:
            return g.case("rejected", rejected, version, data)
        except Exception:
            pass
    op, fn = "header", read_header
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            golden.encode_dtype(read_header(version, data)[2])
        except golden.Unencodable:
            op, fn = "header_repr", read_header_repr
        except Exception:
            pass
    g.case(op, fn, version, data)


PIECES = ["'", '"', "(", ")", "[", "]", "{", "}", ",", ":", "-", "+", "L", " ", "\t", "\n", "\r", "\\", "#",
          "0", "1", "7", "-1", ".", "e", "j", "x", "_", "'''", '"""', "b'", "u'", "r'", "True", "False",
          "None", "<f8", "|O", "|V3", "|S", "<U", "<M8[ns]", ">", "\\x41", "\\N{DASH}", "\\n", "\\q",
          "\x0c", "\x00", "\xa0", "\xe9", "\u65e5", ";", "=", "*", "@", "...", "1L", "0x1f", "1_0", "()", "''",
          "'a',", "('a','<i4'),", "2**3", "99999999999999999999", "2147483647", "4294967296", "shape", "in"]


def change(text):
    """The text with a few random edits."""
    for _ in range(rng.choice([1, 1, 1, 2, 3])):
        i = rng.randrange(len(text) + 1)
        j = min(len(text), i + rng.choice([0, 0, 1, 1, 2, 5]))
        kind = rng.randrange(4)
        if kind == 0:
            text = text[:i] + text[j:]
        elif kind == 1:
            k = rng.randrange(len(text) + 1)
            text = text[:k] + text[i:j] + text[k:]
        else:
            text = text[:i] + rng.choice(PIECES) + text[j:]
    return text


def python2(text):
    """As Python 2 wrote it, with some long integers."""
    return re.sub(r"(?<=[(, ])(\d+)(?=[,)])", lambda m: m[0] + rng.choice(["L", "L", ""]), text)


ATOMS = ["1", "0", "-1", "+2", "1L", "3.5", "1e3", "2j", "1+2j", "-1-0j", "''", "'a'", "'b'", "b'x'", "None",
         "True", "False", "...", "0x10", "'<f8'", "'<i4'", "'|V2'", "'a' 'b'", "\"it's\"", "'\\\\'", "1_0", "0o7"]


def expression(depth=0):
    """A random literal."""
    kind = rng.randrange(6) if depth < 4 else 0
    space = rng.choice(["", "", " ", "\n", "  "]) if depth else ""
    if kind < 2:
        return space + rng.choice(ATOMS) + space
    items = [expression(depth + 1) for _ in range(rng.randint(0, 3))]
    if kind == 2:
        return space + "(" + ",".join(items) + ("," if len(items) == 1 else "") + ")"
    if kind == 3:
        return "[" + ",".join(items) + "]" + space
    if kind == 4:
        return "(" + space + rng.choice(["-", "+", "", ""]) + rng.choice(ATOMS) + ")"
    return "{" + ",".join(f"{rng.choice(ATOMS)}:{v}" for v in items) + "}"


def header_text():
    dtype = random_dtype()
    shape = tuple(rng.choice([0, 1, 2, 17, 10**9]) for _ in range(rng.randint(0, 3)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = {"descr": fmt.dtype_to_descr(dtype), "fortran_order": rng.random() < 0.5, "shape": shape}
    return repr(d)[:-1] + ", }" + " " * rng.randrange(3) + "\n"


VERSIONS = [(1, 0), (2, 0), (3, 0)]
for _ in times("headers", 700):
    text = header_text()
    if rng.random() < 0.3:
        text = python2(text)
    header(change(text) if rng.random() < 0.9 else text, rng.choice(VERSIONS))
for _ in times("headers", 400):
    kind = rng.randrange(4)
    if kind == 0:
        text = expression()
    elif kind == 1:
        text = change(expression())
    else:
        # The right keys with wrong values.
        parts = {"descr": "'<f8'", "fortran_order": "False", "shape": "(3,)"}
        parts[rng.choice(["descr", "descr", "shape", "fortran_order"])] = expression(1)
        text = "{" + ", ".join(f"'{k}': {v}" for k, v in parts.items()) + "}"
    header(text, rng.choice(VERSIONS))


# --- files ----------------------------------------------------------------------------------

def save(a):
    f = io.BytesIO()
    np.save(f, a)
    return f.getvalue()


def load(data):
    return np.load(io.BytesIO(data))


def load_file(data):
    path = os.path.join(WORK.name, "x.npy")
    with open(path, "wb") as f:
        f.write(data)
    return np.load(path)


def descr(dtype):
    return repr(fmt.dtype_to_descr(dtype))


for _ in times("files", 130):
    contiguous = rng.random() < 0.5
    # NumPy does not copy the bytes between fields of arrays that are not contiguous.
    dtype = random_dtype(padding=contiguous)
    a = random_array(dtype, contiguous)
    g.case("descr", descr, dtype)
    data = g.case("save", save, a)
    if data is None:
        continue
    kind = rng.randrange(4)
    if kind == 0:
        data = data[:rng.randrange(len(data))]
    elif kind == 1:
        old = repr(a.shape).encode()
        shape = [rng.choice([0, 1, 2, 3, 6, -1, -2, True, 2**31, 2**32, 2**62, 2**63 - 1, 2**63, 2**64 - 1, 2**64,
                             -2**63, -2**64, 2**65]) for _ in range(rng.randint(0, 4))]
        shape = repr(tuple(shape)).encode()
        size = len(data)
        at = data.index(b"'shape': " + old) + 9
        end = data.index(b"\n", at)
        text = shape + b", }"
        if len(text) > end - at:
            continue
        data = data[:at] + text.ljust(end - at) + data[end:]
    g.case("load", load, data)
    g.case("load_file", load_file, data)


# --- archives -------------------------------------------------------------------------------

def contents(data):
    path = os.path.join(WORK.name, "x.npz")
    with open(path, "wb") as f:
        f.write(data)
    out = []
    with np.load(path) as npz:
        for name in npz.files:
            try:
                out.append(npz[name])
            except zlib.error:
                raise golden.Unencodable("the port has other messages for these") from None
            except Exception as e:
                out.append((type(e).__name__, str(e)))
        return npz.files, out


def archive():
    out = io.BytesIO()
    if rng.random() < 0.2:
        out.write(b"in front")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with zipfile.ZipFile(out, "w", rng.choice([0, 0, 8]), compresslevel=rng.randrange(10)) as z:
            for _ in range(rng.randint(0, 4)):
                name = rng.choice(["a", "b", "a.npy", "b.npy", "é.npy", "日", "d/e.npy", ".npy", "x.npy.npy"])
                data = save(random_array(random_dtype(1), True)) if rng.random() < 0.7 else rng.randbytes(20)
                with z.open(name, "w", force_zip64=rng.random() < 0.5) as f:
                    f.write(data)
            if rng.random() < 0.3:
                z.comment = rng.choice([b"c", b"PK\x05\x06", b"\0" * 30, b"PK\x01\x02" * 8])
    return out.getvalue()


def damage(data):
    """Changes that find the records of the archive more often than chance would."""
    data = bytearray(data)
    marks = [m.start() for m in re.finditer(b"PK(\1\2|\3\4|\5\6|\6\6|\6\7)", data)]
    for _ in range(rng.choice([1, 1, 2])):
        start = rng.choice(marks) if marks else 0
        at = min(start + rng.randrange(60), len(data) - 1)
        kind = rng.randrange(4)
        if kind == 0:
            data[at] = rng.randrange(256)
        elif kind == 1:
            data[at] = (data[at] + rng.choice([-1, 1])) % 256
        elif kind == 2:
            del data[at:at + rng.choice([1, 2, 8])]
        else:
            n = rng.choice([2, 4, 8])
            data[at:at + n] = rng.choice([b"\0", b"\xff"]) * n
    return bytes(data)


def python_differs(data):
    """`ZipExtFile.seek` goes to a wrong place if the sizes of a stored member differ, and errors
    in deflated data have other messages.
    """
    try:
        members = zipfile.ZipFile(io.BytesIO(data)).infolist()
    except Exception:
        return False
    return any(i.compress_size != i.file_size if i.compress_type == 0 else i.compress_type == 8
               for i in members)


for _ in times("archives", 200):
    data = archive()
    if len(data) > 5000:
        continue
    if rng.random() < 0.8:
        data = damage(data)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if python_differs(data) or not data.startswith(b"PK\3\4"):
                continue
    elif not data.startswith(b"PK"):
        continue
    try:
        g.case("load_npz", contents, data)
    except golden.Unencodable:
        pass


# --- memory maps ----------------------------------------------------------------------------

PATH = os.path.join(WORK.name, "map")


def memmap(size, dtype, mode, offset, shape, order, write):
    """The map of a file with this many bytes, and the file after writing to the array."""
    if os.path.exists(PATH):
        os.remove(PATH)
    with open(PATH, "wb") as f:
        f.write(bytes(i * 7 % 251 for i in range(size)))
    try:
        m = np.memmap(PATH, dtype, mode, offset, shape, order)
    except OSError as e:
        raise type(e)(str(e).replace(PATH, "FILE")) from None
    if write is not None:
        m[...] = np.frombuffer(bytes([write]) * m.dtype.itemsize, m.dtype)[0]
    m.flush()
    a = np.array(m, order="K")
    with open(PATH, "rb") as f:
        data = f.read()
    return [a, list(m.strides), m.flags.writeable, m.offset, m.mode, len(data), data[-1000:]]


PAGE = os.sysconf("SC_PAGE_SIZE")
for _ in times("maps", 200):
    size = max(0, rng.choice([0, 1, 40, 200, PAGE, 2 * PAGE]) + rng.choice([-8, -1, 0, 0, 1, 8]))
    offset = max(0, rng.choice([0, 0, 1, 16, PAGE, 2 * PAGE, size]) + rng.choice([-8, 0, 0, 0, 3, 8]))
    dtype = np.dtype(rng.choice(["u1", "<i2", ">f8", "V3", "S5", "<U2", "S0", "(2,)i2", "(0,)i2", "i2,(2,)u1"]))
    shape = rng.choice([None, (), (0,), 1, 5, (2, 3), (3, 0), (4, 1, 2), (600,)])
    mode = rng.choice(["r", "c", "r+", "w+"])
    write = None if mode == "r" or not dtype.itemsize or dtype.subdtype else rng.choice([None, 65])
    if dtype.subdtype and mode == "w+" and shape is None:
        continue
    if size == 0 and offset == dtype.itemsize and shape is None:
        continue  # NumPy gives an empty array by accident, the port an error
    g.case("memmap", memmap, size, dtype, mode, offset, shape, rng.choice("CF"), write)

g.save()
