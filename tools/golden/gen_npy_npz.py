"""`.npz` archives: those that `np.savez` writes, and what `np.load` finds in archives of all
kinds, also damaged ones.
"""

import io
import os
import random
import struct
import tempfile
import warnings
import zipfile
import zlib

import golden
from golden import *
import numpy as np

g = Golden("core", "npy_npz", duplicates="skip")
rng = random.Random(20260302)
WORK = tempfile.TemporaryDirectory()
PATH = os.path.join(WORK.name, "x.npz")


class Stream(io.RawIOBase):
    """A file that cannot seek."""

    def __init__(self):
        self.data = bytearray()

    def writable(self):
        return True

    def write(self, data):
        self.data += data
        return len(data)


def savez(args, kwds, before=b""):
    f = io.BytesIO()
    f.write(before)
    np.savez(f, *args, **dict(kwds))
    return f.getvalue()


def savez_stream(args, kwds):
    f = Stream()
    np.savez(f, *args, **dict(kwds))
    return bytes(f.data)


def names(kwds):
    return [[k, v] for k, v in kwds.items()]


a = np.arange(6, dtype="<i4").reshape(2, 3)
f = np.asfortranarray(np.arange(4.0).reshape(2, 2))
s = np.array(["ab", "c"])
for args, kwds in [
    ([], {}), ([a], {}), ([a, f], {}), ([], {"x": a}), ([a], {"x": f, "b": s}), ([a[:, ::2]], {}),
    ([np.zeros(0)], {}), ([np.float64(2.5) * np.ones(())], {}), ([a], {"arr_0": f}),
    ([a, f], {"arr_1": f}), ([a], {"arr_1": f}), ([], {"file": a, "x.npy": f}),
    ([], {"\u00e9": a, "\u65e5\u672c": f}), ([], {"dir/x": a, "/y": f, "": s, " ": s}),
    ([], {"a\0b": a}), ([a] * 12, {}), ([], {"x" * 300: a}), ([np.zeros((300, 300))[:, ::-1]], {}),
]:
    args = [np.asarray(x) for x in args]
    if "file" in kwds:
        del kwds["file"]
    g.case("savez", savez, args, names(kwds))
    g.case("savez_stream", savez_stream, args, names(kwds))
g.case("savez", savez, [a], [["b", f]], b"something in front")


# --- reading ----------------------------------------------------------------------------------

BROKEN = ("broken data", "")


def outcome(npz, name):
    try:
        return npz[name]
    except zlib.error:
        return BROKEN
    except Exception as e:
        return (type(e).__name__, str(e))


def contents(data):
    """All names, and the content or error of each."""
    with open(PATH, "wb") as f:
        f.write(data)
    with np.load(PATH) as npz:
        return npz.files, [outcome(npz, name) for name in npz.files]


def damaged_contents(data):
    """`contents` for archives with errors in deflated data. zlib and `flate2` find different ones:
    `flate2` takes what was before the beginning for zeros, so only the check sum is wrong.
    """
    names, items = contents(data)
    broken = [type(v) is tuple and (v == BROKEN or v[1].startswith("Bad CRC")) for v in items]
    return names, [BROKEN if b else v for b, v in zip(broken, items)]


def load(data):
    op, fn = "load", contents
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            if any(type(v) is tuple and v == BROKEN for v in contents(data)[1]):
                op, fn = "load_damaged", damaged_contents
        except Exception:
            pass
    return g.case(op, fn, data)


def npy(a):
    out = io.BytesIO()
    np.save(out, a)
    return out.getvalue()


def archive(members, stream=False, **kwargs):
    out = Stream() if stream else io.BytesIO()
    comment = kwargs.pop("comment", b"")
    force = kwargs.pop("force_zip64", False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with zipfile.ZipFile(out, "w", **kwargs) as z:
            for name, data in members:
                with z.open(name, "w", force_zip64=force) as m:
                    m.write(data)
            z.comment = comment
    return bytes(out.data) if stream else out.getvalue()


members = [("a.npy", npy(a)), ("f", npy(f)), ("text", b"Name: Test"), ("empty", b""),
           ("s.npy", npy(s))]
DEFLATED = {"compression": zipfile.ZIP_DEFLATED}
for options in [{}, DEFLATED, {**DEFLATED, "compresslevel": 0}, {**DEFLATED, "compresslevel": 9}]:
    for stream in (False, True):
        for force in (False, True):
            load(archive(members, stream, force_zip64=force, **options))
plain = archive(members)
load(archive(members, comment=b"a comment"))
load(archive(members, comment=b"PK\x05\x06" * 9))
load(archive(members, comment=b"c" * 65535))
load(b"")
for cut in [1, 4, 21, 22, 30, 100, len(plain) // 2]:
    load(plain[:-cut])
    load(plain[cut:])
load(plain + b"trailing")
load(plain + b"\0" * 70000)
load(b"PK\x03\x04 junk in front" + plain)
load(b"PK\x05\x06" + b"\0" * 18)
load(b"PK\x05\x06" + b"\0" * 17)
load(b"PK\x05\x06" + b"\0" * 14 + b"\1\0\0\0")
load(b"PK\x03\x04")

# Names.
load(archive([("x.npy", npy(a)), ("x", npy(f)), ("x.npy.npy", b"1"), (".npy", b"2")]))
load(archive([("x.npy", npy(a)), ("x.npy", npy(f)), ("y.NPY", npy(f))]))
load(archive([("dir/", b""), ("dir/x.npy", npy(a)), ("/abs.npy", npy(a)), ("..\\w.npy", b"")]))
load(archive([("\u00e9.npy", npy(a)), ("\u65e5\u672c.npy", npy(f)), ("\U0001f600", b"")]))
old = archive([("abc.npy", npy(a)), ("defg", b"x")])
load(old.replace(b"abc.npy", b"\x82\xff\xe1.npy"))  # in code page 437
load(old.replace(b"abc.npy", b"a\0c.npy"))
load(old.replace(b"abc.npy", b"abc.npx", 1))
utf = archive([("\u00e9.npy", npy(a))])
load(utf.replace(b"\xc3\xa9.npy", b"\xff\xa9.npy"))

# A bigger one, with data that compresses.
big = np.arange(200000, dtype="<u4")
g.case("load_sum", lambda d: [int(np.load(io.BytesIO(d))[k].sum()) for k in "ab"],
       archive([("a.npy", npy(big // 1000)), ("b.npy", npy(np.zeros(500000)))], **DEFLATED))


def info(name, **values):
    i = zipfile.ZipInfo(name)
    for k, v in values.items():
        setattr(i, k, v)
    return i


def with_info(i, data=b"some data"):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr(i, data)
    return out.getvalue()


for i in [info("a.npy", extra=b"\x99\x99\x04\0abcd"), info("a.npy", comment=b"about it"),
          info("a.npy", extra=b"\x99\x99\x05\0abcd"), info("a.npy", extra=b"\x99"),
          info("a.npy", extra=b"\1\0\0\0"), info("a.npy", extra=b"\x75\x70\x05\0\1abcd"),
          info("a.npy", date_time=(2020, 2, 3, 4, 5, 6)), info("a.npy", flag_bits=0x8),
          info("a.npy", create_version=63, extract_version=63)]:
    load(with_info(i))
    load(with_info(i, npy(a)))


def change(data, signature, offset, value):
    at = data.index(signature) + offset
    return data[:at] + value + data[at + len(value):]


one = archive([("a.npy", npy(a[:1, :2])), ("t", b"text" * 5)], **DEFLATED)
LOCAL, CENTRAL, END = b"PK\x03\x04", b"PK\x01\x02", b"PK\x05\x06"
for value in [1, 2, 6, 8, 9, 10, 12, 14, 20, 95, 98, 99, 255]:  # compression methods
    for where in [(CENTRAL, 10), (LOCAL, 8)]:
        if (value, where[0]) not in {(12, CENTRAL), (14, CENTRAL), (12, LOCAL), (14, LOCAL)}:
            load(change(one, *where, struct.pack("<H", value)))
for flags in [1, 8, 0x20, 0x40, 0x800, 0x2001]:
    for where in [(CENTRAL, 8), (LOCAL, 6)]:
        load(change(one, *where, struct.pack("<H", flags)))
for version in [20, 45, 63, 64, 255]:
    load(change(one, CENTRAL, 6, bytes([version])))
SIZES = [0, 1, 0xFF, 1000, 0x7FFFFFFF, 0xFFFFFFFE, 0xFFFFFFFF]
for value in SIZES:
    word = struct.pack("<L", value)
    for where in [(CENTRAL, 16), (CENTRAL, 20), (CENTRAL, 24), (CENTRAL, 42), (LOCAL, 14),
                  (LOCAL, 18), (LOCAL, 22), (END, 12), (END, 16)]:
        load(change(one, *where, word))
        load(change(plain, *where, word))
for value in [0, 1, 0xFF, 0xFFFF]:
    word = struct.pack("<H", value)
    for where in [(CENTRAL, 28), (CENTRAL, 30), (CENTRAL, 32), (LOCAL, 26), (LOCAL, 28), (END, 4),
                  (END, 6), (END, 8), (END, 10), (END, 20)]:
        load(change(one, *where, word))

# ZIP64 records, which small files need not have.
def zip64(directory=True, **changes):
    """The archive `one` with a ZIP64 end record in front of the usual one."""
    end = one.index(END)
    fields = {"signature": b"PK\x06\x06", "size": 44, "create": 45, "extract": 45, "disk": 0,
              "start_disk": 0, "here": 2, "total": 2, "bytes": end - one.index(CENTRAL),
              "offset": one.index(CENTRAL), "locator": b"PK\x06\x07", "locator_disk": 0,
              "at": end, "disks": 1} | changes
    v = list(fields.values())
    record = struct.pack("<4sQ2H2L4Q", *v[:10]) + struct.pack("<4sLQL", *v[10:])
    usual = struct.pack("<4s4H2LH", END, 0, 0, 0xFFFF, 0xFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0)
    return one[:end] + record + (usual if directory else one[end:])


for changes in [{}, {"directory": False}, {"signature": b"PK\x06\x05"}, {"locator": b"PK\x06\x08"},
                {"disks": 2}, {"disks": 0}, {"locator_disk": 1}, {"bytes": 5}, {"offset": 0},
                {"bytes": 2**63}, {"offset": 2**63}, {"at": 3}, {"at": 2**63}, {"here": 7},
                {"total": 2**64 - 1}, {"bytes": 2**64 - 1}, {"offset": 2**64 - 1}, {"size": 3}]:
    load(zip64(**changes))


def zip64_extra(extra, usize=0xFFFFFFFF, csize=0xFFFFFFFF, offset=0xFFFFFFFF):
    """One stored member whose sizes are in an extra field of the central directory."""
    data = npy(a[:1])
    crc = zlib.crc32(data)
    size = len(data)
    head = struct.pack("<4s2B4HL2L2H", LOCAL, 20, 0, 0, 0, 0, 33, crc, size, size, 5, 0) + b"a.npy"
    extra = extra.replace(b"SIZE", struct.pack("<Q", size))
    central = struct.pack("<4s4B4HL2L5H2L", CENTRAL, 20, 3, 45, 0, 0, 0, 0, 33, crc, csize, usize,
                          5, len(extra), 0, 0, 0, 0, offset) + b"a.npy" + extra
    start = len(head) + size
    return head + data + central + struct.pack("<4s4H2LH", END, 0, 0, 1, 1, len(central), start, 0)


ZERO = bytes(8)
for extra in [b"\1\0\x18\0SIZESIZE" + ZERO, b"\1\0\x10\0SIZESIZE", b"\1\0\x08\0SIZE", b"\1\0\0\0",
              b"\1\0\x07\0" + bytes(7), b"\1\0\x1c\0SIZESIZE" + ZERO + bytes(4), b"",
              b"\x99\x99\2\0ab\1\0\x18\0SIZESIZE" + ZERO, b"\1\0\x18\0SIZESIZE",
              b"\1\0\x18\0SIZESIZE" + b"\xff" * 8, b"\1\0\x18\0" + b"\xff" * 16 + ZERO]:
    load(zip64_extra(extra))
    load(zip64_extra(extra, usize=len(npy(a[:1]))))
    load(zip64_extra(extra, offset=0))

DATA = os.path.join(os.path.dirname(np.lib.__file__), "tests", "data")
for name in ["py2-objarr.npz", "py3-objarr.npz"]:
    with open(os.path.join(DATA, name), "rb") as f:
        load(f.read())


def python_differs(data):
    """Two cases in which the port does better or has less to complain about."""
    try:
        members = zipfile.ZipFile(io.BytesIO(data)).infolist()
    except Exception:
        return False
    for i in members:
        # `ZipExtFile.seek` goes to a wrong place if the sizes of a stored member differ.
        if i.compress_type == zipfile.ZIP_STORED and i.compress_size == i.file_size + 1:
            return True
        # Data from before the beginning, which would have been zeros anyway (`damaged_contents`).
        if i.compress_type == zipfile.ZIP_DEFLATED:
            start = data.find(LOCAL, i.header_offset) + 30 + len(i.filename)
            with_zeros = zlib.decompressobj(-15, zdict=bytes(32768))
            try:
                found = with_zeros.decompress(data[start:start + i.compress_size])
            except zlib.error:
                continue
            if zlib.crc32(found) == i.CRC:
                try:
                    zlib.decompress(data[start:start + i.compress_size], -15)
                except zlib.error:
                    return True
    return False


# Random damage.
small = archive([("a.npy", npy(a[:1, :1])), ("t", b"text" * 5)], comment=b"c", **DEFLATED)
for base, count in [(small, 1200), (zip64(), 300), (archive([("t", b"text")], True), 400)]:
    for _ in range(count):
        damaged = bytearray(base)
        for _ in range(rng.choice([1, 1, 1, 2, 3])):
            at = rng.randrange(4, len(base))
            damaged[at] = rng.choice([0, 1, 0xFF, damaged[at] ^ 1 << rng.randrange(8)])
        if not python_differs(bytes(damaged)):
            load(bytes(damaged))
    for _ in range(count // 10):
        load(base[:rng.randrange(len(base))])
g.save()
