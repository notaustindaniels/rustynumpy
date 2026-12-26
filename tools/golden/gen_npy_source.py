"""`DataSource` and `Repository`: paths, which files they find, and what opening gives."""

import bz2
import gzip
import os
import random
import shutil
import tempfile

import golden
from golden import *
import numpy as np
from numpy.lib._datasource import Repository
from numpy.lib.npyio import DataSource

g = Golden("core", "npy_source", duplicates="skip")
rng = random.Random(20260303)
WORK = tempfile.TemporaryDirectory()


def abspath(destpath, path):
    return DataSource(destpath).abspath(path)


paths = r"""a.txt|dir/a.txt|./a|../a|../../etc/passwd|/etc/passwd|//a|///a//b|.hidden|a/.hidden|..|.|/
..\system.dat|c:\windows\system.dat|http://h.com|http://h.com/|http://h.com/a/b.txt|x:/y|1x://y/z
/data/dir|/data/dir/|/data/dir/a|/data/dirx/y|/data/dir/data/dir/z|x/data/dir/z|mailto:a@b|...|.../a
http://../../x|http://h.com/../../x|http://h.com/a;b|http://h.com/a;b/c;d|http://h.com/a?q#f|a?b|a#b
a;b|a/b;c|file:///etc/x|file://host/x|ftp://user:pw@host:21/a/../b|HTTP://H.com/A|http:/a|http:a|://a
http://[::1]/x|http://[::1/x|http://::1]/x|http://[1.2.3.4]/x|http://[v1.a]/x|http://[v1]/x|a//b|a/./b
http://[::1]:80/x|http://[::1]a/x|http://a[::1]/x|http://u@[::1]/x|http://[::1%eth0]/x|http://[zz]/x
http://[1::2::3]/x|http://[::ffff:1.2.3.4]/x|http://[]/x|http://[:::1]/x|//host/path|//[x/y|[x|http://a]b/
 a|a b|a+b:c/d|a-b.c://h/p|9a:b|a_b://h/p|-a:b|http://h.com;x/y|x://h/a;b|https://h/a;b|~/x|$HOME/x|*
http://h?a/b|http://h#a/b|http:///x|http:////x|http://h//x|a/..|a/../..|a/b/../c|/..|/../a|//..|.a/.b/..c""".replace(
    "\n", "|").split("|")
paths += ["", "a\tb", "a\nb", "a\rb", "\ta", "\x01\x02a", "a ", "\x1fhttp://h/x", "ht\ntp://h/x",
          "http://h\u2100x/y", "http://h\uff0fx/y", "http://h/\uff0fx", "\u00e9/\u65e5", "http://\u00e9/x",
          "http://h\u2048/", "http://a\u2024b/x", "h\u00e9://x/y", "http://[\u0661::]/x"]
for path in paths:
    for destpath in ["/data/dir", "/"]:
        g.case("abspath", abspath, destpath, path)
pieces = ["a", "b", "/", "/", ".", "..", "//", ":", "http://", "h.com", "?", "#", ";", "@", "data", "~"]
for _ in range(800):
    g.case("abspath", abspath, "/data/dir", "".join(rng.choices(pieces, k=rng.randint(1, 8))))
for base in ["http://h.com/data", "/data/dir", "dir", "", "http://h.com/data/"]:
    for path in ["a.txt", "/a.txt", "../a", "http://h.com/data/x", "http://other/x", "dir/a", ""]:
        g.case("repository_abspath", lambda b, d, p: Repository(b, d).abspath(p), base, "/tmp/d", path)

TEXT = "first line\nsecond \u00e9\r\nthird\rend".encode()
LATIN = "caf\u00e9\n".encode("latin-1")


def fresh():
    """The files that the test makes too."""
    root = os.path.join(WORK.name, "files")
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(os.path.join(root, "dest", "h.com"))
    os.chdir(root)
    for name, data in {
        "a.txt": TEXT, "latin": LATIN, "z.gz": gzip.compress(TEXT), "only.gz": gzip.compress(LATIN),
        "both": b"plain", "both.gz": gzip.compress(b"packed"), "dest/d.txt": TEXT,
        "dest/h.com/u.txt": TEXT, "dest/h.com/v.gz": gzip.compress(b"v"), "empty": b"",
        "two.gz": gzip.compress(b"one ") + gzip.compress(b"two"), "broken.gz": b"not packed",
        "cut.gz": gzip.compress(TEXT)[:-12],
    }.items():
        with open(name, "wb") as f:
            f.write(data)
    return root


def in_files(fn):
    root = fresh()
    try:
        return fn(DataSource(os.path.join(root, "dest")))
    except OSError as e:
        kind = FileNotFoundError if isinstance(e, FileNotFoundError) else OSError
        raise kind(str(e).replace(root, "ROOT")) from None
    finally:
        os.chdir("/")


def exists(path):
    return in_files(lambda ds: ds.exists(path))


def read(path, mode):
    def fn(ds):
        with ds.open(path, mode) as f:
            return f.read()
    return in_files(fn)


def read_text(path, mode, encoding, newline):
    def fn(ds):
        with ds.open(path, mode, encoding=encoding, newline=newline) as f:
            return f.read()
    return in_files(fn)


def write(path, mode, name):
    """What the file `name` has after writing."""
    def fn(ds):
        with ds.open(path, mode) as f:
            f.write(b"new" if "b" in mode or path.endswith("gz") else "new")
        with (gzip.open if name.endswith("gz") else open)(name, "rb") as f:
            return f.read()
    return in_files(fn)


here = ["a.txt", "z.gz", "z", "only", "only.gz", "both", "d.txt", "no.txt", "", "dest", "empty",
        "http://h.com/u.txt", "http://h.com/v", "two", "broken.gz", "cut.gz"]
for name in here:
    if name != "http://h.com/v":
        g.case("exists", exists, name)
    if name not in ("dest", "", "broken.gz", "cut.gz"):
        g.case("read", read, name, "rb")
for name in ["dest", ""]:
    g.case("read", read, name, "rb")
for encoding in [None, "utf-8", "UTF_8", "ascii", "latin-1", "latin1", "iso-8859-1", "nope"]:
    for newline in [None, "", "\n", "\r", "\r\n", "x"]:
        for name in ["a.txt", "z.gz", "latin", "empty"]:
            g.case("read_text", read_text, name, "rt", encoding, newline)
for mode in ["", "b", "t", "q", "rw", "rtb", "rr", "U", "rU", "r", "rb", "r+b", "w+q", "wa", "xw", "+",
             "rb+", "br", "bw", "tb", "ax"]:
    for name in ["a.txt", "z.gz"]:
        if "+" in mode and name == "z.gz":
            continue  # NumPy gives a file for reading or writing, without a word about the "+"
        if mode in ("r", "br") and name == "a.txt":
            continue
        g.case("read", read, name, mode)
for name, target in [("a.txt", "a.txt"), ("z.gz", "z.gz"), ("z", "z.gz"), ("no", "no"),
                     ("http://h.com/u.txt", "dest/h.com/u.txt"), ("both", "both")]:
    for mode in ["wb", "ab", "xb", "r+b", "w+b", "a+b"]:
        if "+" in mode and "z" in name:
            continue
        g.case("write", write, name, mode, target)
g.save()
