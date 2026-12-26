"""`np.fromstring`, `np.fromfile` and `np.fromiter` (`ctors.c`)."""

import pytest
from conftest import lines, same_each, same_line


@lines(r"""
np.fromstring('1 2',sep=' ',count=1,dtype='i8')
np.fromstring('1 2',sep=' ',count=0,dtype='i8')
np.fromstring('',sep=' ',dtype='i4')
np.fromstring('  ',sep=' ',dtype='i4')
np.fromstring('1 x',sep=' ',dtype='i4')
np.fromstring('1 -',sep=' ',dtype='i4')
np.fromstring('x',sep=' ',dtype='i4')
np.fromstring('99999999999999999999 -99999999999999999999 4294967297',sep=' ',dtype='i4')
np.fromstring('99999999999999999999 -99999999999999999999 4294967297',sep=' ',dtype='q')
np.fromstring('99999999999999999999 -9 4294967297',sep=' ',dtype='Q')
np.fromstring('1+2j, 3j, 4, 5-1j',sep=',',dtype='D')
np.fromstring('1+2, 3j',sep=',',dtype='D')
np.fromstring('1+2j 3',sep=' ',dtype='F')
np.fromstring('1',sep=',',dtype='G')
np.fromstring('1',sep=',',dtype='S3')
np.fromstring('1',sep=',',dtype='S')
np.fromstring('1',sep=',',dtype='O')
np.fromstring('1 2',sep=' ',dtype='M8[s]')
np.fromstring('1 2',sep=' ',dtype='m8[s]')
np.fromstring('1 2',sep=' ',dtype='(2,)i4')
np.fromstring('1 2',sep=' ',dtype='T')
np.fromstring('1 0 5',sep=' ',dtype='?')
np.fromstring('1 0 5 1e400 -inf nan(5) NaN +inf 1e-400 .5 5. 0x10',sep=' ')
np.fromstring('1 2.5 1e10 -0.0 infinity',sep=' ',dtype='f4')
np.fromstring('1 2.5 70000 1e-9 inf',sep=' ',dtype='e')
np.fromstring('1,2,,3',sep=',')
np.fromstring('1, 2 ,3 ',sep=',')
np.fromstring('1, 2 ,3 ',sep=' ,')
np.fromstring('1  2\t3\x0a4',sep=' ')
np.fromstring('1abc2abc3',sep='abc')
np.fromstring('1 a b 2',sep=' a b ')
np.fromstring('1 a  b 2',sep=' a b ')
np.fromstring('1,',sep=',')
np.fromstring('1,2,3',sep=',',count=2)
np.fromstring('1,2,3',sep=',',count=-5)
np.fromstring('1 2 3',np.int8,-1,' ')
np.fromstring(b'1 2 3',sep=' ')
np.fromstring('1\xe9',sep=' ')
np.fromstring('1\x002',sep=' ')
np.fromstring('abcd','u1')
np.fromstring(b'abcd','u1')
np.fromstring(b'abcd','i2',count=1)
np.fromstring(b'abcd','i2',count=3)
np.fromstring(b'abcde','i2')
np.fromstring(b'abcd','S')
np.fromstring(b'abcd','O')
np.fromstring(b'abcd',[('a','O')])
np.fromstring(b'','i4')
np.fromstring()
np.fromstring(5)
np.fromstring('1',like=5)
np.fromstring('1',sep=5)
np.fromstring('1',sep=None)
np.fromstring('1 2',sep=' ',dtype='i4,i4')
np.fromstring('1 2 3 4',sep=' ',dtype='V4')
# iterators
np.fromiter([1,2,3],'S')
np.fromiter(['a','bb'],'S1')
np.fromiter([1,2,3],int,count=5)
np.fromiter([1,2,3],int,count=2)
np.fromiter([1,2,3],None,count=2)
np.fromiter([1,2,3],'O')
np.fromiter([(1,2),(2,3)],'(2,)i4')
np.fromiter([(1,2),(2,3)],'i4,f8')
np.fromiter([1,2,3],int,count=-3)
np.fromiter([1,2,3],int,count=0)
np.fromiter([],'(2,3)i4')
np.fromiter([1,'a'],int)
np.fromiter(5,int)
np.fromiter(None,int)
np.fromiter(['a','bb'],np.dtypes.StringDType())
np.fromiter(['a','bb'],np.dtypes.StringDType)
np.fromiter((i*i for i in range(1000)),'f4').sum()
np.fromiter((i for i in range(5)),'>i4')
np.fromiter((1/i for i in (1,0)),'f8')
np.fromiter([1],int,like=5)
np.fromiter([1])
np.fromiter([[1,2],3],'O')
np.fromiter([[1,2],3],'i4')
np.fromiter([1,2],'V0')
np.fromiter(['2020','2021-01-05'],'M8[D]')
np.fromiter(['2020','2021-01-05'],'M8')
np.fromiter([1],'zz')
np.fromiter(iter=[1],dtype='i1',count=1)
l=[1,2,3];; np.fromiter((l.append(i) or i for i in l if len(l)<10),int)
np.fromiter(iter(int,1),int,count=5)
np.fromiter(range(3),int,count=2**62)
""")
def test_texts_and_iterators(line, late):
    same_line(line, late)


def from_file(t, dtype):
    with open("numbers", "wb") as f:
        f.write(b"1 2 3 -5 x")
    if dtype not in "OT":  # `StringDType` is an error of its own
        t(lambda: np.fromfile("numbers", dtype))
        t(lambda: np.fromfile("numbers", dtype, 1))
    t(lambda: np.fromfile("numbers", dtype, sep=" "))
    if dtype != ">i2":  # see `test_swapped_numbers`
        t(lambda: np.fromfile("numbers", dtype, sep=" ", count=4))
    t(lambda: np.fromfile("numbers", dtype, sep=" ", count=0))


@pytest.mark.parametrize("dtype", [*"bhilqBHILQfdDFe?", "S2", "U1", "V3", "M8[s]", "m8", "O", "i4,i4", "(2,)i2", ">i2"])
def test_fromfile_types(dtype, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    same_each(from_file, dtype)


def files(t):
    import io
    import os
    import pathlib

    with open("raw", "wb") as f:
        f.write(b"1 2 3 -5 x")
    for args, kwargs in (
        (("S0",), {}), (("S0",), dict(count=3)), (("i4",), dict(count=5)), (("(2,)i2",), dict(count=5)),
        (("u1",), dict(offset=3)), (("u1",), dict(offset=-3)), (("u1",), dict(offset=30)),
        (("u1",), dict(offset=3, sep=" ")), (("u1",), dict(count=-2)), (("u1", 2, "", 1), {}),
        (("i4",), dict(sep="")), (("i4",), dict(sep=5)), (("u1",), dict(like=5)), (("u1",), dict(offset="a")),
        (("u1",), dict(count=0)), (("u1",), dict(count=2**62)), (("i8",), dict(count=2**62)),
    ):
        t(lambda: np.fromfile("raw", *args, **kwargs))
        t(lambda: np.fromfile(pathlib.Path("raw"), *args, **kwargs))

        def opened(**how):
            with open("raw", "rb", **how) as f:
                f.read(2)
                return np.fromfile(f, *args, **kwargs), f.tell(), f.read()

        t(opened)
        t(lambda: opened(buffering=0))
    t(lambda: np.fromfile(b"raw", "u1"))
    t(lambda: np.fromfile("nothing here"))
    t(lambda: np.fromfile(5.5))
    t(lambda: np.fromfile(None))
    t(lambda: np.fromfile())
    t(lambda: np.fromfile(io.BytesIO(b"abc"), "u1"))
    t(lambda: np.fromfile("raw\0", "u1"))
    with open("raw", "ab") as f:
        t(lambda: np.fromfile(f, "u1"))
    with open("raw", "r+b") as f:
        t(lambda: np.fromfile(f, "u1", 4))
        t(lambda: f.tell())
        t(lambda: np.arange(2, dtype="u1").tofile(f))
        t(lambda: f.tell())
        f.seek(0)
        t(lambda: f.read())
    with open("raw", "rb") as f:
        t(lambda: np.arange(2).tofile(f))
    f.close()
    t(lambda: np.fromfile(f, "u1"))
    for buffering in (0, 512):
        r, w = os.pipe()
        os.write(w, b"abcd" * 4)
        os.close(w)
        with open(r, "rb", buffering) as f:
            t(lambda: np.fromfile(f, "u1", 3))


def test_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    same_each(files)


def replaced_dup(t):
    import os

    with open("raw", "wb") as f:
        f.write(b"abc")
    dup, close, closed = os.dup, os.close, []
    try:
        for copy in ("abc", 2**68, 2**40, -2, 999, 1.5):
            os.dup, os.close = lambda fd: copy, closed.append
            for mode in ("rb", "ab"):
                with open("raw", mode) as f:
                    t(lambda: np.fromfile(f))
                    t(lambda: np.arange(2).tofile(f))
            t(lambda: closed)
    finally:
        os.dup, os.close = dup, close


def test_replaced_dup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    same_each(replaced_dup)


def test_texts_that_are_too_short():
    """NumPy returns memory it has not written."""
    from conftest import np as namespace

    np = namespace()
    for count in (5, 5000):
        made = np.fromstring("1 2", sep=" ", count=count).tolist()
        assert made == [1, 2] + [0] * (count - 2)


def test_swapped_numbers(tmp_path):
    """NumPy forgets to swap them."""
    from conftest import np as namespace

    np = namespace()
    (tmp_path / "numbers").write_text("1 2.5 -3 ")
    for dtype, want in ((">i4", [1, 2]), (">f8", [1, 2.5, -3]), (">c8", [1, 2.5, -3]), (">f2", [1, 2.5, -3])):
        text = "1 2" if dtype == ">i4" else "1 2.5 -3"
        made = np.fromstring(text, sep=" ", dtype=dtype)
        assert made.dtype.str == dtype and made.tolist() == want and made.flags.owndata
        if dtype != ">i4":
            assert np.fromfile(tmp_path / "numbers", dtype, sep=" ").tolist() == want


def complex_in_files(t):
    """How far a file is read if the text is no number."""
    texts = (
        "--1", "--1 5", "-", "- 1", "-+3", "1--2", "1+-2j", "1-", "1+2", "1+2 3", "++1j", "-j", "j",
        "+j", "1+j", "1+ 2j", "a", "1-a", "--", "--nan", "-n", "-na", "-i", "-e5", ".", "-.", ".e",
        "1.e-", "1+2jj", "--1j", "-+2j", "1e5e5", "nan(a b)", "1 x", "1+2j --1", "1 2 j 3", "",
    )
    for text in texts:
        with open("numbers", "w") as f:
            f.write(text)
        for dtype in ("D", "F", "d"):
            with open("numbers", "rb") as f:
                t(lambda: np.fromfile(f, dtype, sep=" "))
                t(lambda: f.tell())
                t(lambda: f.read())


def test_complex_in_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    same_each(complex_in_files)
