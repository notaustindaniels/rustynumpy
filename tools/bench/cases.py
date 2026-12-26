"""Statements to time: (name, setup, statement). `np` and `rng` are defined."""

CASES = []


def case(name, setup, statement):
    CASES.append((name, setup, statement))


SIZES = {"1": 1, "10": 10, "1k": 1000, "1m": 1_000_000}
DTYPES = {"f8": "rng.random({n}) + 0.5", "f4": "(rng.random({n}) + 0.5).astype('f4')",
          "i8": "rng.integers(1, 100, {n})", "i4": "rng.integers(1, 100, {n}).astype('i4')", "u1": "rng.integers(1, 100, {n}).astype('u1')",
          "c16": "rng.random({n}) + 1j * rng.random({n})", "f2": "rng.random({n}).astype('f2')", "?": "rng.random({n}) < 0.5"}


def arrays(dtype, n, names="ab"):
    return "; ".join(f"{x} = {DTYPES[dtype].format(n=n)}" for x in names)


# Element-wise operations
for size, n in SIZES.items():
    for dtype in ("f8", "i8"):
        case(f"add {dtype} {size}", arrays(dtype, n), "a + b")
        case(f"less {dtype} {size}", arrays(dtype, n), "a < b")
    case(f"add f8 scalar {size}", arrays("f8", n), "a + 1.5")
    case(f"add out= {size}", arrays("f8", n) + "; out = np.empty_like(a)", "np.add(a, b, out=out)")
    case(f"iadd {size}", arrays("f8", n), "global a; a += 1.0")
    case(f"sin {size}", arrays("f8", n), "np.sin(a)")
for dtype in DTYPES:
    ops = ["add", "multiply", "maximum"] + (["subtract"] if dtype != "?" else []) + (["true_divide"] if dtype != "?" else [])
    for op in ops:
        case(f"{op} {dtype} 1m", arrays(dtype, 1_000_000), f"np.{op}(a, b)")
for op in "sqrt exp log exp2 log2 expm1 log1p sin cos tan arcsin arctan sinh tanh cbrt floor rint absolute isnan square reciprocal negative sign".split():
    for dtype in ("f8", "f4"):
        case(f"{op} {dtype} 100k", arrays(dtype, 100_000), f"np.{op}(a)")
for op in "power arctan2 hypot fmod remainder floor_divide logaddexp copysign nextafter fmin clip3".split():
    call = "np.clip(a, 0.7, 1.2)" if op == "clip3" else f"np.{op}(a, b)"
    case(f"{op} f8 100k", arrays("f8", 100_000), call)
for op in "floor_divide remainder left_shift bitwise_and gcd power divmod".split():
    case(f"{op} i8 100k", arrays("i8", 100_000) + "; b %= 7; b += 1", f"np.{op}(a, b)")
case("i8 // 7 1m", arrays("i8", 1_000_000), "a // 7")
case("exp c16 100k", arrays("c16", 100_000), "np.exp(a)")
case("add broadcast 1000x1000 + 1000", "a = rng.random((1000, 1000)); b = rng.random(1000)", "a + b")
case("add broadcast 1000x1000 + 1000x1", "a = rng.random((1000, 1000)); b = rng.random((1000, 1))", "a + b")
case("add strided 100k", "a = rng.random(200_000)[::2]; b = rng.random(300_000)[::3]", "a + b")
case("add C + F 1000x1000", "a = rng.random((1000, 1000)); b = np.asfortranarray(a)", "a + b")
case("add i4 + f8 1m", "a = np.arange(1_000_000, dtype='i4'); b = rng.random(1_000_000)", "a + b")
case("where= 100k", arrays("f8", 100_000) + "; m = a > 1", "np.add(a, b, where=m, out=b)")
case("object add 10k", "a = np.arange(10_000).astype(object)", "a + a")

# Reductions
for size, n in SIZES.items():
    case(f"sum f8 {size}", arrays("f8", n), "a.sum()")
    case(f"max f8 {size}", arrays("f8", n), "a.max()")
for dtype in ("f4", "f2", "i8", "u1", "?", "c16"):
    case(f"sum {dtype} 1m", arrays(dtype, 1_000_000), "a.sum()")
for axis in (0, 1, None):
    for f in ("sum", "mean", "max", "std", "argmax", "cumsum"):
        case(f"{f} axis={axis} 1000x1000", "a = rng.random((1000, 1000))", f"a.{f}(axis={axis})")
case("any 1m", "a = np.zeros(1_000_000, bool)", "a.any()")
case("all 1m", "a = np.ones(1_000_000, bool)", "a.all()")
case("count_nonzero bool 1m", arrays("?", 1_000_000), "np.count_nonzero(a)")
case("add.reduceat 100k", "a = rng.random(100_000); i = np.arange(0, 100_000, 10)", "np.add.reduceat(a, i)")
case("add.at 100k", "a = np.zeros(1000); i = rng.integers(0, 1000, 100_000)", "np.add.at(a, i, 1.0)")
case("median 100k", arrays("f8", 100_000), "np.median(a)")
case("percentile 100k", arrays("f8", 100_000), "np.percentile(a, [5, 50, 95])")
case("allclose 10k", "a = rng.random(10_000); b = a + 1e-12", "np.allclose(a, b)")

# Creation, conversion, shape
case("zeros 10", "", "np.zeros(10)")
case("empty 1m", "", "np.empty(1_000_000)")
case("empty and fill 1m", "", "np.empty(1_000_000).fill(1.5)")
case("ones 1m", "", "np.ones(1_000_000)")
case("full 1m", "", "np.full(1_000_000, 3.5)")
case("arange 1m", "", "np.arange(1_000_000)")
case("linspace 1000", "", "np.linspace(0, 1, 1000)")
case("array(list of 3)", "", "np.array([1, 2, 3])")
case("array(list of 1000 floats)", "x = [float(i) for i in range(1000)]", "np.array(x)")
case("array(nested 100x100)", "x = [[i + j for j in range(100)] for i in range(100)]", "np.array(x)")
case("asarray(array)", arrays("f8", 10), "np.asarray(a)")
case("tolist 10k", arrays("f8", 10_000), "a.tolist()")
case("copy 1m", arrays("f8", 1_000_000), "a.copy()")
for to in ("f4", "i8", "i4", "?", "c16", "f2"):
    case(f"astype f8->{to} 1m", arrays("f8", 1_000_000), f"a.astype('{to}')")
case("astype i4->f8 1m", arrays("i4", 1_000_000), "a.astype('f8')")
case("astype f8->S 10k", arrays("f8", 10_000), "a.astype('S')")
case("astype U->f8 10k", "a = rng.random(10_000).astype('U')", "a.astype('f8')")
case("byteswap 1m", arrays("f8", 1_000_000), "a.byteswap()")
case("transpose copy 1000x1000", "a = rng.random((1000, 1000))", "a.T.copy()")
case("asfortranarray c16 64x64x64", "a = rng.random((64, 64, 64)) + 0j", "np.asfortranarray(a)")
case("swapaxes copy c16 64x64x64", "a = rng.random((64, 64, 64)) + 0j", "a.swapaxes(0, 2).copy('C')")
case("reshape", arrays("f8", 1000), "a.reshape(10, 100)")
case("ravel F 1000x1000", "a = rng.random((1000, 1000))", "a.ravel('F')")
case("concatenate 10x1000", "x = [rng.random(1000) for _ in range(10)]", "np.concatenate(x)")
case("stack 100x100", "x = [rng.random(100) for _ in range(100)]", "np.stack(x, axis=1)")
case("repeat 10k", arrays("f8", 10_000), "np.repeat(a, 5)")
case("tile 1000", arrays("f8", 1000), "np.tile(a, 10)")
case("roll 100k", arrays("f8", 100_000), "np.roll(a, 7)")
case("pad 100x100", "a = rng.random((100, 100))", "np.pad(a, 3)")
case("meshgrid 300", "x = np.arange(300.0)", "np.meshgrid(x, x)")
case("diff 100k", arrays("f8", 100_000), "np.diff(a)")

# Indexing
case("a[5]", arrays("f8", 1000), "a[5]")
case("a[5] = 1", arrays("f8", 1000), "a[5] = 1.0")
case("a[3, 4]", "a = rng.random((100, 100))", "a[3, 4]")
case("a[10:20]", arrays("f8", 1000), "a[10:20]")
case("a[:, 3]", "a = rng.random((100, 100))", "a[:, 3]")
case("a[1:-1] = b", "a = rng.random(1000); b = rng.random(998)", "a[1:-1] = b")
case("a[small ints]", "a = rng.random(1000); i = np.array([1, 5, 7])", "a[i]")
case("a[ints] 1m", "a = rng.random(1_000_000); i = rng.integers(0, 1_000_000, 1_000_000)", "a[i]")
case("a[ints] = b 1m", "a = rng.random(1_000_000); i = rng.integers(0, 1_000_000, 1_000_000)", "a[i] = a")
case("a[mask] 1m", "a = rng.random(1_000_000); m = a > 0.5", "a[m]")
case("a[mask] = 0 1m", "a = rng.random(1_000_000); m = a > 0.5", "a[m] = 0")
case("a[rows][:, cols]", "a = rng.random((1000, 1000)); r = np.arange(0, 1000, 2)", "a[np.ix_(r, r)]")
case("take axis=1", "a = rng.random((1000, 1000)); i = np.arange(0, 1000, 3)", "a.take(i, axis=1)")
case("where 1m", arrays("f8", 1_000_000) + "; m = a > 1", "np.where(m, a, b)")
case("nonzero 1m", "a = rng.random(1_000_000) > 0.5", "np.nonzero(a)")
case("iterate 1000", arrays("f8", 1000), "for x in a: pass")
case("nditer 10k", "a = rng.random(10_000)", "for x in np.nditer(a): pass")
case("structured field", "a = np.zeros(1000, 'i4,f8')", "a['f1']")

# Sorting and searching
for dtype in ("f8", "i8", "i4", "f4", "u1"):
    case(f"sort {dtype} 1m", arrays(dtype, 1_000_000, "a"), "np.sort(a)")
case("sort f8 10", arrays("f8", 10), "np.sort(a)")
case("sort stable f8 100k", arrays("f8", 100_000), "np.sort(a, kind='stable')")
case("argsort f8 100k", arrays("f8", 100_000), "np.argsort(a)")
case("argsort i8 100k", "a = rng.integers(0, 1 << 60, 100_000)", "np.argsort(a)")
case("sort axis=0 1000x1000", "a = rng.random((1000, 1000))", "np.sort(a, axis=0)")
case("sort U10 10k", "a = rng.integers(0, 1 << 30, 10_000).astype('U10')", "np.sort(a)")
case("partition 1m", arrays("f8", 1_000_000), "np.partition(a, 500_000)")
case("lexsort 10k", arrays("f8", 10_000), "np.lexsort((a, b))")
case("searchsorted 100k", "a = np.sort(rng.random(100_000)); v = rng.random(100_000)", "np.searchsorted(a, v)")
case("unique i8 100k", "a = rng.integers(0, 1000, 100_000)", "np.unique(a)")
case("isin 100k", "a = rng.integers(0, 10_000, 100_000); b = np.arange(0, 10_000, 7)", "np.isin(a, b)")
case("histogram 100k", arrays("f8", 100_000), "np.histogram(a, 50)")
case("bincount 1m", "a = rng.integers(0, 1000, 1_000_000)", "np.bincount(a)")
case("digitize 100k", "a = rng.random(100_000); b = np.linspace(0, 1, 100)", "np.digitize(a, b)")
case("interp 100k", "x = np.sort(rng.random(1000)); a = rng.random(100_000)", "np.interp(a, x, x)")

# Linear algebra
for n in (3, 30, 300, 1000):
    case(f"matmul f8 {n}x{n}", f"a = rng.random(({n}, {n})); b = rng.random(({n}, {n}))", "a @ b")
case("matmul i8 100x100", "a = rng.integers(0, 9, (100, 100))", "a @ a")
case("matmul stack 10000x3x3", "a = rng.random((10_000, 3, 3))", "a @ a")
case("dot 1k", arrays("f8", 1000), "a.dot(b)")
case("matvec 1000x1000", "a = rng.random((1000, 1000)); x = rng.random(1000)", "a @ x")
case("outer 1000", arrays("f8", 1000), "np.outer(a, b)")
case("einsum ij,jk->ik 100", "a = rng.random((100, 100))", "np.einsum('ij,jk->ik', a, a)")
case("einsum ii", "a = rng.random((1000, 1000))", "np.einsum('ii', a)")
case("tensordot", "a = rng.random((20, 30, 40)); b = rng.random((40, 30, 10))", "np.tensordot(a, b, axes=([1, 2], [1, 0]))")
SQUARE = "a = rng.random(({0}, {0})); s = a @ a.T + {0} * np.eye({0}); b = rng.random({0})"
for n in (4, 200):
    for name, call in {"solve": "solve(a, b)", "inv": "inv(a)", "det": "det(a)", "cholesky": "cholesky(s)", "qr": "qr(a)", "eigh": "eigh(s)", "eig": "eig(a)", "svd": "svd(a)",
                       "lstsq": "lstsq(a, b)"}.items():
        case(f"linalg.{name} {n}x{n}", SQUARE.format(n), f"np.linalg.{call}")
case("linalg.inv 10000x3x3", "a = rng.random((10_000, 3, 3))", "np.linalg.inv(a)")
case("linalg.norm 1000", arrays("f8", 1000), "np.linalg.norm(a)")

# FFT, random numbers, polynomials
for n in (16, 1000, 1009, 65536, 1_000_000):
    case(f"fft {n}", f"a = rng.random({n}) + 0j", "np.fft.fft(a)")
case("rfft 65536", "a = rng.random(65536)", "np.fft.rfft(a)")
case("fft2 512x512", "a = rng.random((512, 512))", "np.fft.fft2(a)")
for call in ("random(100_000)", "standard_normal(100_000)", "integers(0, 1000, 100_000)", "exponential(size=100_000)", "gamma(2.5, size=100_000)", "poisson(5.0, 100_000)",
             "binomial(100, 0.3, 100_000)", "permutation(100_000)", "choice(100_000, 1000)", "random()", "normal(0.0, 1.0)"):
    case(f"Generator.{call}", "", f"rng.{call}")
case("RandomState.randn(100k)", "r = np.random.RandomState(1)", "r.randn(100_000)")
case("polyval 1000", "c = rng.random(10); x = rng.random(1000)", "np.polynomial.polynomial.polyval(x, c)")
case("polyfit 1000", "x = rng.random(1000); y = x**2", "np.polyfit(x, y, 3)")

# Scalars
case("float64 + float64", "x = np.float64(1.5); y = np.float64(2.5)", "x + y")
case("int64 * int", "x = np.int64(3)", "x * 4")
case("float64 < float", "x = np.float64(3)", "x < 4.0")
case("float64(str)", "", "np.float64('1.5')")
case("dtype('f8')", "", "np.dtype('f8')")
case("dtype structured", "", "np.dtype([('a', 'i4'), ('b', 'f8', (2,))])")
case("result_type", "a = np.dtype('i4'); b = np.dtype('f4')", "np.result_type(a, b)")

# Strings, dates, text
STRINGS = "a = rng.integers(0, 1 << 30, 10_000).astype('U10'); b = a.copy()"
case("U10 == U10 10k", STRINGS, "a == b")
case("strings.add 10k", STRINGS, "np.strings.add(a, b)")
case("strings.find 10k", STRINGS, "np.strings.find(a, '12')")
case("strings.upper 10k", STRINGS, "np.strings.upper(a)")
case("StringDType add 10k", STRINGS + "; a = a.astype('T'); b = b.astype('T')", "a + b")
case("datetime64 - datetime64 100k", "a = np.arange('2000', '2200', dtype='M8[h]')[:100_000]", "a - a[0]")
case("datetime64 astype 100k", "a = np.arange('2000', '2200', dtype='M8[h]')[:100_000]", "a.astype('M8[D]')")
for name, n in [("1k", 1000), ("1M", 1_000_000)]:
    times = f"i = rng.integers(0, 10**9, {n}); d = i.astype('M8[s]'); t = i.astype('m8[s]'); q = i % 97 + 1; t2 = q.astype('m8[s]')"
    for statement in ["d + t", "d - d", "t * q", "t * 1.5", "t // 7", "t // q", "t / t2", "t // t2", "t % t2", "np.divmod(t, t2)", "d < d[::-1]",
                      "np.maximum(d, d[::-1])", "np.isnat(d)", "abs(t)", "t.sum()", "d.max()", "np.sort(d)", "d.astype('M8[ms]')",
                      "d.astype('M8[D]')", "d.astype('M8[M]')", "d.astype('i8')", "i.astype('m8[s]')", "t + t2.astype('m8[ms]')",
                      "np.arange(d[0], d[0] + i.size)"]:
        case(f"times {name}: {statement}", times, statement)
times = "d = rng.integers(0, 10**9, 10_000).astype('M8[s]'); s = d.astype('U'); b = d.astype('S'); t = d.astype('i8').astype('m8[s]'); ts = t.astype('U'); "
for statement in ["d.astype('U')", "d.astype('S')", "s.astype('M8[s]')", "b.astype('M8[s]')", "s.astype('M8')", "t.astype('U')", "ts.astype('m8[s]')"]:
    case(f"times 10k: {statement}", times + "ts = t.astype('i8').astype('U')", statement)
case("datetime64(str)", "", "np.datetime64('2020-01-02T03:04:05')")
case("str(10x10)", "a = rng.random((10, 10))", "str(a)")
case("repr(float64)", "x = np.float64(0.1)", "repr(x)")
case("loadtxt 1000x5", "import io; s = io.StringIO(); np.savetxt(s, rng.random((1000, 5))); t = s.getvalue()", "np.loadtxt(io.StringIO(t))")
case("savetxt 1000x5", "import io; a = rng.random((1000, 5))", "np.savetxt(io.StringIO(), a)")
case("save/load 1m", "import io; a = rng.random(1_000_000)", "f = io.BytesIO(); np.save(f, a); f.seek(0); np.load(f)")
case("frombuffer", "x = bytes(8000)", "np.frombuffer(x)")
case("masked add 10k", "a = np.ma.masked_less(rng.random(10_000), 0.5)", "a + a")
