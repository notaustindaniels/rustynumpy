"""What ufuncs do with floating point errors. Every line runs with both libraries."""

from conftest import lines, same, same_line

SETUP = r"""
def run(f, **kwargs):
    import contextlib, io
    seen = []
    class Log:
        def write(self, text): seen.append(text)
    kwargs = {k: {"C": lambda *a: seen.append(a), "L": Log()}.get(v, v) for k, v in kwargs.items()}
    text = io.StringIO()
    with contextlib.redirect_stdout(text), np.errstate(**kwargs):
        try:
            r = f()
        except Exception as e:
            r = (type(e).__name__, str(e))
    return (r, seen, text.getvalue())
big = np.zeros(3) + 1.7e308
""".strip("\n")


@lines(r"""
run(lambda: np.sqrt(-1.0))
run(lambda: np.sqrt(-1.0),all='ignore')
run(lambda: np.sqrt(-1.0),invalid='raise')
run(lambda: np.sqrt([-1.0,2]),invalid='raise')
run(lambda: np.sqrt([-1.0,2]),invalid='call',call='C')
run(lambda: np.sqrt([-1.0,2]),invalid='log',call='L')
run(lambda: np.sqrt([-1.0,2]),invalid='call')
run(lambda: np.sqrt([-1.0,2]),divide='raise')
run(lambda: np.sqrt([-1.0,2]),all='print')
run(lambda: np.log(0.0))
run(lambda: np.log(0.0),divide='raise')
run(lambda: np.log([0.0,-1.0]))
run(lambda: np.log([0.0,-1.0]),divide='raise')
run(lambda: np.log([0.0,-1.0]),all='raise')
run(lambda: np.log([0.0,-1.0]),divide='call',invalid='call',call='C')
run(lambda: np.exp(1000.0))
run(lambda: np.exp(1000.0),over='raise')
run(lambda: np.exp(-1000.0))
run(lambda: np.exp(-1000.0),under='warn')
run(lambda: np.exp(-1000.0),under='raise')
run(lambda: np.add(big,big))
run(lambda: np.add(big,big),over='raise')
run(lambda: big+big,over='raise')
run(lambda: np.add(big,big),over='call',call='C')
run(lambda: np.add.reduce(big))
run(lambda: np.add.reduce(big),over='raise')
run(lambda: np.add.reduce(big),over='call',call='C')
run(lambda: np.add.accumulate(big))
run(lambda: np.add.accumulate(big),over='raise')
run(lambda: np.add.reduceat(big,[0]))
run(lambda: np.add.reduceat(big,[0]),over='raise')
run(lambda: np.add.outer(big,big),over='raise')
run(lambda: np.remainder.accumulate(np.array([0,7,1,0,0],'u1'),out=np.zeros(5,'?')))
run(lambda: np.remainder.accumulate(np.array([0,7,1,0,0],'u1'),out=np.zeros(5,'i4')))
run(lambda: np.remainder.accumulate(np.array([0,7,1,0,0]),out=np.zeros(5,'>i8')))
run(lambda: np.remainder.reduceat(np.array([63,-0.0,7]),[0],out=np.zeros(1,'?')))
run(lambda: np.multiply(1e200,1e200),over='raise')
run(lambda: np.add(np.zeros(2,'f4'),1e40),over='raise')
run(lambda: np.sqrt(np.array([1e300]),dtype='f4',casting='unsafe'),over='raise')
run(lambda: np.modf(float('inf')),all='raise')
run(lambda: np.frexp(float('nan')),all='raise')
run(lambda: np.sqrt([-1.0,2],out=np.zeros(2)),invalid='raise')
run(lambda: np.sqrt([-1.0,2],where=[False,True],out=np.zeros(2)),invalid='raise')
run(lambda: np.sqrt(np.zeros(0)-1),invalid='raise')
run(lambda: np.arcsin(2.0),invalid='raise')
run(lambda: np.sqrt([-1.0,2]),invalid='bad')
run(lambda: np.array([1e-40,1],'f4'),under='raise')
run(lambda: np.array(1e-40,'f2'),under='raise')
run(lambda: np.array([[1e-40j]],'F'),under='raise')
run(lambda: np.array([1e-40,1e40],'f4'),all='raise')
run(lambda: np.array([1e-40,1]).astype('f4'),under='raise')
run(lambda: np.sqrt(np.zeros(20000,'f4')-1,dtype='f8')[0],invalid='warn')
""")
def test_errstate(line, late):
    same_line(SETUP + "\n;; " + line, late)


@lines(r"""
a=np.zeros(2)-1;; np.sqrt.at(a,[0,1]);; a
""")
def test_at(line, late):
    same_line(line, late)


def test_warnings_as_errors():
    def run():
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = np.zeros(2)
            try:
                np.sqrt([-1.0, 4], out=out)
            except RuntimeWarning as e:
                return str(e), out.tolist()

    same(run)
