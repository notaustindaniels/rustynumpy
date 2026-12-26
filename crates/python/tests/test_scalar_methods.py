"""Attributes and methods of scalars."""

import pytest

from conftest import lines, same_items, same_line

VALUES = """np.bool(True)|np.int8(-5)|np.uint8(200)|np.int16(-300)|np.uint16(5)|np.int32(7)|np.uint32(9)|np.int64(-2**63)
|np.uint64(2**64-1)|np.longlong(5)|np.ulonglong(5)|np.float16(1.5)|np.float32(0.1)|np.float64(-2.75)|np.longdouble(1.5)
|np.complex64(1+2j)|np.complex128(1.5-2j)|np.clongdouble(1+2j)|np.bytes_(b'abc')|np.str_('añb')|np.str_('')|np.void(b'abc')
|np.array((1,2.5),'i4,f8')[()]|np.datetime64('2020-02-03','D')|np.timedelta64(5,'h')|np.datetime64('NaT')|np.float64('nan')
""".replace("\n", "").strip("|").split("|")

EXPRESSIONS = """x.dtype|x.shape|x.ndim|x.size|x.itemsize|x.nbytes|x.strides|x.data|x.flags|x.T|x.real|x.imag|x.base|x.device|x.flat
|x.__array_priority__|x.__array_interface__.keys()|sorted(x.__array_interface__)|x.__array_interface__['typestr']|x.__array_struct__.__class__
|x.item()|x.item(0)|x.item(-1)|x.item(1)|x.item(())|x.item((0,))|x.item(0,0)|x.item('a')|x.item(k=1)|x.tolist()|x.tobytes()|x.tobytes('F')|x.dumps().__class__
|x.all()|x.any()|x.argmax()|x.argmin()|x.argsort()|x.astype('f4')|x.astype('S5')|x.astype(object)|x.byteswap()|x.byteswap(True)|x.byteswap(inplace=True)
|x.choose([1,2])|x.clip(0,1)|x.compress([True])|x.conj()|x.conjugate()|x.copy()|x.copy('F')|x.cumprod()|x.cumsum()|x.diagonal()|x.fill(0)|x.flatten()|x.getfield('i1')
|x.max()|x.min()|x.mean()|x.nonzero()|x.prod()|x.ptp()|x.put(0,1)|x.ravel()|x.repeat(2)|x.reshape(1)|x.reshape((1,1))|x.reshape(-1)|x.reshape()|x.resize(3)|x.resize(1)|x.round()
|x.searchsorted(1)|x.setfield(1,'i1')|x.setflags()|x.setflags(write=False)|x.setflags(write=True)|x.sort()|x.squeeze()|x.std()|x.sum()|x.swapaxes(0,1)|x.take(0)|x.take([0,0])|x.trace()
|x.transpose()|x.var()|x.view()|x.view('V1')|x.view('i1')|x.view(x.dtype)|x.newbyteorder()|x.itemset(1)|x.to_device('cpu')|x.to_device('gpu')|x.__array_namespace__().__name__
|x.__array__()|x.__array__('f8')|x.__array__(object)|x.__array_wrap__(np.arange(2))|x.__array_wrap__(np.array(2))|x.__array_wrap__(5)|x.__array_wrap__()
|x.__copy__()|x.__deepcopy__({})|x.__deepcopy__()|x.__sizeof__()|x.__setstate__(5)|x.__reduce__()|bool(x)|int(x)|float(x)|complex(x)|hash(x)==hash(x)|len(x)|iter(x)|[*x]
|x[()]|x[...]|x[0]|x[None]|x['a']|x[1:]|x['f0']|x[np.newaxis,...]|x.__getitem__(())|abs(x)|-x|+x|~x|x==x|x!=x|x<x|x<=x|x==None|x!=None|x=='a'|x<None|x==[1,2]|x is x
|round(x)|round(x,1)|round(x,None)|round(x,-1)|x.__round__()|x.__round__(ndigits=1)|x.__index__()|[0,1,2][x]|x.is_integer()|x.as_integer_ratio()|x.bit_count()|x.numerator|x.denominator|x.__complex__()
|format(x)|format(x,'10')|format(x,'.3f')|format(x,'d')|format(x,'>8s')|format(x,'e')|'%s'%x|'%d'%x|'%r'%x|str(x)|repr(x)|f'{x}'|f'{x!r:>5}'|x.__format__()|x.__format__(1)
|memoryview(x)|memoryview(x).nbytes|bytes(x)|x.dtype=1|x.real=1|x.nope|setattr(x,'shape',1)|setattr(x,'nope',1)|dir(x)==dir(type(x))
|np.array(x)|np.array([x,x])|np.array(x,'O')|x.__class__.__name__|sorted([x,x])==[x,x]|{x:1}[x]|x.max(axis=0)|x.sum(axis=None)|x.sum(axis=1)|x.sum(keepdims=True)|x.sum(dtype='f4')
|x.cumsum(axis=0)|x.any(axis=0)|x.reshape(1,order='F')|x.reshape(1,x=2)|x.astype()|x.astype('foo')|x.mean(dtype='c16')|x.squeeze(axis=0)|x.transpose(0)|x.ravel('F')|x.flatten('X')
""".replace("\n", "").strip("|").split("|")


@pytest.mark.parametrize("expression", EXPRESSIONS)
def test_expression(expression):
    def evaluate(values, expression):
        from shown import observe

        def run(value):
            x = eval(value, {"np": np})
            try:
                code = compile(expression, "test", "eval")
            except SyntaxError:
                code = compile(expression, "test", "exec")
            return eval(code, {"x": x, "np": np})

        return [(v, observe(run, v)) for v in values]

    values = VALUES
    if "sizeof" in expression:
        values = [v for v in values if "np.void" not in v and "i4,f8" not in v]
    if any(name in expression for name in ("data", "size", "bytes", "typestr", "'f8'", "byteswap", "memoryview", "reduce")):
        # The memory of `longdouble` is another one.
        values = [v for v in values if "longdouble" not in v]
    if "choose" in expression:
        # The message has its name.
        values = [v for v in values if "longdouble" not in v]
    same_items(evaluate, values, expression)


@lines(r"""
x=np.array((1,2.5),'i4,f8')[()];; x[2]
x=np.array((1,2.5),'i4,f8')[()];; x[-3]
x=np.array((1,2.5),'i4,f8')[()];; x['nope']
x=np.array((1,2.5),'i4,f8')[()];; x[1.5]
x=np.array((1,2.5),'i4,f8')[()];; x['f0']=7;; x, x.item(), len(x), list(x), tuple(x), bool(x), hash(x) if 0 else None
x=np.array((1,2.5),'i4,f8')[()];; x[1]=7;; x
x=np.array((1,2.5),'i4,f8')[()];; x[5]=7
x=np.array((1,2.5),'i4,f8')[()];; x['z']=7
x=np.array((1,2.5),'i4,f8')[()];; x['f0']='a'
x=np.array((1,2.5),'i4,f8')[()];; del x['f0']
x=np.array((1,2.5),'i4,f8')[()];; x[...]=(3,4);; x
x=np.array((1,2.5),'i4,f8')[()];; x[()]=(3,4);; x
a=np.zeros(2,'i4,f8');; x=a[1];; x['f0']=9;; a, x.base is a, x.flags
a=np.zeros(2,'i4,f8');; a.flags.writeable=False;; x=a[1];; x.flags, hash(x)==hash(x)
a=np.zeros(2,'i4,f8');; a.flags.writeable=False;; x=a[1];; x['f0']=9
a=np.zeros(2,'i4,f8');; hash(a[1])
a=np.zeros(2,'i4,(2,)f8');; x=a[1];; x['f1'][0]=5;; a
a=np.zeros(2,[('a','O'),('b','S3')]);; x=a[1];; x['a']=[1];; x['b']=b'zz';; a, x
a=np.zeros(2,[('a',[('b','i4')])]);; x=a[1];; x['a']['b']=5;; a, x['a'], x['a']['b']
x=np.void(b'abcd');; x[0]
x=np.void(b'abcd');; len(x)
x=np.void(b'abcd');; x[0]=1
x=np.void(b'abcd');; x['a']
x=np.void(b'abcd');; x[()], x[...], x.base, x.dtype, x.flags, x.item(), hash(x)==hash(b'abcd')
x=np.void(b'abcd');; x.getfield('i2'), x.getfield('i1',2), x.getfield('S2',offset=1)
x=np.void(b'abcd');; x.getfield('i8')
x=np.void(b'abcd');; x.setfield(5,'i1',1);; x
x=np.void(b'abcd');; x.setfield(5,'i8')
x=np.void(b'abcd');; x.setfield(5)
x=np.array((1,2.5),'i4,f8')[()];; x.setfield(5,'i4');; x
x=np.array((1,2.5),'i4,f8')[()];; x.dtype=np.dtype('i4,f8')
x=np.array((1,2.5),'i4,f8')[()];; x==np.array((1,2.5),'i4,f8')[()], x!=x, x==5
x=np.array((1,2.5),'i4,f8')[()];; x<x
x=np.array((1,2.5),'i4,f8')[()];; import copy;; y=copy.copy(x);; y['f0']=3;; x,y, copy.deepcopy(x)
x=np.array((1,2.5),'i4,f8')[()];; x.view('V12'), x.view('V4,f8'), x.astype('f8,i4'), x.tobytes(), memoryview(x).format
x=np.array((1,2.5),'i4,f8')[()];; np.array(x), np.array([x,x]), np.array(x) is x
class V(np.void): pass;; a=np.zeros(2,np.dtype((V,'i4,f8')));; type(a[0]).__name__, a[0]['f0'], a[0]
np.str_('abc').upper(), type(np.str_('abc').upper()).__name__, np.str_('a')+'b', np.str_('a')+np.str_('b'), np.str_('ab')*2, 'x' in np.str_('xy')
np.str_('abc')[1], np.str_('abc')[::-1], len(np.str_('abc')), [*np.str_('ab')], np.str_('abc')=='abc', np.str_('abc')<'abd', {'abc':1}[np.str_('abc')]
np.bytes_(b'abc')[1], np.bytes_(b'abc')[1:], np.bytes_(b'a')+b'b', np.bytes_(b'ab')*2, np.bytes_(b'a')==b'a', np.bytes_(b'a')==np.bytes_(b'a'), {b'a':1}[np.bytes_(b'a')]
np.str_('a')+1
np.str_('%s!')%5, np.bytes_(b'%d')%5
[hash(np.str_(s))==hash(s) for s in ('','a','é')], [hash(np.bytes_(s))==hash(s) for s in (b'',b'a')]
[hash(np.int64(i))==hash(i) for i in (0,1,-1,2**61-1,2**62,-2**63)], hash(np.uint64(2**64-1))==hash(2**64-1), hash(np.int8(-1))
[hash(np.float64(i))==hash(i) for i in (0.0,-0.0,1.5,float('inf'),1e300)], hash(np.float32(0.5))==hash(0.5), hash(np.complex64(1+2j))==hash(1+2j), hash(np.float16(1.5))==hash(1.5), hash(np.complex128(1j))==hash(1j)
hash(np.bool(1)), hash(np.bool(0)), hash(np.longdouble(1.5))==hash(1.5), hash(np.clongdouble(1.5+1j))==hash(1.5+1j)
hash(np.float64('nan'))==hash(np.float64('nan')), hash(float('nan'))==0
hash(np.datetime64('2020-01-01'))==hash(np.datetime64('2020-01-01T00','h')), hash(np.timedelta64(1,'D'))==hash(np.timedelta64(24,'h')), hash(np.datetime64('NaT'))==hash(np.datetime64('NaT'))
hash(np.timedelta64(1,'Y'))==hash(np.timedelta64(12,'M')), hash(np.timedelta64(5)), hash(np.datetime64(5,'Y'))==hash(np.datetime64('1975-01','M'))
import pickle;; [pickle.loads(pickle.dumps(x,p)) for p in range(6) for x in (np.float64(1.5), np.int8(3), np.str_('ab'), np.bytes_(b'ab'), np.bool(1), np.datetime64('2020-01-01'), np.timedelta64(5,'10s'), np.void(b'abc'), np.array((1,2.5),'i4,f8')[()], np.complex64(1+2j))]
import pickle;; pickle.dumps(np.float64(1.5),2), pickle.dumps(np.str_('ab'),4), np.float64(1.5).dumps(), np.void(b'ab').dumps()
np._core.multiarray.scalar(np.dtype('i4'), b'\1\0\0\0'), np._core.multiarray.scalar(np.dtype('i4')), np._core.multiarray.scalar(np.dtype('O'), [1])
np._core.multiarray.scalar(np.dtype('i4'), b'\1\0')
np._core.multiarray.scalar(np.dtype('i4'), 'abcd')
np._core.multiarray.scalar(np.dtype('i4'), 5)
np._core.multiarray.scalar(5)
np._core.multiarray.scalar(np.dtype('i4'), '\1\0\0\xff')
np._core.multiarray.scalar(np.dtype('i4,O'), b'abcdabcdabcd')
np._core.multiarray.scalar(np.dtype('i4,O'), np.void((1,'a'),'i4,O')) if 0 else None
np._core.multiarray.scalar(np.dtype('S3'), b'ab\0'), np._core.multiarray.scalar(np.dtype('>i4'), b'\0\0\0\1')
np._core.multiarray.scalar(dtype=np.dtype('i4'), obj=b'\1\0\0\0')
import io;; f=io.BytesIO();; np.float64(1.5).dump(f);; f.getvalue()
np.float64(2.5).tofile('x.bin');; open('x.bin','rb').read()
np.float32(2).__array_struct__.__class__.__name__, np.int8(3).__array_interface__['shape'], np.float64(1).__array_interface__['descr']
x=np.float64(1.5);; memoryview(x)[()], memoryview(np.int16(3)).format, memoryview(np.complex64(1)).format, memoryview(np.bool(1)).format
x=np.str_('añ');; m=memoryview(x);; m.format, m.shape, m.itemsize, bytes(m), m.readonly
x=np.datetime64('2020');; m=memoryview(x);; m.format, m.shape, m.itemsize, m.readonly
import struct;; memoryview(np.void(b'abc')).format, memoryview(np.float16(2)).format
[x.is_integer() for x in (np.float64(1), np.float64(1.5), np.float32('inf'), np.float16('nan'), np.int8(3))]
[x.as_integer_ratio() for x in (np.float64(1.5), np.float32(0.1), np.float16(-2.5), np.longdouble(0.25), np.float64(0), np.float64(1e300), np.float64(5e-324))]
np.float64('nan').as_integer_ratio()
np.float32('-inf').as_integer_ratio()
[x.bit_count() for x in (np.int8(-1), np.uint8(255), np.int64(-2**63), np.uint64(2**64-1), np.int16(5))], type(np.int64(5).bit_count()).__name__
[round(np.float64(x),n) for x in (2.5, 0.05, 1e20, -1.55) for n in (0,1,2,-1)], [round(np.float64(x)) for x in (2.5,3.5,-0.5)]
round(np.float64('nan'))
round(np.float32('inf'))
round(np.complex64(1.25+1j)), round(np.complex64(1.26+1j),1)
[round(np.int8(x),n) for x in (15,25,-15,127) for n in (0,-1,-2,1)], type(round(np.int8(5))).__name__, type(round(np.int8(5),0)).__name__
np.float64(1.5).__round__(1,2)
np.float64(1.5).real, np.float64(1.5).imag, np.complex64(1+2j).real, np.complex64(1+2j).imag, np.int8(3).imag, np.bool(1).real, np.str_('a').real
np.str_('a').imag
np.int8(5).numerator, np.int8(5).denominator, np.uint64(5).denominator
np.int8(1).setflags(write=True)
np.float64(1.5).item.__self__, np.float64.item(np.float64(2)), np.generic.item(5)
np.generic.sum(np.int8(3)), np.generic.__add__(np.int8(3), 4), np.generic.dtype.__get__(np.int8(1))
np.generic.__format__(np.int8(3),'05d')

# late: needs Y4
x=np.zeros(1,[('b','i4')])[0];; x['b']=x

# late: needs F-object
import pickle;; pickle.loads(pickle.dumps(np.bool(1))) is np.True_, pickle.loads(pickle.dumps(np.void((1,'a'),'i4,O')))

# late: needs Y6
x=np.array((1,2.5),'i4,f8')[()];; x['f0'], x['f1'], x[0], x[1], x[-1], x[['f0']], x[()], x[...]
np.float64(1.5).flat[0], list(np.float64(1.5).flat)

# late: needs W-strings
np.str_('a')==1, np.str_('1')==1, np.str_('a')==None, np.str_('a')!=np.array(['a','b'])

a=np.array([3,4]);; np.int64(1).searchsorted(a)
""")
def test_line(line, late, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    same_line(line, late)


def test_scalar_without_size():
    """NumPy sets the size of the given dtype to 1, so that afterwards `np.dtype('S5')` is `S1`."""
    from conftest import np

    scalar = np()._core.multiarray.scalar
    dtype = np().dtype
    assert repr(scalar(dtype("S0"))) == "np.bytes_(b'')"
    assert repr(scalar(dtype("U0"))) == "np.str_('')"
    assert scalar(dtype("V0")).tobytes() == b"\0"
    assert [dtype(c).itemsize for c in "SUV"] == [0, 0, 0]
