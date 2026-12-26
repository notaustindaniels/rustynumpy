"""Methods that convert elements or get at their bytes. Every line runs with both libraries."""

from conftest import lines, same_line


@lines(r"""
np.array([1,2]).__copy__('F')
np.array([1,2]).__copy__(1)
np.arange(3).view(dtype='f4', type=np.ndarray)
np.arange(3).view(None)
np.arange(3).view()
np.arange(3).view('V3')
np.arange(4,dtype='i1').view('V3')
np.arange(4,dtype='i1').view([('a','i1'),('b','i1')])
np.arange(0).view('i4')
np.zeros((3,0)).view('i4')
np.zeros((0,3),'i4').view('i8')
np.arange(4).view('S')
np.arange(4).view('U')
np.array(['a','b']).view('U0')
np.zeros(3,'O').view('i8')
np.zeros(3,'O').view('O')
np.zeros(3,[('a','O')]).view('O')
np.arange(3).astype('i4',order='Z')
np.arange(3).astype(int,copy=2)
np.arange(3).astype(copy=True,dtype='f4')
np.arange(3).astype('f4',subok=None)
np.arange(3).astype('bogus')
np.arange(3).astype([('a','i4'),('b','f4')])
np.zeros(2,[('a','i4'),('b','f4')]).astype('i4')
np.array([1.5,np.array(2.)[()]]).astype('i4')
np.array([1e20,-1e20]).astype('i4')
np.array([1j]).astype('f8')
np.array([1j]).astype('f8',casting='same_kind')
np.array(['1','x']).astype('i4')
np.array(['1','2.5']).astype('f4')
np.array(['a',5]).astype('U')
np.arange(300,302).astype('i1')
np.arange(3).astype('?')
np.arange(6).item(True)
np.arange(6).item(1.5)
np.arange(6).item((1,))
np.arange(6).item(((1,),))
np.arange(6).item(-7)
np.arange(6).item(None)
np.array(5).item()
np.array(5).item(())
np.array(5).item(0)
np.array(5).item(1)
np.array([5]).item()
np.zeros((2,2)).item(0)
np.zeros((2,2)).item(4)
np.zeros((2,2)).item(0,2)
np.zeros((2,2)).item(0,-3)
np.zeros(2,[('a','i4'),('b','S3')]).item(0)
np.zeros(2,[('a','i4'),('b','S3',2)]).item(0)
np.zeros(2,'V3').item(0)
np.zeros(2,'V3').tolist()
np.zeros(2,[('a','i4'),('b','S3')]).tolist()
np.array(['ab','c'],'S3').tolist()
np.array(['ab','c'],'U3').tolist()
np.array([1.5,2],'f2').tolist()
np.array([True,False]).tolist()
np.array(b'a\x00b').item()
np.array(None).tolist()
np.zeros((2,0,3)).tolist()
np.array([1,'a',None],'O').tolist()
np.arange(6).fill()
np.arange(6).fill(1,2)
a=np.zeros(3,'S2');; a.fill('abc');; a
a=np.zeros(3,'i4');; a.fill(np.arange(3));; a
a=np.zeros(3,'i4');; a.fill(np.array([7]));; a
a=np.zeros(3,'i4');; a.fill(None);; a
a=np.zeros(3,'i4');; a.fill(2.9);; a
a=np.zeros(3,'i4');; a.fill(1e30);; a
a=np.zeros(3,'i1');; a.fill(1000);; a
a=np.zeros(3,'O');; a.fill(np.arange(3));; a
a=np.zeros(3,[('a','i4'),('b','f4')]);; a.fill((1,2));; a
a=np.zeros(3,[('a','i4'),('b','f4')]);; a.fill(3);; a
np.arange(6).setfield(1)
np.arange(6).setfield([1,2],'i4')
np.arange(6).getfield()
np.arange(6).getfield('O')
np.zeros(3,'O').getfield('i4')
np.arange(6).getfield('i4',offset=4)
np.zeros(3,[('a','i4'),('b','f4')]).getfield('f4',4)
np.arange(6).byteswap(inplace=1)
np.array(['ab']).byteswap()
np.zeros(3,'O').byteswap()
np.zeros(1,[('a','i4'),('b','f4')]).byteswap()
a=np.arange(6);; a._set_dtype('f8');; a
a=np.arange(6);; a._set_shape((3,2));; a
isinstance(np.arange(3), __import__('collections.abc').abc.Sequence)
sorted(np.array([3,1,2]).tolist())
np.arange(6).tolist()
np.arange(6).item(3)
np.arange(6).item()
np.arange(6).item(8)
np.arange(6).item('a')
np.arange(6).tobytes()
np.arange(6).tobytes(order='A')
np.arange(6).tobytes(5)
np.arange(6).astype('f4')
np.arange(6).astype('S')
np.arange(6).astype('U3')
np.arange(6.).astype('i4',casting='safe')
np.arange(6.).astype('i4',casting='bogus')
np.arange(6).astype('i8',copy=False)
np.arange(6).astype()
np.arange(6).astype('i4','K','unsafe',True,True,1)
np.arange(6).view('f8')
np.arange(6).view('i4')
np.arange(6,dtype='i4').view('i8')
np.arange(5,dtype='i4').view('i8')
np.array(5).view('i4')
np.arange(6).view('O')
np.arange(6).view(int,int)
np.arange(6).view(type=5)
np.arange(6).copy('F')
np.arange(6).byteswap()
np.arange(6).byteswap(True)
a=np.arange(6);; a.fill(3);; a
a=np.arange(6);; a.fill('x');; a
a=np.arange(6);; a.fill([1]);; a
a=np.arange(6);; a.fill([1,2]);; a
a=np.zeros(2,'O');; a.fill([1,2]);; a
np.arange(6).getfield('i4',4)
np.arange(6).getfield('i4',6)
np.arange(6).getfield('i4',-1)
a=np.arange(6);; a.setfield(9,'i4',4);; a
np.array(5).view('S8')
np.arange(4,dtype='S')
import io;; f=io.BytesIO();; np.arange(3).tofile(f)
import tempfile;; f=tempfile.TemporaryFile();; np.arange(3).tofile(f);; f.write(b'x');; f.seek(0);; r=f.read();; f.close();; r
import tempfile;; f=tempfile.TemporaryFile();; f.write(b'x');; np.arange(3).tofile(f, sep=',');; f.write(b'x');; f.seek(0);; r=f.read();; f.close();; r
import tempfile;; f=tempfile.TemporaryFile();; np.arange(3).tofile(f, sep=',', format='%04d');; f.seek(0);; r=f.read();; f.close();; r
import tempfile;; f=tempfile.TemporaryFile();; np.arange(3).tofile(f, sep=',', format='%s%s') if False else 0;; f.seek(0);; r=f.read();; f.close();; r
np.array([None]).tofile('rustynumpy-test.bin')
np.arange(3).tofile('rustynumpy-test.bin');; open('rustynumpy-test.bin','rb').read()
np.arange(3).tofile('/nonexistent/x.bin')
np.arange(3).tofile()
np.arange(3).nonzero(1)
np.arange(4).sort(kind='q',stable=True)
np.arange(4).sort(kind='bogus')
np.arange(4).sort(order='a')
np.arange(4).partition(2,kind='x')
np.arange(4).searchsorted(2,'x')
np.arange(4).choose()
np.arange(4).dot(np.arange(4),5)
np.arange(4).getfield('S',2).tobytes()
np.arange(4).getfield('U',2).tobytes('F')
a=np.zeros(2,[('y','(2,)i2')]);; b=a.tolist()[0][0];; b[0]=7;; (b.base is a, b.flags, a)
a=np.zeros(2,[('y','(2,)i2')]);; a.flags.writeable=False;; b=a.item(1)[0];; (b.base is a, b.flags)
a=np.zeros(4,[('b','i1'),('z',[('q','(2,2)f4'),('n','i4')])]);; b=a[::2].tolist()[1];; (b, b[1][0].base is a, b[1][0].flags)
class S(np.ndarray): pass;; a=np.zeros(4,[('y','(2,)i4')]).view(S);; b=a.item(1);; (type(b[0]).__name__, type(b[0].base).__name__)

np.array([None]).astype('f4')
np.array([None]).astype('i4')
np.array(['a',None]).astype('S')

np.arange(3).astype('M8[s]')
np.arange(3).astype('m8[s]')

# late: needs Y3 (Y3 is there, but the methods that pick elements are not)
np.arange(3).take([1,2])
np.arange(3).put([1],[2])
np.arange(3).repeat(2)
np.arange(3).nonzero()
np.arange(4).compress([1,0,1])

# late: needs Y3 (Y3 is there, but the method dot is not)
np.arange(4).dot(np.arange(4))

np.arange(4).searchsorted(2)

np.arange(4).argsort()
np.arange(4).partition(2)
a=np.array([3,1,2]);; a.sort();; a
a=np.array([[3,1],[2,9]]);; a.sort(0);; a
a=np.array([[3,1],[2,9]]);; a.sort(axis=2);; a
a=np.array([3.,float('nan'),2]);; a.sort(descending=True);; a
a=np.array([3,1,2]);; a.sort(kind='stable',stable=True)
a=np.array([3,1,2]);; a.sort(kind='x')
a=np.array([3,1,2]);; a.sort(order='f')
a=np.array([3,1,2]);; a.flags.writeable=False;; a.sort()
a=np.array([3,1,2]);; a.flags.writeable=False;; a.sort(1)
a=np.array([3,1,2]);; a.flags._warn_on_write=True;; a.sort();; a.sort();; a
a=np.array([(2,1),(1,3),(1,2)],'i4,i4');; a.sort();; a
a=np.array([(2,1),(1,3),(1,2)],'i4,i4');; a.sort(order='f1');; a
a=np.array([(2,1),(1,3),(1,2)],'i4,i4');; a.sort(order=['f1','f0']);; a
a=np.array([(2,1),(1,3),(1,2)],'i4,i4');; a.sort(order='g')
a=np.array([(2,1),(1,3),(1,2)],'i4,i4');; a.sort(order=['f0','f0'])
np.array([(2,1),(1,3),(1,2)],'i4,i4').argsort(order='f1')
np.array([(2,1),(1,3),(1,2)],'i4,i4').argpartition(1,order='f1')
np.array([[3,1],[2,9]]).argsort(axis=None)
np.array([[3,1],[2,9]]).argsort(0,'stable')
np.array(5).argsort()
np.array(5).sort()
class S(np.ndarray): pass;; np.array([3,1,2]).view(S).argsort()
class S(np.ndarray): pass;; np.array([3,1,2]).view(S).argpartition(1)
class S(np.ndarray): pass;; np.array([1,2,3]).view(S).searchsorted([2,3])
a=np.array([3,1,2,0]);; a.partition([1,-1]);; a
a=np.array([3,1,2,0]);; a.partition(4)
a=np.array([3,1,2,0]);; a.partition(1.5)
a=np.array([3,1,2,0]);; a.partition([[1]])
a=np.array([3,1,2,0]);; a.partition(np.array([[1]]))
a=np.array([3,1,2,0]);; a.partition(1,kind='x')
np.array([3,1,2,0]).argpartition(2)
np.array([[3,1],[2,0]]).argpartition(2,axis=None)
np.arange(4).searchsorted([2,9,-1],side='right')
np.arange(4).searchsorted([2.5,0],'left')
np.array([3,1,2]).searchsorted([1,2],sorter=[1,2,0])
np.array([3,1,2]).searchsorted([1,2],sorter=[1,2])
np.array([3,1,2]).searchsorted([1,2],sorter=[1.,2,0])
np.array([3,1,2]).searchsorted([1,2],sorter=[1,2,9])
np.arange(4).searchsorted([1],side='x')

a=np.zeros(2,[('o','O'),('b','i4'),('c','i4')]);; b=a[['b','c']];; b.view((np.record,b.dtype)).dtype, b.view(b.dtype).base is b
a=np.zeros(2,[('o','O'),('b','i4'),('c','i4')]).view(np.recarray);; a[0][['b','c']], a[['b','c']]
a=np.zeros(2,[('o','O'),('b','i4'),('c','i4')]);; b=a[['b','c']];; b.view('V16')
a=np.zeros(2,[('o','O'),('b','i4'),('c','i4')]);; b=a[['b','c']];; b[0]=(1,2);; b.view(b.dtype)[1]=(3,4);; a
a=np.zeros(4,[('o','O'),('b','i4'),('c','i4')]);; b=a[['b','c']];; b[1:], b[::-1], b[2]
a=np.zeros(4,[('o','O'),('b','i4'),('c','i4')]);; b=a[['b','c']];; b.reshape(2,2).T, b.reshape(2,2).ravel(), b[None], b.swapaxes(0,0)
a=np.zeros(4,[('o','O'),('b','i4'),('c','i4')]);; a['o']=['x','y','z','w'];; b=a[['b','c']];; b[...]=(5,6);; b[1:]=b[:-1].copy();; a
a=np.zeros(4,[('o','O'),('b','i4'),('c','i4')]);; a['o']=['x','y','z','w'];; b=a[['b','c']];; c=b.copy();; c['b']=9;; b[...]=c;; a
a=np.zeros(4,[('o','O'),('b','i4'),('c','i4')]);; a['o']=['x','y','z','w'];; b=a[['b','c']];; b.fill((1,2));; b.fill(0);; a
a=np.zeros(4,[('o','O'),('b','i4'),('c','i4')]);; a['o']=['x','y','z','w'];; b=a[['b','c']];; b.byteswap(True);; a
a=np.zeros(4,[('o','O'),('b','i4'),('c','i4')]);; a['o']=['x','y','z','w'];; b=a[['b','c']];; b[[0,2]]=b[[1,3]];; b[np.array([True]*4)]=(3,4);; a
a=np.zeros(4,[('o','O'),('b','i4'),('c','i4')]);; b=a[['b','c']];; b[1].view((np.record,b.dtype)), b[1].tolist(), b[1].copy()
a=np.zeros(4,[('o','O'),('b','i4'),('c','i4')]);; b=a[['b','c']];; x=b[1];; x['b']=5;; x[1]=6;; a, x
a=np.zeros(4,[('o','O'),('b','i4'),('c','i4')]);; b=a[['b','c']];; b.getfield(b.dtype), b.getfield('i4',8)
a=np.zeros(4,[('o','O'),('b','i4'),('c','i4')]);; b=a[['b','c']];; b.view('u1').shape
a=np.zeros(4,[('o','O'),('b','i4'),('c','i4')]);; b=a[['b','c']];; b.view([('q','V8'),('b','f4'),('c','u4')]).dtype
a=np.zeros(4,[('o','O'),('b','i4'),('c','i4')]).view(np.recarray);; a[['b','c']].b, a[1:][['c']], a[0].b
a=np.zeros(4,[('o','O'),('b','i4'),('c','i4')]);; a['o']=['x','y','z','w'];; a['b']=[3,1,2,0];; b=a[['b','c']];; b[:]=b[::-1];; a
a=np.zeros(4,[('o','O'),('b','i4'),('c','i4')]);; a['o']=['x','y','z','w'];; a['b']=[3,1,2,0];; b=a[['b','c']];; b[1:]=b[:-1];; a
a=np.zeros(4,[('o','O'),('b','i4'),('c','i4')]);; a['o']=['x','y','z','w'];; b=a[['b','c']];; b[...]=np.ones(4,'i8');; a
a=np.zeros(4,[('o','O'),('b','i4'),('c','i4')]);; a['o']=['x','y','z','w'];; b=a[['b','c']];; b.T.reshape(2,2)[1]=np.ones(2,[('b','i4'),('c','i4')]);; a
a=np.zeros(4,[('o','O'),('b','i4'),('c','i4')]);; a['o']=['x','y','z','w'];; b=a[['b','c']];; x=b[1];; x[...]=(7,8);; a
d=np.dtype('i4,f8');; x=np.zeros(3,d);; y=x.view((np.record,d));; y.dtype.type.__name__, type(y[0]).__name__, y.dtype is x.dtype
d=np.dtype('i4,f8');; x=np.zeros(3,d);; y=x.astype((np.record,d));; y.dtype.type.__name__, type(y[0]).__name__
d=np.dtype('i4,f8');; x=np.zeros(3,(np.record,d));; y=x.view(d);; y.dtype is d, y.dtype.type.__name__, x.view('i4,f8').dtype.type.__name__
d=np.dtype('i1,f8',align=True);; x=np.zeros((),d)[()];; y=x.view((np.record,d));; y.dtype.alignment, y.dtype.type.__name__, type(y).__name__
x=np.zeros(3,'i4');; e=np.dtype('i4',metadata={'a':1});; y=x.view(e);; y.dtype is e, y[1:].dtype is e, y[1:][1:].dtype is e, y.copy().dtype is e
d=np.dtype('i4,f8');; x=np.zeros(3,d);; x.view(d).dtype is d, x[1:].dtype is d, x.copy().dtype is d, x[0].dtype is d, x.view('i4,f8').dtype is d

[float(x) for x in np.array([1.5,2],'g').tolist()]
[complex(x) for x in np.array([1.5,2],'G').tolist()]
type(np.array([1.5,2],'g').tolist()[0]), type(np.array([1.5,2],'G').item(0))
""")
def test_convert(line, late, tmp_path, monkeypatch):
    # Some lines write files.
    monkeypatch.chdir(tmp_path)
    same_line(line, late)


NULL = """class A:
    def __init__(self, shape, read_only):
        self.__array_interface__ = {"data": (0, read_only), "typestr": "f8", "shape": shape, "version": 3}
;;"""


@lines(r"""
a=np.asarray(A((0,),True));; (a, a.flags.num, type(a.base).__name__)
a=np.asarray(A((3,0),False));; (a, a.flags.num, type(a.base).__name__)
np.asarray(A((3,1),False))
""")
def test_null_interface(line, late):
    """Arrays without elements at no address."""
    same_line(NULL + line, late)


D = "D=np.dtype((np.int32,{'a':('i2',0),'b':('i2',2)}));; a=np.array([1,2],D);;"


@lines(r"""
np.result_type(D).num, np.result_type(D,'i4').num, np.result_type(a,1).num
(a+a).dtype.num, np.maximum(a,a).dtype.num, type(a.max()), type(np.sort(a)[0])
str(a), repr(a), a['b']
""")
def test_numbers_with_fields(line, late):
    """Results of numbers with fields are numbers."""
    same_line(D + line, late)
