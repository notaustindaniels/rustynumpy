"""What Python sees of arrays as objects: classes, attributes, buffers, copies and dtype objects.
Every line runs with both libraries."""

from conftest import lines, same_line


@lines(r"""
a=np.zeros(3,'i4,f8');; (a.copy().dtype is a.dtype, a[1:].dtype is a.dtype, a.flatten().dtype is a.dtype, a.T.dtype is a.dtype, a.astype(a.dtype).dtype is a.dtype, a[::-1].copy().dtype is a.dtype)
d=np.dtype('i4,f8');; (np.zeros(3,d).dtype is d, np.empty(3,dtype=d).dtype is d, np.array([1],d).dtype is d, np.ndarray(3,d).dtype is d, np.arange(3).view('V8').view([('a','i8')]).dtype == np.dtype([('a','i8')]))
a=np.zeros(3,'i4,f8');; d=np.dtype('V12');; (a.view(d).dtype is d, a['f0'].dtype is np.dtype('i4'))
a=np.zeros(3,'S5');; (a.copy().dtype is a.dtype, a[1:].dtype is a.dtype)
a=np.zeros(3,'>i4');; (a.copy().dtype is a.dtype, a[1:].dtype is a.dtype)
a=np.zeros(3,'i4,f8');; (a.__deepcopy__({}).dtype is a.dtype, a.__copy__().dtype is a.dtype)
np.ndarray.x=5
class Sub(np.ndarray): pass;; a=np.arange(3);; a.__class__=Sub;; a
class Sub(np.ndarray): pass;; a=np.arange(3).view(Sub);; a.__class__=np.ndarray;; a
class Sub(np.ndarray): pass;; class Sub2(np.ndarray): pass;; a=np.arange(3).view(Sub);; a.__class__=Sub2;; type(a)
np.ndarray.__hash__ is None
isinstance(np.arange(3), __import__('collections.abc').abc.Hashable)
np.ndarray.reshape(5, 3)
np.ndarray.shape.__get__(5)
np.ndarray.reshape(np.arange(6), 2, 3)
type(np.arange(3).flags).__name__
type(np.arange(3).flags).__module__
type(np.arange(3).flags).x=5
class F(type(np.arange(3).flags)): pass
class M(np.ndarray, dict): pass
class M(int, np.ndarray): pass
class Mixin:\n  def hello(self): return self.sum if False else self.shape;; class M(np.ndarray, Mixin): pass;; np.arange(3).view(M).hello()
class A(np.ndarray): pass;; class B(A): pass;; b=np.arange(3).view(B);; (type(b.view(A)), type(b[1:]), type(b.view(A)[1:]), b.view(A).base is b)
a=np.arange(3);; a.__add__(1).__class__
np.arange(3).__array_ufunc__.__name__
np.arange(3).__setattr__('shape',(3,1))
getattr(np.arange(3),'nope')
a=np.arange(3);; a.__delattr__('shape')
a=np.arange(3.);; memoryview(a)[1]=5;; a
a=np.arange(3.);; a.flags.writeable=False;; memoryview(a)[1]=5;; a
memoryview(np.arange(24,dtype='i2').reshape(2,3,4)[:,::-1,::2])
memoryview(np.zeros(3,'S5'))
memoryview(np.zeros(3,'U5'))
memoryview(np.zeros(3,'?'))
memoryview(np.zeros(3,'g')).format
memoryview(np.zeros(3,'F')).format
memoryview(np.zeros(3,'e')).format
memoryview(np.zeros(3,'O')).format
memoryview(np.zeros(3,'V7')).format
memoryview(np.zeros((),'i4'))
memoryview(np.zeros((0,3),'i4'))
memoryview(np.zeros(3,[('a','>i4'),('b','f8',(2,3))])).format
bytes(np.arange(3,dtype='u1'))
bytearray(np.arange(6,dtype='u1').reshape(2,3).T)
bytes(np.arange(6,dtype='u1').reshape(2,3)[:,::2])
import struct;; struct.unpack_from('q', np.arange(3), 8)
import struct;; a=np.arange(3);; struct.pack_into('q', a, 8, 55);; a
import struct;; a=np.arange(3);; a.flags.writeable=False;; struct.pack_into('q', a, 8, 55);; a
import struct;; struct.unpack_from('q', np.arange(6)[::2], 8)
import io;; f=io.BytesIO(b'x'*24);; a=np.arange(3);; f.readinto(a);; a
import hashlib;; hashlib.md5(np.arange(3)).hexdigest()
import hashlib;; hashlib.md5(np.arange(6).reshape(2,3).T).hexdigest()
int.from_bytes(np.arange(3,dtype='u1'),'little')
import array;; array.array('q', np.arange(3).tobytes()).tolist()
import array;; np.ndarray(3,'i8',array.array('q',[1,2,3]))
import ctypes;; b=(ctypes.c_int*4)(1,2,3,4);; np.ndarray(4,'i4',b)
import mmap;; m=mmap.mmap(-1,4096);; a=np.ndarray(10,'i8',m);; a[:]=3;; r=a.tolist();; r
a=np.arange(6).reshape(2,3);; [x.base is a for x in a]
a=np.arange(3);; it=iter(a);; next(it);; a.resize(1,refcheck=False);; list(it)
import copy;; a=np.arange(3);; a.flags.writeable=False;; copy.copy(a).flags.writeable
import copy;; a=np.arange(3);; a.flags.writeable=False;; copy.deepcopy(a).flags.writeable
a=np.zeros((2,3));; a.setfield(5,'f8',0);; a
a=np.zeros((2,3),'>f8');; a[0]=1;; a.byteswap().view('<f8')
a=np.arange(10);; a[::2],a[1::2]=a[1::2],a[::2];; a
a=np.arange(10);; a[1:]+=a[:-1];; a
a=np.arange(10);; a+=a[::-1];; a
""")
def test_objects(line, late):
    same_line(line, late)
