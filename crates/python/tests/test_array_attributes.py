"""Flags, attributes, buffers and `resize`. Every line runs with both libraries."""

from conftest import lines, same_line


@lines(r"""
np.arange(3).view(np.dtype('f4'), np.ndarray)
np.zeros((2,1),'i8').T.view('i4')
np.arange(6).reshape(2,3).T.tobytes(order='K')
a=np.arange(6);; a.flags.writeable=False;; a.fill(1)
a=np.arange(6);; a.flags.writeable=False;; a.byteswap(True)
np.array(5).T
np.arange(6).reshape(2,3).T.ravel('K')
np.arange(6).reshape(2,3).T.ravel('A')
np.arange(6).reshape(2,3).T.flatten('A')
a=np.arange(6);; a.shape=6;; a
a=np.arange(6);; a.shape=-1;; a
a=np.arange(6);; a.shape='a';; a
a=np.arange(6);; a.shape=(3,-1);; a
a=np.arange(6).reshape(2,3).T;; a.shape=6;; a
a=np.arange(6).reshape(2,3);; a.dtype='i4';; a
a=np.arange(6).reshape(2,3);; a.dtype='c16';; a
a=np.arange(6).reshape(2,3).T;; a.dtype='i4';; a
a=np.arange(6);; a.dtype=None;; a
a=np.arange(6);; a.dtype='S';; a
a=np.arange(6);; a.dtype=('i4',(2,));; a
a=np.arange(6);; a.dtype=[('a','i4'),('b','i4')];; a
a=np.zeros(3,'O');; a.dtype='i8';; a
a=np.arange(6);; a.strides=(8,8);; a
a=np.arange(6);; a.strides=(4,);; a
a=np.arange(6);; a.strides='a';; a
a=np.arange(6)[::2];; a.strides=(8,);; a
a=np.arange(6);; a.real=[1,2];; a
a=np.arange(6.).astype('c16');; a.real=np.arange(6);; a.imag=1;; a
a=np.arange(6.);; del a.real;; a
a=np.arange(6.);; a.flat=1;; a
a=np.arange(6.);; a.data=1;; a
a=np.arange(6.);; a.base=1;; a
np.array(['a']).imag
np.arange(6).data
np.arange(6).data.obj
np.arange(6).flags.fnc
np.arange(6).flags.forc
np.arange(6).flags.farray
np.arange(6).flags.carray
np.arange(6).flags.f_contiguous
np.arange(6).flags.fortran
np.arange(6).flags.contiguous
np.arange(6).flags.writebackifcopy
type(np.arange(3).flags)()
type(np.arange(3).flags)()['W']
np.arange(6).flags['FNC']
np.arange(6).flags['FORC']
np.arange(6).flags['CA']
np.arange(6).flags['B']
np.arange(6).flags[b'W']
a=np.arange(6);; a.flags['Q']=1
a=np.arange(6);; a.flags['C']=1
a=np.arange(6);; a.flags['ALIGNED']=False;; a.flags
a=np.arange(6);; del a.flags['W']
a=np.arange(6);; a.flags.writeable='x';; a.flags
a=np.arange(6);; a.flags.num=3
a=np.arange(6);; del a.flags.writeable
a=np.arange(6);; a.setflags(write=False);; a.setflags(write=True);; a.flags
a=np.arange(6);; a.flags.writeable=False;; a.view().setflags(write=True)
a=np.arange(6);; b=a.view();; b.setflags(write=False);; b.setflags(write=True);; b.flags
a=np.arange(6);; b=memoryview(a);; c=np.ndarray(6,'i8',b);; c.flags
a=np.arange(6);; a.flags.writeable=False;; memoryview(a).readonly
b=bytearray(8);; a=np.ndarray(1,'i8',b);; del a;; b.append(1);; b
a=np.arange(6);; m=memoryview(a);; a.resize(3);; a
a=np.arange(6);; a.resize(3,refcheck=0);; a
a=np.arange(6);; a.resize();; a
a=np.arange(6);; a.resize(None);; a
a=np.arange(6);; a.resize(());; a
a=np.arange(6);; a.resize(0);; a
a=np.arange(6).reshape(2,3);; a.resize(6);; a
a=np.arange(6).reshape(2,3).T.copy('F');; a.resize(2,2);; a
a=np.arange(6)[::2];; a.resize(2);; a
a=np.arange(6);; a.resize(12);; a
a=np.array([None,1]);; a.resize(4);; a
a=np.arange(6);; import weakref;; w=weakref.ref(a);; a.resize(12);; a
a=np.arange(3);; a.flags._warn_on_write=True;; a[0]=1;; a[0]=2;; a.flags
a=np.arange(3);; a.flags._warn_on_write=True;; a.flags
a=np.arange(3);; a.flags._warn_on_write=True;; memoryview(a);; a.flags
a=np.arange(3);; a.flags._warn_on_write=True;; b=a[1:];; b[0]=5;; a
a=np.arange(3);; a.flags._warn_on_write=False
a=np.arange(3);; a.flags._warn_on_write=True;; a.flags.writeable=True;; a[0]=5;; a
a=np.arange(3);; a.flags._warn_on_write=True;; a.fill(1);; a
a=np.arange(3);; a.flags._warn_on_write=True;; a.__array_interface__['data'][1]
import weakref;; a=np.arange(3);; w=weakref.ref(a);; b=w() is a;; del a;; (b, w())
a=np.arange(6);; b=a[1:];; c=b[1:];; (c.base is a, b.base is a)
b=bytearray(24);; a=np.ndarray(3,'i8',b);; c=a[1:];; (a.base is b, c.base is a, c.base is b)
m=memoryview(bytearray(24));; a=np.ndarray(3,'i8',m);; type(a.base)
a=np.arange(6);; b=np.ndarray(6,'i8',a);; b.base is a
a=np.arange(6);; b=np.ndarray(3,'i8',a[1:]);; (b.base is a, type(b.base), b.base.base is a)
a=np.arange(6);; b=a.reshape(6);; (b is a, b.base is a)
a=np.arange(6);; (a.__array__(copy=True) is a, a.__array__(a.dtype) is a, a.__array__(copy=False) is a)
np.arange(6).__array__('f4',copy=False)
np.arange(6).__array__(copy=5)
np.arange(6).__array__('f4')
np.arange(6).__array__(None,None,None)
np.arange(6).__array__(foo=1)
a=np.arange(3);; (a.ctypes.shape[0], a.ctypes.strides[0], a.ctypes.shape_as(__import__('ctypes').c_int)[0])
a=np.arange(3);; a.data=np.arange(4);; a
a=np.arange(3);; del a.data
a=np.arange(3);; a.data=b'x'*24;; (a, a.flags)
a=np.arange(3);; a.data=bytearray(24);; a
a=np.arange(3);; a.data='x'
np.arange(3).__class_getitem__(int)
np.ndarray.__class_getitem__()
np.ndarray.__class_getitem__(int,int)
np.ndarray.__class_getitem__((int,int))
np.ndarray.__new__(int,3)
np.ndarray.__new__()
np.arange(3).__dir__().__class__
vars(np.arange(3))
np.arange(3).__dict__
np.arange(12).reshape(3,4).T.reshape(12,copy=False)
np.arange(12).reshape(3,4).T.reshape(12)
np.arange(6).flags
np.arange(6).reshape(2,3).T.flags
np.arange(6).flags['OWNDATA']
np.arange(6).flags['X']
np.arange(6).flags['ZZ']
np.arange(6).flags.num
np.arange(6)[1:].flags.behaved
a=np.arange(6);; a.flags.writeable=False;; a.flags
a=np.arange(6);; a.flags.writeable=False;; a[0]=1;; a
a=np.arange(6);; a.flags['W']=False;; b=a[1:];; b.flags.writeable=True;; a
a=np.arange(6);; a.flags.writeable=False;; a.flags.writeable=True;; a
a=np.ndarray(3,'i4',b'a'*12);; a.flags.writeable=True;; a
a=np.arange(6);; a.flags.owndata=True;; a
a=np.arange(6);; a.setflags(uic=True)
a=np.arange(6);; a.setflags(align=False);; a.flags
a=np.ndarray(3,'i4',b'a'*13,1);; a.setflags(align=True)
a=np.arange(6);; a.setflags(0);; a.flags
a=np.arange(6);; a.setflags(1,2,3,4)
np.arange(6,dtype='i4').reshape(2,3).T.view('i8')
np.arange(6).reshape(2,3).mT
np.arange(6).mT
np.arange(6).T
np.arange(6).real
np.arange(6).imag
np.arange(6).astype('c8').imag
np.arange(6).astype('c8').real
a=np.arange(6).astype('c8');; a.imag=5;; a
a=np.arange(6);; a.imag=5;; a
a=np.arange(6);; a.real=5;; a
a=np.arange(6);; a.shape=(2,3);; a
a=np.arange(6);; a.shape=(2,4);; a
a=np.arange(6);; a.strides=(8,);; a
a=np.arange(6);; a.strides=(16,);; a
a=np.arange(6);; a.dtype='i4';; a
a=np.arange(6);; a.dtype='O';; a
a=np.arange(6);; del a.dtype;; a
a=np.arange(6);; del a.shape;; a
a=np.arange(6);; del a.strides;; a
a=np.arange(6);; a.T=5;; a
a=np.arange(6);; (a.nbytes,a.itemsize,a.size,a.ndim,a.shape,a.strides,a.dtype)
np.arange(6).base
np.arange(6)[1:].base
np.arange(6)[1:][1:].base
np.arange(6).device
np.arange(6).to_device('cpu')
np.arange(6).to_device('gpu')
np.arange(6).to_device('cpu',stream=1)
a=np.arange(6);; a.resize(3,2);; a
a=np.arange(6);; a.resize((3,3),refcheck=False);; a
a=np.arange(6);; a.resize((3,3));; a
a=np.arange(6);; b=a[:];; a.resize((3,3));; a
a=np.arange(6);; b=a;; c=a;; a.resize((3,3));; a
a=np.arange(6);; a.resize(-3);; a
a=np.arange(6);; a.resize(3, bogus=1);; a
a=np.arange(6);; a.resize('x');; a
memoryview(np.arange(6))
memoryview(np.arange(6).reshape(2,3).T)
memoryview(np.zeros(2,[('a','i4'),('b','S3')]))
memoryview(np.zeros(2,'M8[s]'))
np.ndarray[int]
np.ndarray[int,float]
np.ndarray[int,float,3]
np.ndarray[()]
np.arange(3).__array_finalize__(None)
np.arange(3).__array_finalize__()
np.array([1,2]).__array_struct__
sorted(np.array([1,2]).__array_interface__)
np.array([1,2]).__array_interface__['typestr']
np.array([1,2])[1:].__array_interface__['strides']
np.array([1,2])[::-1].__array_interface__['strides']
np.zeros(2,[('a','i4'),('b','S3')]).__array_interface__['descr']
np.array(5).__array_interface__['shape']
import weakref;; a=np.arange(3);; r=weakref.ref(a);; (r() is a, a.__setattr__)
a=np.arange(3);; a.foo=5;; a
a=np.arange(3);; a.newbyteorder
a=np.arange(3);; a.itemset
a=np.arange(3);; a.ptp
np.ndarray.__name__
np.ndarray.__module__
np.ndarray.__mro__
np.arange(3).__array_namespace__(api_version='bogus')
a=np.arange(6);; a.flat=a[1:4];; a
a=np.arange(6);; a.flat=a[::2];; a
a=np.arange(6);; a.flat=a[::-1];; a
a=np.arange(6).reshape(2,3);; a.flat=a.T;; a
a=np.arange(6).reshape(2,3);; a.flat=a[:,1:];; a
a=np.arange(6).reshape(2,3).T;; a.flat=a.T;; a
a=np.zeros(4,[('a','i4'),('b','S3')]);; a[1]=(5,b'x');; a.flat=a[1:3];; a
a=np.arange(3);; a.flags.writeable=False;; a.real='abc'
a=np.zeros(3,complex);; a.flags.writeable=False;; a.imag='abc'
a=np.arange(3);; a.flags.writeable=False;; a.real=1
a=np.arange(3);; a.flags._warn_on_write=True;; a.real=1;; (a.flags.num,a)
a=np.zeros(3,complex);; a.flags._warn_on_write=True;; a.real=1;; (a.flags.num,a)
type(np.zeros(3).flags)(5,6)

# late: needs F-object
np.array([None]).imag
np.array([1+2j,None]).real

# late: needs Y6
np.arange(3).flat
""")
def test_attributes(line, late):
    same_line(line, late)
