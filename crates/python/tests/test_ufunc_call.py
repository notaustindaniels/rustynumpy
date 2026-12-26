"""Calls of ufuncs: arguments, outputs, errors and attributes. Every line runs with both libraries."""

import pytest
from conftest import lines, same, same_line


@lines(r"""
np.sqrt(np.array(4.0))
np.sqrt([1.0,4.0])
np.sqrt(4)
np.sqrt(True)
np.sqrt(x=4)
np.sqrt()
np.sqrt(1,2,3)
np.sqrt(1,2)
np.sqrt(1,None)
np.sqrt(1,...)
np.sqrt(1,out=...)
np.sqrt(1.0,out=(...,))
np.sqrt([1.0],out=...)
np.sqrt([1.0],out=5)
np.sqrt([1.0],out=(5,))
np.sqrt([1.0],out=())
np.sqrt([1.0],out=(None,None))
np.sqrt([1.0],out=[None])
np.sqrt([1.0],out=(None,))
np.sqrt([1.0],None,out=None)
np.sqrt([1.0],np.zeros(1),out=np.zeros(1))
o=np.zeros(3);; r=np.sqrt([1.0,4,9],o);; (r is o, o)
o=np.zeros(3);; r=np.sqrt([1.0,4,9],out=o);; (r is o, o)
o=np.zeros(3);; r=np.sqrt([1.0,4,9],out=(o,));; (r is o, o)
o=np.zeros(());; r=np.sqrt(4.0,out=o);; (r is o, o)
o=np.zeros(3);; r=np.add([1.0,4,9],1.0,o);; (r is o, o)
o=np.zeros(3);; a=np.array([1.0,4,9]);; r=np.add(a,1.0,out=o);; (r is o, o)
o=np.zeros(3);; a=np.array([1.0,4,9]);; r=np.sqrt(a,o);; (r is o, o)
a=np.array([1.0,4,9]);; r=np.add(a,a,a);; (r is a, a)
a=np.array([1.0,4,9]);; np.add(a[:-1],a[1:],out=a[1:]);; a
o=np.zeros((2,3),'f4');; r=np.add(np.array([1.0,4,9]),1,out=o);; (r is o, o)
np.add(np.array([1.0,4,9]),1,out=np.zeros(3,'i8'))
np.add(np.array([1.0,4,9]),1,out=np.zeros(2))
np.add(np.array([1.0,4,9]),1,np.zeros((1,)))
o=np.zeros(3);; o.setflags(write=False);; np.add(np.array([1.0,4,9]),1,out=o)
o=np.zeros(3);; o.setflags(write=False);; np.sqrt(np.array([1.0,4,9]),o)
np.sqrt(np.array([1.0]),wrong=np.zeros(1))
np.sqrt(np.array([1.0]),where=np.zeros(1,bool),out=np.array([5.0]))
o=np.zeros(3,'i8');; np.sqrt([1.0,4,9],o)
o=np.zeros(3,'i8');; np.sqrt([1.0,4,9],o,casting='unsafe')
o=np.zeros(3,'f4');; np.sqrt([1.0,4,9],o,casting='safe')
o=np.zeros(3);; o.flags.writeable=False;; np.sqrt([1.0,4,9],o)
o=np.zeros(2);; np.sqrt([1.0,4,9],o)
o=np.zeros((2,3));; np.sqrt([1.0,4,9],o)
np.add(1.0,2.0)
np.add(1,2)
np.add(True,2)
np.add(2**70,1)
np.add(np.arange(3,dtype='u1'),1)
np.add(np.arange(3,dtype='u1'),300)
np.add(np.arange(3,dtype='u1'),-1)
np.add(np.arange(3,dtype='u1'),1.5)
np.add(np.arange(3,dtype='f4'),1.5)
np.add(np.arange(3,dtype='f4'),1e300)
np.add(np.arange(3,dtype='f4'),1j)
np.add(np.arange(3,dtype='u1'),np.array(1))
np.add(np.arange(3,dtype='u1'),np.array(1,dtype='i1'))
np.add([1,2],[1.5,2.5])
np.add([1,2],(1,2,3))
np.add(np.arange(6).reshape(2,3),np.arange(3))
np.add(np.arange(6).reshape(2,3),np.arange(2))
np.add(np.arange(6.0).reshape(2,3),np.arange(3))
np.add(np.arange(6.0).reshape(2,3).T,1)
np.add(np.arange(6.0).reshape(2,3).T,1,order='C')
np.add(np.arange(6.0).reshape(2,3),1,order='F')
np.add(np.arange(6.0).reshape(2,3),1,order='X')
np.add(np.arange(6.0).reshape(2,3),1,order=5)
np.add(np.arange(6.0).reshape(2,3),1,order=None)
np.add(1.0,2.0,dtype='f4')
np.add(1.0,2.0,dtype=None)
np.add(1.0,2.0,dtype='i4')
np.add(1,2,dtype='i4')
np.add(1,2,dtype='nope')
np.add(1,2,dtype=5)
np.add(1,2,dtype='>i4')
np.add(1,2,dtype=float)
np.add(1,2,dtype=np.dtype('f4'))
np.add(1,2,dtype='M8[s]')
np.add(1,2,signature='ddd')
np.add(1,2,signature='dd->d')
np.add(1,2,signature='dd->')
np.add(1,2,signature='dd->dd')
np.add(1,2,signature='d->d')
np.add(1,2,signature='d')
np.add(1,2,signature=b'dd->d')
np.add(1,2,signature='')
np.add(1,2,signature='\u00e4\u00e4->d')
np.add(1,2,signature='xx->x')
np.add(1,2,signature='bb->d')
np.add(1,2,signature=('f4','f4','f4'))
np.add(1,2,signature=(None,None,'f4'))
np.add(1,2,signature=(None,None,None))
np.add(1,2,signature=(float,float,float))
np.add(1,2,signature=('f4','f4'))
np.add(1,2,signature=('f4',))
np.add(1,2,signature=())
np.add(1,2,signature=5)
np.add(1,2,signature=None)
np.add(1,2,sig='dd->d')
np.add(1,2,sig='dd->d',signature='dd->d')
np.add(1,2,sig='dd->d',dtype='d')
np.add(1,2,signature='dd->d',dtype='d')
np.add(1,2,signature=None,dtype='d')
np.add(1,2,signature=(np.dtype('f8'),None,None))
np.add(1,2,signature=('>f8',None,None))
np.add(1,2,casting='no')
np.add(1,2.0,casting='no')
np.add(np.arange(2),2.0,casting='no')
np.add(np.arange(2),2.0,casting='equiv')
np.add(np.arange(2),np.arange(2.0),casting='safe')
np.add(1,2,casting='bad')
np.add(1,2,casting='same_value')
np.add(1,2,casting=5)
np.add(1,2,casting=None)
np.add(1,2,subok=False)
np.add(1,2,subok=0)
np.add(1,2,subok='a')
np.add(1,2,subok=None)
np.add(1,2,subok=[])
np.add(1,2,foo=1)
np.add(1,2,foo=1,bar=2)
np.add(1,2,extobj=[1,2,3])
np.add(1,2,axis=0)
np.add(1,2,axes=[0])
np.add(1,2,keepdims=True)
np.add(1,2,**{'out ':1})
np.add(1,2,where=True)
np.add(1.0,2.0,where=False,out=np.array(7.0))
np.add([1.0,2],[3.0,4],where=[True,False],out=np.array([7.0,8]))
np.add([1.0,2],[3.0,4],where=[True],out=np.array([7.0,8]))
np.add([1.0,2],[3.0,4],where=np.array([[True],[False]]),out=np.array([[7.0,8],[9,10]]))
np.add([1.0,2],[3.0,4],where=np.array([[True],[False]]),out=np.array([7.0,8]))
np.add([1.0,2],[3.0,4],where=[1,0],out=np.array([7.0,8]))
np.add([1.0,2],[3.0,4],where=[1.5,0],out=np.array([7.0,8]))
np.add([1.0,2],[3.0,4],where='a',out=np.array([7.0,8]))
np.add([1.0,2],[3.0,4],where=True).tolist()
np.add([1.0,2],[3.0,4],where=np.array(True),out=None)
np.modf(1.5)
np.modf([1.5,-2.25])
np.modf([1.5,-2.25],out=np.zeros(2))
np.modf([1.5,-2.25],np.zeros(2))
np.modf([1.5,-2.25],None,np.zeros(2))
np.modf([1.5,-2.25],None,None)
np.modf([1.5,-2.25],None,None,None)
np.modf([1.5,-2.25],...)
np.modf([1.5,-2.25],out=...)
np.modf(1.5,out=...)
np.modf([1.5,-2.25],out=(None,None))
np.modf([1.5,-2.25],out=(None,))
np.modf([1.5,-2.25],out=(...,None))
np.modf([1.5,-2.25],out=None)
a,b=np.zeros(2),np.zeros(2);; r=np.modf([1.5,-2.25],a,b);; (r[0] is a, r[1] is b, r)
a,b=np.zeros(2),np.zeros(2);; r=np.modf([1.5,-2.25],out=(a,b));; (r[0] is a, r[1] is b, r)
b=np.zeros(2);; r=np.modf([1.5,-2.25],out=(None,b));; (r[1] is b, r)
np.modf(1.5,out=(None,np.zeros(1)))
np.isnan([1.0,float('nan')])
np.isnan(float('inf'))
np.isnan('a')
np.isnan(object())
np.isnan([1,2])
np.isnan([1,'a'])
np.add([[1,2],[3]],1)
np.sqrt([[1,2],[3]])
np.sqrt(np.zeros(3,[('a','i4')]))
np.add(np.zeros(3,[('a','i4')]),1)
np.sqrt(np.arange(3,dtype='i1'))
np.sqrt(np.arange(3,dtype='i2'))
np.sqrt(np.arange(3,dtype='>f4'))
np.sqrt(np.arange(3,dtype='>f8'))
np.sqrt(np.arange(12.0).reshape(3,4)[::2,::-1])
np.sqrt(np.arange(12.0).reshape(3,4,order='F'))
np.sqrt(np.arange(12.0).reshape(3,4,order='F'),order='C')
np.sqrt(np.zeros((0,3)))
np.sqrt(np.zeros((3,0),'f4'),dtype='f8')
np.sqrt(np.arange(3.0),dtype='f4')
np.sqrt(np.arange(3.0),dtype='f4',casting='safe')
a=np.arange(6.0);; np.sqrt(a[1:],out=a[:-1]);; a
a=np.arange(6.0);; np.add(a[1:],a[:-1],out=a[:-1]);; a
a=np.arange(6.0);; np.add(a[::-1],a,out=a);; a
class A:\n  def __array__(self,dtype=None,copy=None): return np.arange(3.0);; np.sqrt(A())
class A:\n  def __array__(self,dtype=None,copy=None): raise ValueError('no');; np.sqrt(A())
class A(float): pass;; np.sqrt(A(4.0))
class A(float): pass;; np.add(np.arange(3,dtype='f4'),A(4.0))
class A(int): pass;; np.add(np.arange(3,dtype='u1'),A(4))
class A(int): pass;; np.add(A(4),A(4))

class A:\n  def __array__(self,dtype=None,copy=None): return 5;; np.sqrt(A())

np.negative(3.0)
np.negative(np.arange(3.0))

np.add([1.0,2],[3.0,4],where=None,out=np.array([7.0,8]))
np.add('a',object())
np.add(None,1.5,dtype='f8')

np.maximum(1,2)
np.maximum(1,2,np.zeros((),'i8'))
np.maximum(1,2,None)
np.maximum(1,2,out=None)
np.minimum([1,2],[2,1],np.zeros(2,'i8'))
np.maximum(np.array([1,2]),np.array([2,1]),np.zeros(2,'i8'))
np.equal(np.array([3]),2**300)
np.equal(np.array([3]),2**300,casting='equiv')
""")
def test_call(line, late):
    same_line(line, late)


@lines(r"""
np.add.__name__
np.add.__qualname__
np.add.__class__.__name__
np.add.__class__.__module__
repr(np.add)
str(np.add)
np.add.nin, np.add.nout, np.add.nargs, np.add.ntypes
np.add.types
np.modf.nin, np.modf.nout, np.modf.nargs, np.modf.ntypes
np.modf.types
np.add.nin=5
np.add.identity=5
np.add.foo=5;; r=np.add.foo;; del np.add.foo;; (r, hasattr(np.add,'foo'))
np.add.__dict__.get('foo')
np.sinh.__doc__='mine';; r=(np.sinh.__doc__, np.sinh.__dict__['__doc__']);; del np.sinh.__doc__;; (r, np.sinh.__doc__[:20])
del np.cosh.__doc__
np.sinh.__doc__=5;; r=np.sinh.__doc__;; del np.sinh.__doc__;; r
type(np.add)()
type(np.add)(5)
class U(type(np.add)): pass
np.add.reduce.__name__, np.add.at.__name__
np.add == np.add, np.add == np.subtract, hash(np.add)==hash(np.add)
callable(np.add), bool(np.add)
np.add < np.subtract
[m for m in sorted(dir(type(np.add))) if not m.startswith('__')]
type(np.add).__flags__ & (1<<8|1<<10|1<<11|1<<14|1<<17)
np.conj is np.conjugate, np.mod is np.remainder, np.true_divide is np.divide
""")
def test_attributes(line, late):
    same_line(line, late)


@lines(r"""
np.add.outer([1.0,2],[3.0,4,5])
np.add.outer(1,2)
np.add.outer(1.0,[1,2])
np.add.outer(np.arange(4).reshape(2,2),np.arange(3)).tolist()
np.add.outer(np.arange(2),np.arange(3),dtype='f4')
np.add.outer(np.arange(2),np.arange(3),out=np.zeros((2,3)))
np.add.outer(np.arange(2),np.arange(3),np.zeros((2,3)))
np.add.outer(np.arange(2),np.arange(3),...)
np.add.outer(np.arange(2),np.arange(3),out=...)
np.add.outer(np.arange(2),np.arange(3),out=np.zeros((3,2)))
np.add.outer([1])
np.add.outer()
np.add.outer(1,2,3,4)
np.add.outer(1,2,foo=3)
np.sqrt.outer(1)
np.sqrt.outer(1,2)
np.modf.outer(1,2)
sys.modules['numpy._core._multiarray_umath'].clip.outer(1,2,3)
np.matmul.outer([1],[2])
np.add.outer(np.zeros((1,)*40),np.zeros((1,)*40))
class S(np.ndarray): pass;; np.add.outer(np.arange(2).view(S),np.arange(2))
class S(np.ndarray): pass;; np.add.outer([1,2],np.arange(2).view(S))

np.divmod.outer(np.arange(4),[2,3])
np.divmod.outer(np.arange(4),[2,3],where=[True,False],out=(np.zeros((4,2),'i8'),np.zeros((4,2),'i8')+1))
""")
def test_outer(line, late):
    same_line(line, late)


@lines(r"""
np.matmul(1,[1,2])
np.matmul([1,2],1)
np.matmul([1,2],[1,2,3])
np.matmul([1.0,2],[1.0,2],axis=0)
np.matmul([1.0,2],[1.0,2],keepdims=True)
np.matmul([1.0,2],[1.0,2],where=True)
np.matmul([1.0,2],[1.0,2],where=[True])
np.matmul(np.arange(12.0).reshape(2,3,2),np.arange(4.0).reshape(2,2),axes=[(0,1),(0,1),(0,1)])
np.matmul(np.arange(12.0).reshape(2,3,2),np.arange(6.0).reshape(3,2),axes=[(0,1),(0,1)])
np.matmul(np.arange(12.0).reshape(2,3,2),np.arange(6.0).reshape(3,2),axes=((0,1),(0,1),(0,1)))
np.matmul(np.arange(12.0).reshape(2,3,2),np.arange(6.0).reshape(3,2),axes=5)
np.matmul(np.arange(12.0).reshape(2,3,2),np.arange(6.0).reshape(3,2),axes=None)
np.matmul(np.arange(12.0).reshape(2,3,2),np.arange(6.0).reshape(3,2),axes=[0,1,2])
np.matmul(np.arange(12.0).reshape(2,3,2),np.arange(6.0).reshape(3,2),axes=[(0,1),(0,1),(0,7)])
np.matmul(np.arange(12.0).reshape(2,3,2),np.arange(6.0).reshape(3,2),axes=[(0,1),(0,'a'),(0,1)])
np.matmul(np.arange(12.0).reshape(2,3,2),np.arange(6.0).reshape(3,2),axes=[(0,1),(0,1,2),(0,1)])
np.matmul(np.arange(12.0).reshape(2,3,2),np.arange(6.0).reshape(3,2),axes=[(0,1),(0,0),(0,1)])
np.matmul(np.arange(12.0).reshape(2,3,2),np.arange(6.0).reshape(3,2),axes=[(0,1),(0,1),(0,1)],axis=1)
np.vecdot(np.arange(6.0).reshape(2,3),np.arange(6.0).reshape(2,3),keepdims=5)
np.vecdot(np.arange(6.0).reshape(2,3),np.arange(6.0).reshape(2,3),keepdims=None)
np.vecdot(np.arange(6.0).reshape(2,3),np.arange(6.0).reshape(2,3),axis=5)
np.vecdot(np.arange(6.0).reshape(2,3),np.arange(6.0).reshape(2,3),axis='a')
np.vecdot(np.arange(6.0).reshape(2,3),np.arange(6.0).reshape(2,3),axis=None)
np.vecdot(np.arange(6.0).reshape(2,3),np.arange(6.0).reshape(2,3),axis=(0,))
np.vecdot(np.arange(6.0).reshape(2,3),np.arange(6.0).reshape(2,3),axes=[0,(0,),None])
np.vecdot(np.arange(6.0).reshape(2,3),np.arange(6.0).reshape(2,3),axes=[0,0,1])
np.matmul.signature, np.vecdot.signature, np.matvec.signature, np.vecmat.signature
np.matmul.reduce([1])
np.matmul.accumulate([1])
np.matmul.at([1],0,1)
a=np.arange(6.0).reshape(3,2);; a@=np.zeros((2,3));; a

np.matmul([[1.0,2],[3,4]],[1.0,2])
np.matmul([1.0,2],[1.0,2])
np.matmul([1.0,2],[1.0,2],out=...)
np.matmul(np.arange(12.0).reshape(2,3,2),np.arange(4.0).reshape(2,2))
np.matmul(np.arange(12.0).reshape(2,3,2),np.arange(6.0).reshape(3,2),axes=[(0,1),(0,1),(0,1)])
np.vecdot(np.arange(6.0).reshape(2,3),np.arange(3.0))
np.vecdot(np.arange(6.0).reshape(2,3),np.arange(6.0).reshape(2,3),axis=0)
np.vecdot(np.arange(6.0).reshape(2,3),np.arange(6.0).reshape(2,3),axis=0,keepdims=True)
np.vecdot(np.arange(6.0).reshape(2,3),np.arange(6.0).reshape(2,3),keepdims=False)
np.vecdot(np.arange(6.0).reshape(2,3),np.arange(6.0).reshape(2,3),axes=[0,0,()])
np.vecdot(np.arange(6.0).reshape(2,3),np.arange(6.0).reshape(2,3),axes=[0,0])
np.vecdot(np.arange(6.0).reshape(2,3),np.arange(6.0).reshape(2,3),axes=[0,(0,),()])
np.vecdot(np.arange(6.0).reshape(2,3),np.arange(6.0).reshape(2,3),axes=[0,0,-1],keepdims=True)
np.vecdot([1.0],[2.0])
np.vecdot([1.0],[2.0],out=np.zeros(()))
np.matvec([[1.0,0],[0,1]],[1.0,2])
np.vecmat([1.0,2],[[1.0,0],[0,1]])
a=np.arange(4.0).reshape(2,2);; a@=a;; a
a=np.arange(6.0).reshape(3,2);; a@=np.ones((2,2)) if hasattr(np,'ones') else np.zeros((2,2))+1;; a
a=np.arange(2.0);; a@=np.zeros((2,2));; a

# late: needs numpy.flatiter (np.eye uses it)
np.matvec(np.eye(2) if hasattr(np,'eye') else [[1.0,0],[0,1]],[1.0,2])
""")
def test_generalized(line, late):
    same_line(line, late)


def pickled():
    """`numpy._core` tells `copyreg` to pickle ufuncs by name."""
    import copyreg
    from copy import deepcopy
    from pickle import dumps, loads

    copyreg.pickle(type(np.add), lambda ufunc: ufunc.__name__)
    sys.modules["numpy"].add = np.add
    return dumps(np.add), loads(dumps(np.add)) is np.add, deepcopy(np.add) is np.add


def test_pickle():
    assert same(pickled)[0] == "value"


# Each call has several mistakes, and the first one that NumPy looks at decides about the error.
@lines(r"""
np.trunc(2.5,subok=0,dtype='V4')
np.trunc([2.5],out=[None],dtype='M8[s]')
np.sign([[1],[2,3]],dtype='>i4')
np.add(1,2,dtype='i4,i4',casting=3)
np.add(1,2,signature=('>i4',None,None),order='x')
np.add(1,2,signature=(None,'>i4'),order='x')
np.add(1,2,signature=(5,'>i4','x'),order='x')
np.rint(1.5,out=None,where=np.array([1,0,1],'i1'),subok=1)
np.rint(1.5,out=None,where=np.array(1.0),casting='x')
np.matvec(1.0,np.zeros((3,3)),axes=[None,None,None])
np.matvec(np.zeros((3,3)),np.zeros((3,3)),axes=[(0,1),None,None])
np.matvec(np.zeros((3,3)),np.zeros((3,3)),axes=[(0,1.5),'a',None])
np.matvec(np.zeros((3,3)),np.zeros((3,3)),axes=[(0,1),0,(0,1)])
np.matvec(np.zeros((3,3)),np.zeros((3,3)),axes=[(0,1),0,'a',7])
np.matvec(np.zeros((3,3)),np.zeros((3,3)),axis='a')
np.vecdot(np.zeros((3,3)),np.zeros(()),axis='a')
np.vecdot(np.zeros((3,3)),np.zeros((3,2)),axis='a')
np.vecdot(np.zeros((3,3)),np.zeros((3,3)),axis=2**40)
np.vecdot(np.zeros((3,3)),np.zeros((3,3)),axis=-2**63)
np.vecdot(np.zeros((3,3)),np.zeros((3,3)),axes=[0,0,'a'])
np.vecdot(np.zeros((3,3)),np.zeros((3,3)),axes=[0,(None,)])
np.vecdot(np.zeros(3),np.zeros(()),axes=5)
np.vecdot(np.array(['a']),np.zeros((3,3)),axes=5)
np.vecdot(np.array(['a']),np.zeros((3,3)),axis='a')
""")
def test_order_of_errors(line, late):
    same_line(line, late)


CLASSES = {
    "np.dtype": None,
    "np.dtypes.Int64DType.__mro__[1]": None,
    "np.dtypes.Float32DType.__mro__[1]": None,
    "np.dtypes.Float32DType": None,
    "np.dtypes.Int64DType": None,
    "np.dtypes.BoolDType": None,
    "np.dtypes.ObjectDType": None,
    "np.dtypes.DateTime64DType": "W-datetime",
    "np.dtype('f4')": None,
}


# DType classes, also abstract ones, where a signature names dtypes. NumPy's error for inputs without
# a loop depends on the calls before: `copysign` has none here.
@pytest.mark.parametrize("given", CLASSES)
@lines(r"""
np.add(np.arange(3.),np.arange(3.),dtype=GIVEN)
np.add(1,2,dtype=GIVEN)
np.add(1.5,np.array(2,'f4'),sig=(None,None,GIVEN))
np.copysign(np.arange(3.),1,signature=(GIVEN,None,None))
np.add(np.arange(3.),1,signature=(None,GIVEN,'x'))
np.add(np.arange(3.),1,signature=(None,'x',GIVEN))
np.add(1,2,sig=(GIVEN,))
np.add(1,2,sig=GIVEN)
np.negative([1,2],dtype=GIVEN,casting='bad')
np.equal(np.arange(3),1,dtype=GIVEN)
np.sqrt(np.arange(3),dtype=GIVEN)
np.divmod(7,2.,dtype=GIVEN)
np.add.reduce(np.arange(3.),dtype=GIVEN)
np.add.reduce([1,2],dtype=GIVEN,keepdims='a')
np.add.accumulate(np.arange(3),dtype=GIVEN)
np.multiply.reduceat(np.arange(3),[0,1],dtype=GIVEN)
np.add.resolve_dtypes((np.dtype('f8'),int,None),signature=(None,None,GIVEN))
np.add.resolve_dtypes((np.dtype('f8'),int,3),signature=(None,None,GIVEN))
np.add.resolve_dtypes((None,np.dtype('i4'),None),signature=(None,None,GIVEN),reduction=True)

np.vecdot(np.arange(3),np.arange(3.),dtype=GIVEN)
""")
def test_dtype_classes(line, late, given):
    same_line(line.replace("GIVEN", given), late or CLASSES[given])


def test_every_ufunc():
    """The attributes of all of them; exports.json has the types."""

    def run():
        umath = sys.modules["numpy._core._multiarray_umath"]
        found = {n: u for n, u in vars(umath).items() if type(u) is type(umath.add)}
        return [
            (name, u.__name__, u.__doc__, u.nin, u.nout, u.nargs, u.ntypes, u.types, u.signature, repr(u.identity))
            for name, u in sorted(found.items())
        ]

    kind, shown = same(run)
    assert kind == "value" and len(shown) > 130


@lines(r"""
np.add([1, 2], 3, dtype=np.dtypes.Float64DType)
np.add([1, 2], 3, dtype=np.dtypes.Float32DType)
np.add([1, 2], 3, signature=(None, None, np.dtypes.Float32DType))
np.add([1, 2], 3, signature=(np.dtypes.Int8DType, None, None))
np.add(["a"], "b", dtype=np.dtypes.StrDType)
np.add([1, 2], 3, dtype=np.dtypes.ObjectDType)
np.add.reduce([1, 2], dtype=np.dtypes.Float64DType)
np.equal([1, 2], 3, dtype=np.dtypes.Float64DType)
np.add([1, 2], 3, signature=(type(np.dtype("f8")).__mro__[1], None, None))
""")
def test_dtype_classes(line, late):
    """Classes of dtypes in `dtype=` and `signature=`."""
    same_line(line, late)
