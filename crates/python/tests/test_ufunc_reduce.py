"""`reduce`, `accumulate`, `reduceat` and `at` of ufuncs. Every line runs with both libraries."""

import pytest
from conftest import forget, lines, np, same_line


@lines(r"""
np.add.reduce([1.0,2,3])
np.add.reduce([1,2,3])
np.add.reduce(np.arange(6).reshape(2,3))
np.add.reduce(np.arange(6).reshape(2,3),1)
np.add.reduce(np.arange(6).reshape(2,3),-1)
np.add.reduce(np.arange(6).reshape(2,3),axis=None)
np.add.reduce(np.arange(6).reshape(2,3),axis=())
np.add.reduce(np.arange(6).reshape(2,3),axis=(0,1))
np.add.reduce(np.arange(6).reshape(2,3),axis=(1,1))
np.add.reduce(np.arange(6).reshape(2,3),axis=(0,5))
np.add.reduce(np.arange(6).reshape(2,3),axis=5)
np.add.reduce(np.arange(6).reshape(2,3),axis=2**40)
np.add.reduce(np.arange(6).reshape(2,3),axis='a')
np.add.reduce(np.arange(6).reshape(2,3),axis=1.0)
np.add.reduce(np.arange(6).reshape(2,3),axis=[0])
np.add.reduce(np.arange(6).reshape(2,3),axis=(0,)*65)
np.add.reduce(np.arange(6).reshape(2,3),axis=(0,'a'))
np.add.reduce(np.arange(6).reshape(2,3),axis=True)
np.add.reduce(np.arange(6).reshape(2,3),keepdims=True)
np.add.reduce(np.arange(6).reshape(2,3),keepdims=0)
np.add.reduce(np.arange(6).reshape(2,3),keepdims='a')
np.add.reduce(np.arange(6).reshape(2,3),keepdims=None)
np.add.reduce(np.arange(6).reshape(2,3),None,None,None,True)
np.add.reduce(np.arange(6).reshape(2,3),0,'f8')
np.add.reduce(np.arange(6).reshape(2,3),0,'f4')
np.add.reduce(np.arange(6).reshape(2,3),dtype='nope')
np.add.reduce(np.arange(6).reshape(2,3),dtype=float)
np.add.reduce(np.arange(6,dtype='u1').reshape(2,3))
np.add.reduce(np.arange(6,dtype='f4').reshape(2,3),dtype=None)
np.add.reduce(np.arange(6).reshape(2,3),initial=5)
np.add.reduce(np.arange(6).reshape(2,3),initial=5.5)
np.add.reduce(np.arange(6).reshape(2,3),initial=None)
np.add.reduce(np.arange(6).reshape(2,3),initial=np.array(5))
np.add.reduce(np.arange(6).reshape(2,3),0,None,None,False,5)
np.add.reduce(np.arange(6).reshape(2,3),0,None,None,False,5,[True,False,True])
np.add.reduce(np.arange(6).reshape(2,3),0,None,None,False,5,True,7)
np.add.reduce(np.arange(6).reshape(2,3),where=[True,False,True])
np.add.reduce(np.arange(6).reshape(2,3),where=np.array([[True],[False]]))
np.add.reduce(np.arange(6).reshape(2,3),where=[1,0,1])
np.add.reduce(np.arange(6).reshape(2,3),where=[1.5,0,1])
np.add.reduce(np.arange(6).reshape(2,3),where=[True]*5)
np.add.reduce(np.arange(6).reshape(2,3),where=True)
np.add.reduce(np.arange(6).reshape(2,3),where=False)
np.add.reduce([])
np.add.reduce([],initial=None)
np.add.reduce(np.zeros((0,3)))
np.add.reduce(np.zeros((3,0)))
np.add.reduce(5)
np.add.reduce(5,axis=None)
np.add.reduce(5,axis=())
np.add.reduce(5,axis=1)
np.add.reduce(5,axis=(0,))
np.add.reduce(5.0,axis=-1)
np.add.reduce(5.0,axis=-2)
np.add.reduce(np.array(5),out=...)
np.add.reduce([1,2],out=...)
np.add.reduce([1,2],0,None,...)
np.add.reduce([1,2],0,None,None)
np.add.reduce([[1,2]],0,None,None)
o=np.zeros(());; r=np.add.reduce([1.0,2],0,None,o);; (r is o, o)
o=np.zeros(());; r=np.add.reduce([1.0,2],out=o);; (r is o, o)
o=np.zeros(());; r=np.add.reduce([1.0,2],out=(o,));; (r is o, o)
o=np.zeros(3);; np.add.reduce([1.0,2],out=o)
o=np.zeros(1);; np.add.reduce([1.0,2],out=o)
o=np.zeros(1);; np.add.reduce([1.0,2],out=o,keepdims=True)
o=np.zeros((),'i4');; np.add.reduce([1.0,2],out=o)
np.add.reduce([1.0,2],out=5)
np.add.reduce([1.0,2],out=())
np.add.reduce([1.0,2],out=(None,))
np.add.reduce([1.0,2],out=(None,None))
np.add.reduce([1.0,2],out=(...,))
np.add.reduce([1.0,2],0,None,5)
np.add.reduce([1.0,2],0,None,(np.zeros(()),))
o=np.zeros(());; o.flags.writeable=False;; np.add.reduce([1.0,2],out=o)
np.add.reduce()
np.add.reduce(array=[1,2])
np.add.reduce([1,2],array=[1,2])
np.add.reduce([1,2],foo=1)
np.add.reduce([1,2],axis=0,sig='dd->d')
np.maximum.reduce([])
np.maximum.reduce([],initial=-1)
np.maximum.reduce(np.zeros((0,3)))
np.maximum.reduce(np.zeros((3,0)),axis=0)
np.maximum.reduce([1.0,3],where=[True,False])
np.subtract.reduce([1,2,3])
np.subtract.reduce(np.arange(6).reshape(2,3),axis=(0,1))
np.subtract.reduce(np.arange(6).reshape(2,3),axis=None)
np.subtract.reduce(np.arange(6).reshape(2,3),axis=())
np.subtract.reduce([])
np.subtract.reduce([],initial=5)
np.sqrt.reduce([1.0])
np.modf.reduce([1.0])
np.divmod.reduce([1.0])
sys.modules['numpy._core._multiarray_umath'].clip.reduce([1.0])
np.add.reduce([[1,2],[3]])
np.logical_and.reduce([])
np.bitwise_and.reduce([])
np.multiply.reduce([1.5,2,3])
np.multiply.reduce([1,2,3],dtype=complex)
class S(np.ndarray): pass;; np.add.reduce(np.arange(3).view(S))
class S(np.ndarray): pass;; np.add.reduce(np.arange(6).reshape(2,3).view(S))
class S(np.ndarray): pass;; np.add.reduce(np.arange(6).reshape(2,3),out=np.zeros(3).view(S))
class S(np.ndarray): pass;; np.add.reduce(np.arange(6).reshape(2,3).view(S),out=np.zeros(3))
class S(np.ndarray):\n  def __array_wrap__(s,arr,context=None,return_scalar=False): return ('w',type(arr).__name__,context,return_scalar);; [np.add.reduce(np.arange(3).view(S)),np.add.reduce(np.arange(6).reshape(2,3).view(S)),np.add.reduce(np.arange(3).view(S),out=...),np.add.reduce(np.arange(3),out=np.zeros((),'i8').view(S))]
class A:\n  def __array__(self,dtype=None,copy=None): return np.arange(3.0);; np.add.reduce(A())

# late: needs F-object
np.add.reduce(np.arange(6).reshape(2,3),initial=[5])
np.add.reduce(np.arange(6).reshape(2,3),initial=[5,6])
np.add.reduce(np.arange(6).reshape(2,3),initial='a')
np.add.reduce(np.arange(6).reshape(2,3),where=None)

np.maximum.reduce([1,3,2])
np.maximum.reduce([1.0,3],where=[True,False],initial=0)
np.minimum.reduce(np.arange(6).reshape(2,3),axis=None)
np.logical_and.reduce([1,1,0])
np.logical_or.reduce([[1,0],[0,0]])
np.logical_or.reduce([[1,0],[0,0]],axis=None)
np.logical_and.reduce([1.5,1])

# late: needs W-strings
np.add.reduce('ab')
np.add.reduce([1,'a'])

np.bitwise_and.reduce([7,3])
""")
def test_reduce(line, late):
    same_line(line, late)


# Each call has several mistakes, and the first one that NumPy looks at decides about the error.
@lines(r"""
np.add.reduce(5,(0,1),'M8[s]')
np.add.reduce([5],'a','>i4')
np.add.reduce([5],0,'>i4',out=3)
np.add.reduce(1.5,axis='a',where=np.array(1.0))
np.add.reduce(1.5,axis='a',where=np.array([1]))
np.add.reduceat(1.5,0,axis=1.0)
np.add.reduceat(1.5,0,(0,0),'i4',out='a')
np.add.reduceat(5,np.array([[0,1]]),axis='a')
np.add.reduceat(5,np.array([[0,1]]),dtype='x')
np.add.reduceat(5,np.array([0,1],'u8'),axis=3)
np.add.reduceat([[1,2],[3]],np.array([0.0]))
""")
def test_order_of_errors(line, late):
    same_line(line, late)


@lines(r"""
np.add.accumulate([1.0,2,3])
np.add.accumulate(np.arange(6).reshape(2,3))
np.add.accumulate(np.arange(6).reshape(2,3),1)
np.add.accumulate(np.arange(6).reshape(2,3),-1)
np.add.accumulate(np.arange(6).reshape(2,3),axis=None)
np.add.accumulate(np.arange(6),axis=None)
np.add.accumulate(np.arange(6).reshape(2,3),axis=(0,1))
np.add.accumulate(np.arange(6).reshape(2,3),axis=(0,))
np.add.accumulate(np.arange(6).reshape(2,3),axis=())
np.add.accumulate(np.arange(6).reshape(2,3),axis=5)
np.add.accumulate(np.arange(6).reshape(2,3),0,'f4')
np.add.accumulate(np.arange(6,dtype='u1'))
np.add.accumulate(5)
np.add.accumulate(5,axis=None)
np.add.accumulate([])
np.add.accumulate([1,2],0,None,np.zeros(2,'i8'))
o=np.zeros(2,'i8');; np.add.accumulate([1,2],out=o) is o
np.add.accumulate([1,2],out=np.zeros(3))
np.add.accumulate([1,2],0,None,...)
np.add.accumulate([1,2],out=...)
np.add.accumulate([1,2],keepdims=True)
np.add.accumulate([1,2],where=True)
np.add.accumulate([1,2],0,None,None,1)
np.add.accumulate()
np.sqrt.accumulate([1])
np.divmod.accumulate([1])
np.maximum.accumulate([])
np.subtract.accumulate(np.arange(6.0).reshape(2,3).T,axis=1)
class S(np.ndarray): pass;; np.add.accumulate(np.arange(3).view(S))
np.add.reduceat(np.arange(8),[0,4,1,5])
np.add.reduceat(np.arange(8),[0,4,1,5],0)
np.add.reduceat(np.arange(8.0).reshape(2,4),[0,2],axis=1)
np.add.reduceat(np.arange(8.0).reshape(2,4),[0,2],axis=None)
np.add.reduceat(np.arange(8.0).reshape(2,4),[0,2])
np.add.reduceat(np.arange(8.0).reshape(2,4),[0,1],axis=(0,1))
np.add.reduceat(np.arange(8),[0,8])
np.add.reduceat(np.arange(8),[-1])
np.add.reduceat(np.arange(8),[])
np.add.reduceat(np.arange(8),np.array([],'i8'))
np.add.reduceat(np.arange(8),5)
np.add.reduceat(np.arange(8),[[0,1]])
np.add.reduceat(np.arange(8),[0.5])
np.add.reduceat(np.arange(8),np.array([1.0]))
np.add.reduceat(np.arange(8),np.array([1],'u8'))
np.add.reduceat(np.arange(8),np.array([1],'i2'))
np.add.reduceat(np.arange(8),['a'])
np.add.reduceat(np.arange(8),None)
np.add.reduceat(np.arange(8),(1,2))
np.add.reduceat(np.arange(8),np.array(1))
np.add.reduceat(np.arange(8),[1,2],0,'f4',np.zeros(2,'f4'))
np.add.reduceat(np.arange(8),[1,2],0,'f4',...)
np.add.reduceat(np.arange(8),[1,2],0,'f4',None,1)
np.add.reduceat(np.arange(8),[1,2],out=np.zeros(3,'i8'))
np.add.reduceat(np.arange(8))
np.add.reduceat(np.arange(8),indices=[1,2])
np.add.reduceat(5,[0])
np.sqrt.reduceat(5,[0])
class S(np.ndarray): pass;; np.add.reduceat(np.arange(3).view(S),[0,1])

np.maximum.accumulate([1,3,2,5])
""")
def test_accumulate(line, late):
    same_line(line, late)


def test_accumulate_without_loop():
    """NumPy has another message once somebody has compared a truth value with an `int64`."""
    forget()
    same_line("np.greater.accumulate([1,2,3])")


@lines(r"""
np.add.at([1,2],0,1)
np.add.at(np.arange(3),0)
np.sqrt.at(np.arange(3.0),0,1)
np.add.at()
np.add.at(np.arange(3))
np.add.at(np.arange(3),0,1,2)
np.add.at(a=np.arange(3),indices=0,b=1)
np.modf.at(np.arange(3.0),0)
np.divmod.at(np.arange(3.0),0,1)
sys.modules['numpy._core._multiarray_umath'].clip.at(np.arange(3.0),0,1)
np.vecdot.at(np.arange(3.0),0,1)
a=np.arange(3);; np.add.at(a,[0,0,1],1);; a
a=np.arange(3);; np.add.at(a,[0,0,1],[1,2,3]);; a
a=np.arange(3);; np.add.at(a,(),5);; a
a=np.arange(3);; np.add.at(a,...,5);; a
a=np.arange(3);; np.add.at(a,None,5);; a
a=np.arange(6.0).reshape(2,3);; np.add.at(a,(slice(None),[0,0]),5);; a
a=np.arange(6.0).reshape(2,3);; np.add.at(a,[True,False],5);; a
a=np.arange(3);; np.add.at(a,[7],1);; a
a=np.arange(3);; np.add.at(a,'a',1);; a
a=np.arange(3);; np.add.at(a,[0,1],[1,2,3]);; a
a=np.arange(3);; np.add.at(a,[0,1],1.5);; a
a=np.arange(3.0);; np.sqrt.at(a,[1,2,2]);; a
a=np.arange(3.0);; np.negative.at(a,[1,1,2]);; a
a=np.arange(3);; np.add.at(a,[0,1],'a');; a
a=np.arange(3);; np.add.at(a,'a','a')
a=np.arange(3);; np.add.at(a,[7],'a')
np.add.at([1,2],'a','a')
class E:\n  def __array__(self,dtype=None,copy=None): a.resize((1,),refcheck=False); return np.arange(3.);; a=np.zeros(50);; np.add.at(a,[1,2,3],E())
class E:\n  def __array__(self,dtype=None,copy=None): a.shape=(25,2); return np.arange(2.);; a=np.zeros(50);; np.add.at(a,[1,2,1],E());; a
""")
def test_at(line, late):
    same_line(line, late)


def test_at_read_only():
    """NumPy writes to arrays that are not writeable (docs/ARCHITECTURE.md, section 11)."""
    a = np().arange(3)
    a.flags.writeable = False
    with pytest.raises(ValueError, match="^assignment destination is read-only$"):
        np().add.at(a, [0, 1], 1)
    assert a.tolist() == [0, 1, 2]


def test_at_short_second_operand():
    """NumPy reads what lies behind `b` in memory (docs/ARCHITECTURE.md, section 11)."""
    a, b = np().array([0, 0, 0]), np().array([1, 10, 100, 1000])[:2]
    np().add.at(a, np().array([[0, 1], [1, 1]]), b)
    assert a.tolist() == [1, 21, 0]


@lines(r"""
np.arange(6).reshape(2,3).cumsum()
np.arange(6).reshape(2,3).cumsum(0)
np.arange(6).reshape(2,3).cumsum(-1)
np.arange(6).reshape(2,3).cumsum(5)
np.arange(6).reshape(2,3).cumsum(axis='a')
np.arange(6).reshape(2,3).cumsum(0,'f4')
np.arange(6).reshape(2,3).cumsum(0,'>f4')
np.arange(6).reshape(2,3).cumsum(dtype='>f4',out=np.zeros(6))
np.arange(6).reshape(2,3).cumsum(out=np.zeros(5))
np.arange(6).reshape(2,3).cumsum(out=5)
o=np.zeros(6,'i8');; np.arange(6).cumsum(out=o) is o
np.arange(6).reshape(2,3).T.cumsum()
np.arange(6).cumprod()
np.array(5).cumsum()
np.array(5).cumsum(0)
np.array(5).cumsum(-1)
np.array(5).cumsum(1)
np.array([],'f4').cumsum()
np.array([True,True]).cumsum()
np.array([1.5,2]).cumprod(dtype=complex)
class S(np.ndarray): pass;; np.arange(6).view(S).reshape(2,3).cumsum()
class S(np.ndarray): pass;; np.arange(6).view(S).reshape(2,3).cumsum(1)
class S(np.ndarray): pass;; np.array(5).view(S).cumsum()

# late: needs Y3 (Y3 and W-index are there, but the method diagonal is not)
np.arange(6).reshape(2,3).trace()
np.arange(6).reshape(2,3).trace(1)
np.arange(6).reshape(2,3).trace(-1)
np.arange(6).reshape(2,3).trace(5)
np.arange(6).reshape(2,3).trace(axis1=1,axis2=0)
np.arange(6).reshape(2,3).trace(axis1=0,axis2=0)
np.arange(6).reshape(2,3).trace(axis1=5)
np.arange(6).trace()
np.arange(24).reshape(2,3,4).trace()
np.arange(24).reshape(2,3,4).trace(0,1,2,'f4')
o=np.zeros(4);; np.arange(24).reshape(2,3,4).trace(out=o) is o
np.arange(24).reshape(2,3,4).trace(out=np.zeros(3))
class S(np.ndarray): pass;; np.arange(6).view(S).reshape(2,3).trace()
class S(np.ndarray): pass;; np.arange(24).view(S).reshape(2,3,4).trace()

np.array([1.234,5.678]).round(1)
np.arange(1000,1005).round(-1)
np.array([1.5+2.5j]).conj()
""")
def test_methods_of_arrays(line, late):
    same_line(line, late)
