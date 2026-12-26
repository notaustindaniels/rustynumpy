"""`__array_ufunc__`, `__array_wrap__` and `__array_priority__`. Every line runs with both libraries."""

from conftest import lines, same, same_line


@lines(r"""
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return (ufunc is np.add,method,len(inputs),inputs[0] is self,{k:str(v) for k,v in kwargs.items()});; a=A();; [np.add(a,1),np.add(a,1,out=None),np.add(a,1,None),np.add(a,1,sig='dd->d'),np.add(a,1,signature='dd->d'),np.add(a,1,foo=3,order='F'),np.add(a,1,dtype='f4',casting='no'),np.add(a,1,where=True),np.add(a,1,where=[1]),np.add(a,1,out=5),np.add(a,1,5),np.add(a,1,out=(5,)),np.add(a,1,out=...)]
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return (method,len(inputs),kwargs);; a=A();; [np.add.reduce(a),np.add.reduce(a,0),np.add.reduce(a,axis=1),np.add.reduce(a,0,'f4',None,True,5,None),np.add.reduce(a,0,'f4',(1,),True),np.add.reduce(a,keepdims=False),np.add.reduce(a,None,None,None),np.add.reduce(a,where=3),np.add.reduce(a,out=5),np.add.reduce(a,out=(5,)),np.add.reduce(a,out=None),np.add.reduce(a,out=...)]
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return (method,len(inputs),kwargs);; a=A();; [np.add.accumulate(a),np.add.accumulate(a,0),np.add.accumulate(a,axis=1),np.add.accumulate(a,0,'f4',None),np.add.accumulate(a,0,'f4',(1,)),np.add.accumulate(a,None,None,None),np.add.accumulate(a,out=5),np.add.accumulate(a,out=(5,)),np.add.accumulate(a,out=None)]
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return (method,len(inputs),kwargs);; a=A();; [np.add.reduceat(a,1),np.add.reduceat(a,[1],0),np.add.reduceat(a,a,axis=1),np.add.reduceat(1,a,0,'f4',None),np.add.reduceat(a,3,0,'f4',(1,)),np.add.reduceat(a,3,None,None,None),np.add.reduceat(a,3,out=5),np.add.reduceat(a,indices=3,out=(5,)),np.add.reduceat(a,3,out=None)]
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return (method,len(inputs),kwargs);; a=A();; [np.add.at(a,1,2),np.add.at(np.arange(3),a,2),np.add.at(np.arange(3),1,a),np.sqrt.at(a,1)]
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return (method,len(inputs),kwargs);; a=A();; [np.add.outer(a,1),np.add.outer(1,a),np.add.outer(1,a,out=5),np.add.outer(1,a,None),np.add.outer(1,a,dtype=3)]
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return (method,len(inputs),kwargs);; a=A();; [np.modf(a),np.modf(a,1),np.modf(a,1,2),np.modf(a,None,2),np.modf(a,None,None),np.modf(1,a),np.modf(1,out=(None,a)),np.modf(1,out=(a,None))]
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return (method,len(inputs),kwargs);; a=A();; np.modf(a,out=5)
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return (method,len(inputs),kwargs);; a=A();; np.modf(a,out=(1,))
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return (method,len(inputs),kwargs);; a=A();; np.add(a,1,sig='dd->d',signature='dd->d')
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return (method,len(inputs),kwargs);; a=A();; np.add(a,1,sig='dd->d',dtype='d')
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return (method,len(inputs),kwargs);; a=A();; np.add(a)
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return (method,len(inputs),kwargs);; a=A();; np.add(a,1,2,3)
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return (method,len(inputs),kwargs);; a=A();; np.add(a,1,2,out=3)
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return (method,len(inputs),kwargs);; a=A();; np.add([1.0],[2.0],where=a)
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return (method,len(inputs),kwargs);; a=A();; np.add.reduce([1.0],where=a)
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return (method,len(inputs),kwargs);; a=A();; np.add.reduce([1.0],0,None,None,False,0,a)
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return (method,len(inputs),kwargs);; a=A();; np.add.reduce(a,0,None,...)
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return (method,len(inputs),kwargs);; a=A();; np.add.reduce(a,foo=3)
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return (method,len(inputs),kwargs);; a=A();; np.matmul(a,1,axes=3,axis=5,keepdims=8)
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return (method,len(inputs),kwargs);; a=A();; np.arange(3)+a
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return (method,len(inputs),kwargs);; a=A();; b=np.arange(3);; b+=a;; b
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return (method,len(inputs),kwargs);; np.arange(3)==A()
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return NotImplemented\n  def __repr__(self): return 'mine';; np.add(A(),1)
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return NotImplemented\n  def __repr__(self): return 'mine';; np.add.reduce(A(),axis=1)
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return NotImplemented\n  def __repr__(self): return 'mine';; np.modf(1.0,A())
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): raise ValueError('mine');; np.add(A(),1)
class A: __array_ufunc__=None;; np.add(A(),1)
class A: __array_ufunc__=None;; np.add(1,2,out=A())
class A: __array_ufunc__=None;; np.add([1],[2],where=A())
class A: __array_ufunc__=None;; np.add.at(A(),1,2)
class A: __array_ufunc__=None;; np.add.reduce(A())
class A: __array_ufunc__=None;; np.arange(3)+A()
class A:\n  __array_ufunc__=None\n  def __radd__(s,o): return 'radd';; np.arange(3)+A()
class A: __array_ufunc__=None;; a=A();; a.__array_ufunc__=lambda *x,**k: 5;; np.add(a,1)
class A: __array_ufunc__=5;; np.add(A(),1)
class A: pass;; a=A();; a.__array_ufunc__=lambda *x,**k: 5;; np.add(a,np.zeros(2),out=np.zeros(1)) if 0 else 1
class A:\n  @staticmethod\n  def __array_ufunc__(*a,**k): return len(a);; np.add(A(),1)
class A:\n  @classmethod\n  def __array_ufunc__(*a,**k): return len(a);; np.add(A(),1)
class A:\n  @property\n  def __array_ufunc__(s): raise ValueError('prop');; np.add(A(),1)
L=[]\ndef m(n):\n  def f(self,*a,**k): L.append(n); return NotImplemented\n  return f\nclass A:\n  __array_ufunc__=m('A')\n  __repr__=lambda s: type(s).__name__\nclass B(A): __array_ufunc__=m('B')\nclass C:\n  __array_ufunc__=m('C')\n  __repr__=lambda s: type(s).__name__\nclass D(A): __array_ufunc__=m('D')\ndef t(*a,**k):\n  L.clear()\n  try: r=np.clip.__class__ and sys.modules['numpy._core._multiarray_umath'].clip(*a,**k)\n  except TypeError as e: r=str(e)\n  return (tuple(L), r);; [t(A(),B(),C()),t(B(),A(),C()),t(A(),A(),A()),t(C(),D(),A()),t(A(),D(),B()),t(1,2,3,out=C()),t(A(),1,2,out=B()),t(1,2,3,where=A()),t(A(),1,1,where=D())]
class S(np.ndarray):\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return ('S',method,[type(i).__name__ for i in inputs]);; a=np.arange(3).view(S);; [np.add(a,1),np.add(1,a),np.add.reduce(a),a+1,1+a,a.sum() if 0 else 1,a==1,-a,a.cumsum(),a.conj()]
class S(np.ndarray): __array_ufunc__=None;; np.add(np.arange(3.0).view(S),1)
class S(np.ndarray): __array_ufunc__=None;; np.arange(3.0).view(S)+1
class A:\n  def __array_ufunc__(self,*a,**k): return 5;; np.arange(3).__array_ufunc__(np.add,'__call__',np.arange(3),A())
np.arange(3).__array_ufunc__(np.add,'__call__',np.arange(3),1)
np.arange(3).__array_ufunc__(np.add,'reduce',np.arange(3),axis=0)
np.arange(3).__array_ufunc__(np.add,'reduce',np.arange(3),out=(np.zeros((),'i8'),))
np.arange(3).__array_ufunc__(np.add,'nope',np.arange(3))
np.arange(3).__array_ufunc__(np.add,5,np.arange(3))
np.arange(3).__array_ufunc__(np.add)
np.arange(3).__array_ufunc__(np.add,'__call__')
np.arange(3).__array_ufunc__(np.add,ufunc=5)
np.arange(3).__array_ufunc__(5,'__call__')
np.arange(3).__array_ufunc__()
class A: __array_ufunc__=None;; np.arange(3).__array_ufunc__(np.add,'__call__',1,A())

# late: needs Y6
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return NotImplemented\n  def __repr__(self): return 'mine';; np.add(A(),1,out=np.zeros(3))
class A:\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return NotImplemented\n  def __repr__(self): return 'mine';; np.arange(3)+A()
class S(np.ndarray):\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return super().__array_ufunc__(ufunc,method,*inputs,**kwargs);; a=np.arange(3.0).view(S);; [np.add(a,1),np.add(1,a,out=a),np.add.reduce(a),a+1,1+a,np.add.outer(a,a)]
class S(np.ndarray):\n  def __array_ufunc__(self,ufunc,method,*inputs,**kwargs): return super().__array_ufunc__(ufunc,'nope',*inputs,**kwargs);; np.add(np.arange(3.0).view(S),1)
""")
def test_array_ufunc(line, late):
    same_line(line, late)


WRAP = r"""
class W:
    __array_priority__ = 5
    def __array__(self, dtype=None, copy=None):
        return np.arange(3.0)
    def __array_wrap__(self, arr, context=None, return_scalar=False):
        shown = context and (context[0].__name__, [type(a).__name__ for a in context[1]], context[2])
        return ("W", type(arr).__name__, shown, return_scalar)
class V(W):
    __array_priority__ = 6
class O(W):
    def __array_wrap__(self, arr):
        return ("old", type(arr).__name__)
class P(W):
    def __array_wrap__(self, arr, context):
        return ("middle", type(arr).__name__)
class Bad(W):
    def __array_wrap__(self, arr, context=None, return_scalar=False):
        raise ValueError("wrap")
class Bad2(W):
    def __array_wrap__(self, arr, context=None, return_scalar=False):
        raise TypeError("wrap")
class N(W):
    __array_wrap__ = None
class F(W):
    __array_wrap__ = 5
class S(np.ndarray):
    __array_priority__ = 3
    def __array_wrap__(self, arr, context=None, return_scalar=False):
        return ("S", type(arr).__name__, context and len(context[1]), return_scalar)
class T(np.ndarray):
    def __array_finalize__(self, other):
        self.seen = type(other).__name__
class Same(np.ndarray):
    pass
""".strip("\n")

@lines(r"""
np.sqrt(W())
np.sqrt(W(),order='F',dtype='f4')
np.sqrt(W(),out=...)
np.sqrt(W(),out=np.zeros(3))
np.sqrt(W(),out=None)
np.sqrt(W(),np.zeros(3))
np.add(W(),V())
np.add(V(),W())
np.add(W(),W())
np.add(1,W())
np.add(W(),np.arange(3))
np.add(np.arange(3),W())
np.sqrt(O())
np.sqrt(P())
np.sqrt(Bad())
np.sqrt(Bad2())
np.sqrt(N())
np.sqrt(F())
np.modf(W())
np.modf(W(),out=(None,np.zeros(3)))
np.modf(W(),None,np.zeros(3))
np.modf(1.0,out=(np.zeros(()).view(S),None))
np.add.reduce(W())
np.add.reduce(W(),out=...)
np.add.reduce(W(),keepdims=True)
np.add.accumulate(W())
np.add.reduceat(W(),[0,1])
np.add.outer(W(),1)
np.add.outer(W(),W())
np.add(np.zeros(3).view(S),1)
np.add(np.zeros(3).view(S),W())
np.add(np.zeros(()).view(S),1)
np.add(1,2,out=np.zeros(()).view(S))
np.add(np.zeros(()).view(S),1,out=np.zeros(()))
np.add(np.zeros(3).view(S),1,subok=False)
np.add(W(),1,subok=False)
np.add(np.zeros(3).view(Same),1)
np.add(np.zeros(()).view(Same),1)
np.add(np.zeros(3).view(Same),1,subok=False)
np.add(np.zeros(3).view(Same),np.zeros(3).view(S))
np.add(np.zeros(3).view(T),1).seen
np.add(np.zeros(3),1,out=np.zeros(3).view(T)).seen
np.add(np.zeros(3).view(T),1,out=np.zeros(3)).__class__.__name__
np.add.reduce(np.zeros((2,3)).view(T)).seen
np.zeros(3).view(T).cumsum().seen
type(np.add.reduce(np.zeros(3).view(T))).__name__ in ('float64','ndarray','T')
np.arange(3)+W()
W()+np.arange(3) if hasattr(W,'__add__') else 0
np.zeros(3).view(S)+np.zeros(3)
np.zeros(3)+np.zeros(3).view(S)
""")
def test_array_wrap(line, late):
    same_line(WRAP + "\n;; " + line, late)


def test_masked_priority():
    def run():
        class A(np.ndarray):
            __array_priority__ = 1.5

        class B(np.ndarray):
            __array_priority__ = 1

        class C(A):
            pass

        x = np.arange(3.0)
        out = []
        for left in (x, x.view(A), x.view(B), x.view(C)):
            for right in (x, x.view(A), x.view(B), x.view(C)):
                out.append(type(np.add(left, right)).__name__)
        return out

    same(run)
