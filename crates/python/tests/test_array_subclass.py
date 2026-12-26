"""Subclasses: `__array_finalize__`, `__array_wrap__`, and what keeps their type. Every line runs with both libraries."""

from conftest import lines, same_line


@lines(r"""
class W(np.ndarray):\n  def __array_wrap__(self, arr, context=None): return 'old';; np.arange(3).view(W)+1
class W(np.ndarray):\n  def __array_wrap__(self, arr): return 'older';; np.arange(3).view(W)+1
class W(np.ndarray):\n  __array_wrap__=None;; np.arange(3).view(W)+1
class W(np.ndarray):\n  __array_wrap__=5;; np.arange(3).view(W)+1
class Sub(np.ndarray): pass;; np.arange(3).view(Sub).__array_wrap__(np.arange(4))
class Sub(np.ndarray): pass;; np.arange(3).view(Sub).__array_wrap__(np.array(4),None,True)
class Sub(np.ndarray): pass;; np.arange(3).view(Sub).__array_wrap__(np.arange(4).view(Sub))
class Sub(np.ndarray): pass;; np.array(3).view(Sub)+1
class Sub(np.ndarray): pass;; np.array(3).view(Sub)[()]
class Sub(np.ndarray): pass;; np.array(3).view(Sub)[...]
class Sub(np.ndarray): pass;; import copy;; copy.deepcopy(np.arange(3).view(Sub))
class Sub(np.ndarray): pass;; import copy;; copy.copy(np.arange(3).view(Sub))
class Sub(np.ndarray): pass;; a=np.arange(3).view(Sub);; a.x=5;; (a.__reduce__()[2], a.__dict__, a[1:].__dict__)
class Sub(np.ndarray):\n  def __getitem__(self,i): return np.ndarray.__getitem__(self,i).view(np.ndarray);; a=np.arange(3).view(Sub);; a[1:]=9;; a
class Sub(np.ndarray):\n  def __getitem__(self,i): return 5;; a=np.arange(3).view(Sub);; a[1:]=9;; a
class Sub(np.ndarray):\n  def __getitem__(self,i): return 5;; a=np.arange(3).view(Sub);; a[1]=9;; a.view(np.ndarray)
class Sub(np.ndarray):\n  def __len__(self): return 1;; a=np.arange(3).view(Sub);; len(a)
class Sub(np.ndarray):\n  __slots__=('x',);; a=np.arange(3).view(Sub);; a.x=5;; a.x
class Sub(np.ndarray):\n  __slots__=();; a=np.arange(3).view(Sub);; a.x=5;; a.x
class Sub(np.ndarray): pass;; import weakref;; a=np.arange(3).view(Sub);; w=weakref.ref(a);; b=w() is a;; del a;; (b, w())
class Sub(np.ndarray): pass;; hash(np.arange(3).view(Sub))
class Sub(np.ndarray): pass;; np.arange(3).view(Sub).T.base.__class__
class Sub(np.ndarray): pass;; a=np.arange(6).view(Sub);; b=a[1:];; c=b[1:];; (c.base is b, c.base is a, b.base is a, type(a.base))
class Sub(np.ndarray): pass;; a=np.arange(6);; b=a.view(Sub);; c=b.view(np.ndarray);; d=c[1:];; (c.base is b, c.base is a, d.base is a, d.base is b, d.base is c)
class Sub(np.ndarray): pass;; Sub[int]
class Sub(np.ndarray): pass;; Sub[()]
class Sub(np.ndarray): pass;; np.arange(4).view(Sub)
class Sub(np.ndarray): pass;; np.arange(4).view(Sub)[1:]
class Sub(np.ndarray): pass;; np.arange(4).view(Sub)[1]
class Sub(np.ndarray): pass;; np.arange(4).view(Sub)[...]
class Sub(np.ndarray): pass;; np.arange(4).view(Sub)+1
class Sub(np.ndarray): pass;; 1+np.arange(4).view(Sub)
class Sub(np.ndarray): pass;; np.arange(4)+np.arange(4).view(Sub)
class Sub(np.ndarray): pass;; np.arange(4).view(Sub).reshape(2,2).T.copy()
class Sub(np.ndarray): pass;; np.arange(4).view(Sub).astype('f4')
class Sub(np.ndarray): pass;; np.arange(4).view(Sub).astype('f4',subok=False)
class Sub(np.ndarray): pass;; np.arange(4).view(Sub).flatten()
class Sub(np.ndarray): pass;; np.arange(4).view(Sub).ravel()
class Sub(np.ndarray): pass;; np.arange(4).view(Sub).__array__()
class Sub(np.ndarray): pass;; np.arange(4).view(Sub).__array__('f4')
class Sub(np.ndarray): pass;; np.arange(4).view(Sub).byteswap()
class Sub(np.ndarray): pass;; np.arange(4).view(Sub).getfield('i4')
class Sub(np.ndarray): pass;; np.arange(4).view(Sub).conj()
class Sub(np.ndarray): pass;; np.arange(4).view(Sub).view(np.ndarray)
class Sub(np.ndarray): pass;; np.arange(4).view(Sub).base
class Sub(np.ndarray): pass;; Sub((2,),'i4',bytearray(8))
class Sub(np.ndarray): pass;; np.arange(4).view(Sub)=='a'
class Sub(np.ndarray): pass;; a=np.arange(4).view(Sub);; a[1:]=5;; a
class Sub(np.ndarray): pass;; a=np.arange(4).view(Sub);; a+=1;; a
class Sub(np.ndarray): pass;; np.arange(4).view(Sub).squeeze()
class Sub(np.ndarray): pass;; np.arange(4).view(Sub).real
class Sub(np.ndarray): pass;; np.arange(4).view(Sub).__reduce__()[1]
L=[]\nclass F(np.ndarray):\n  def __array_finalize__(self,o): L.append((type(o).__name__, self.shape));; a=np.arange(4).view(F);; b=a[1:];; c=a.copy();; d=a.reshape(2,2);; e=a.T;; f=F(3);; g=a+a;; h=a[1];; i=a.astype('f4');; a.shape=(2,2);; L
class F(np.ndarray):\n  def __array_finalize__(self,o): raise ValueError('fin');; np.arange(4).view(F)
class F(np.ndarray):\n  __array_finalize__ = None;; np.arange(4).view(F)
class F(np.ndarray):\n  __array_finalize__ = 5;; np.arange(4).view(F)
class S(np.ndarray):\n  __array_priority__=100\n  def __radd__(s,o): return 'radd';; np.arange(3)+np.arange(3).view(S)

# late: needs Y5
class W(np.ndarray):\n  def __array_wrap__(self, arr, context=None, return_scalar=False): return (type(arr).__name__, return_scalar, context and len(context));; np.arange(3).view(W)+1

# late: needs W-compare
class Sub(np.ndarray): pass;; np.arange(4).view(Sub)==1

# late: needs Y4
class Sub(np.ndarray):\n  def __new__(cls, x): return np.asarray(x).view(cls) if hasattr(np,'asarray') else np.array(x).view(cls);; Sub([1,2]).dtype
""")
def test_subclass(line, late):
    same_line(line, late)
