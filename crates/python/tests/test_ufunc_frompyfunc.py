"""`np.frompyfunc`. Every line runs with both libraries."""

import gc
import sys
import weakref

from conftest import compiled, lines, same_line


@lines(r"""
f=np.frompyfunc(lambda x,y: x+y,2,1);; (f.nin,f.nout,f.nargs,f.ntypes,f.types,f.identity,f.signature,f.__name__,f.__doc__,repr(f))
f=np.frompyfunc(len,1,1);; (f.__name__,repr(f),str(f))
f=np.frompyfunc(len,1,1,identity=5);; f.identity
f=np.frompyfunc(len,1,1,identity=None);; f.identity
f=np.frompyfunc(len,1,1,identity=[1]);; f.identity
f=np.frompyfunc(func=len,nin=1,nout=1);; f.identity
f=np.frompyfunc(len,nin=1,nout=1);; f.identity
np.frompyfunc(len,1,1,5)
np.frompyfunc(len,1)
np.frompyfunc()
np.frompyfunc(5,1,1)
np.frompyfunc(len,'a',1)
np.frompyfunc(len,1,1.5)
np.frompyfunc(len,40,40)
np.frompyfunc(len,2**40,1)
np.frompyfunc(len,1,1,foo=1)
class C:\n  __name__=5\n  def __call__(s,x): return x;; np.frompyfunc(C(),1,1).__name__
class C:\n  __name__='\u00e4b'\n  def __call__(s,x): return x;; np.frompyfunc(C(),1,1).__name__
class C:\n  def __call__(s,x): return x;; np.frompyfunc(C(),1,1).__name__
f=np.frompyfunc(lambda x: x,1,1);; f.__name__='a'
f=np.frompyfunc(lambda x: x,1,1);; f.__doc__='mine';; f.__doc__
f=np.frompyfunc(lambda x: x,1,1);; f.foo=5;; (f.foo, f.__dict__)
f=np.frompyfunc(lambda x: x,1,1);; f(1,2,3)
f=np.frompyfunc(lambda x: x,1,1);; f.reduce([1])
f=np.frompyfunc(lambda *x: x,3,1);; f(1,2)

# late: needs F-object
f=np.frompyfunc(lambda x,y: x+y,2,1);; f([1,2],3)
f=np.frompyfunc(lambda x,y: x+y,2,1);; f(1,3)
f=np.frompyfunc(lambda x,y: x+y,2,1);; f('a','b')
f=np.frompyfunc(lambda x,y: x+y,2,1);; f(['a','b'],'b')
f=np.frompyfunc(lambda x,y: x+y,2,1);; f(1,'b')
f=np.frompyfunc(lambda x,y: x+y,2,1);; f([[1,2]],[[3],[4]])
f=np.frompyfunc(lambda x,y: x+y,2,1);; f([1,2],3,dtype='f8')
f=np.frompyfunc(lambda x,y: x+y,2,1);; f([1,2],3,out=np.zeros(2),casting='unsafe')
f=np.frompyfunc(lambda x,y: x+y,2,1);; f([1,2],3,out=np.zeros(2))
f=np.frompyfunc(lambda x,y: x+y,2,1);; f.reduce([1,2,3])
f=np.frompyfunc(lambda x,y: x+y,2,1);; f.reduce(np.arange(6).reshape(2,3),axis=None)
f=np.frompyfunc(lambda x,y: x+y,2,1);; f.reduce([])
f=np.frompyfunc(lambda x,y: x+y,2,1,identity=5);; (f.reduce([]), f.reduce([1]), f.reduce(np.arange(6).reshape(2,3),axis=None))
f=np.frompyfunc(lambda x,y: x+y,2,1,identity=None);; f.reduce(np.arange(6).reshape(2,3),axis=None)
f=np.frompyfunc(lambda x,y: x+y,2,1,identity=None);; f.reduce([])
f=np.frompyfunc(lambda x,y: x+y,2,1);; f.reduce([[1,2],[3,4]],initial=[9])
f=np.frompyfunc(lambda x,y: x+y,2,1);; f.reduce([[1],[2]],initial=[9])
f=np.frompyfunc(lambda x,y: x+y,2,1);; f.accumulate([1,2,3])
f=np.frompyfunc(lambda x,y: x+y,2,1);; f.reduceat([1,2,3],[0,1])
f=np.frompyfunc(lambda x,y: x+y,2,1);; f.outer([1,2,3],[0,1])
f=np.frompyfunc(lambda x: (x,x*2),1,2);; f([1,2])
f=np.frompyfunc(lambda x: (x,x*2),1,2);; f(1)
f=np.frompyfunc(lambda x: (x,),1,2);; f([1,2])
f=np.frompyfunc(lambda x: [x,x],1,2);; f([1,2])
f=np.frompyfunc(lambda x: 5,1,2);; f([1,2])
f=np.frompyfunc(lambda x: (x,),1,1);; f([1,2])
f=np.frompyfunc(lambda x: None,1,0);; f([1,2])
f=np.frompyfunc(lambda x: (),1,0);; f([1,2])
f=np.frompyfunc(lambda x: 5,1,0);; f([1,2])
f=np.frompyfunc(lambda: 5,0,1);; f()
f=np.frompyfunc(lambda x: 1/x,1,1);; f([1,0,2])
f=np.frompyfunc(lambda x: 1/x,1,1);; f([])
f=np.frompyfunc(lambda x: x,1,1);; f(np.arange(3.0))
f=np.frompyfunc(lambda x: type(x).__name__,1,1);; f(np.array(['a','b']))
f=np.frompyfunc(lambda x: x,1,1);; f(np.arange(3.0),where=[True,False,True],out=np.array([None,7,8]))
f=np.frompyfunc(lambda x: x,1,1);; f([1,2],signature='O->O')
f=np.frompyfunc(lambda x: x,1,1);; f([1,2],signature='d->d')
f=np.frompyfunc(lambda x: x,1,1);; f(5.0)
""")
def test_frompyfunc(line, late):
    same_line(line, late)


def test_objects_are_freed():
    """The function and the identity can refer to the ufunc."""
    umath = compiled("numpy._core._multiarray_umath")

    class Callable:
        def __call__(self, x):
            return x

    for cycle in (False, True):
        function, identity = Callable(), Callable()
        ufunc = umath.frompyfunc(function, 1, 1, identity=identity)
        assert ufunc.identity is identity
        if cycle:
            function.ufunc = identity.ufunc = ufunc
            ufunc.me = ufunc
        assert gc.is_tracked(ufunc)
        found = weakref.ref(function), weakref.ref(identity)
        del function, identity, ufunc
        if cycle:
            gc.collect()
        assert [r() for r in found] == [None, None]


def test_references():
    umath = compiled("numpy._core._multiarray_umath")
    function, identity = (lambda x: x), object()
    before = sys.getrefcount(function), sys.getrefcount(identity)
    for _ in range(1000):
        umath.frompyfunc(function, 1, 1, identity=identity).identity
    assert (sys.getrefcount(function), sys.getrefcount(identity)) == before
