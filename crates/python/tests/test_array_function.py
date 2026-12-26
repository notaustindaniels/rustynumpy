"""`__array_function__` and `like=`. Every line runs with both libraries."""

import gc
import sys

import pytest

from conftest import compiled, lines, same_line

START = r"""
from numpy._core._multiarray_umath import _ArrayFunctionDispatcher as D, _get_implementing_args as G
""".strip("\n")

CLASSES = r"""
class A:
    def __array_function__(self, func, types, args, kwargs):
        return ("A", func.__name__, [t.__name__ for t in types], len(args), kwargs)
class No:
    def __array_function__(self, func, types, args, kwargs):
        return NotImplemented
class SubNo(No): pass
class Bad:
    def __array_function__(self, func, types, args, kwargs):
        raise ValueError("bad")
class S(np.ndarray):
    pass
class T(np.ndarray):
    def __array_function__(self, func, types, args, kwargs):
        return ("T", func.__name__, [t.__name__ for t in types])
class SubA(A):
    def __array_function__(self, func, types, args, kwargs):
        return ("SubA", [t.__name__ for t in types])
class Named:
    def __str__(self): return 'name'
    def __call__(self, a): return a
class Off:
    __array_function__ = None
def _dispatcher(a, b=None, *, c=None):
    return (a, b)
def implementation(a, b=None, *, c=None):
    "doc"
    return ("impl", type(a).__name__, type(b).__name__, c)
f = D(_dispatcher, implementation)
f.__name__ = f.__qualname__ = "f"
f.__module__ = "numpy"
arr = np.arange(3)
""".strip("\n")


@lines(r"""
f(1)
f(1,2,c=3)
f(arr)
f(arr,arr,c=5)
f(arr.view(S))
f(A())
f(arr,A())
f(arr,b=A(),c=5)
f(arr.view(T))
f(arr,arr.view(T))
f(A(),SubA())
f(SubA(),A())
f(No())
f(arr,No())
f(No(),arr)
f(No(),SubNo())
f(No(),A())
f(Bad())
f(Off())
f()
f(1,2,3)
f(1,d=3)
f(1,a=2)
D(lambda a: 5, implementation)(1)
D(lambda a: None, implementation)(1)
D(lambda a: iter([a]), implementation)(A())
D(lambda a: [a], implementation)(A())
D(lambda *a: 1/0, implementation)(1)
D(_dispatcher, implementation)._implementation is implementation
D(_dispatcher, 5)
D(5, implementation)
D(None, implementation)(arr, 5)
D(None, implementation)(arr)
D(None, implementation)(A(), 5, c=8)
D(None, implementation)(No(), 5)
D(None, implementation)(7, 5)
D(None, Named())(a=7)
str(f) == str(implementation)
repr(f).replace(hex(id(f)), 'ADDRESS')
repr(D(_dispatcher, implementation))
f.__reduce__()
f.__reduce__(5)
f.__dict__
f.__doc__
f.foo=5;; f.foo
f.__name__
D.__name__, D.__module__, D.__qualname__
class U(D): pass
f.__get__(None, 5) is f
f.__get__(5)()
class K: m = f;; K().m()
class K: m = f;; K().m(A())
class K: m = f;; K.m is f
callable(f), type(f.__call__).__name__
D.__flags__ & (1<<8|1<<10|1<<11|1<<14|1<<17)
arr.__array_function__(implementation,(np.ndarray,),(1,),{})
arr.__array_function__(f,(np.ndarray,S),(A(),),{'c':3})
arr.__array_function__(f,(np.ndarray,A),(1,),{})
arr.__array_function__(f,[np.ndarray],(1,),{})
arr.__array_function__(f,iter([np.ndarray]),(1,),{})
arr.__array_function__(f,5,(1,),{})
arr.__array_function__(f,(5,),(1,),{})
arr.__array_function__(f,(np.ndarray,),[1],{})
arr.__array_function__(f,(np.ndarray,),(1,),[])
arr.__array_function__(f,(np.ndarray,),(1,))
arr.__array_function__(func=f,types=(np.ndarray,),args=(1,),kwargs={})
arr.__array_function__(f,(),(1,),{},5)
arr.__array_function__(5,(),(1,),{})
[type(x).__name__ for x in G([arr,1,A(),SubA(),arr])]
[type(x).__name__ for x in G((arr,arr.view(S),arr.view(T)))]
[type(x).__name__ for x in G((1,2,Off()))]
G(5)
G()
G([],1)
len(G([type('X%d'%i,(A,),{})() for i in range(64)]))
len(G([type('X%d'%i,(A,),{})() for i in range(65)]))
np.array(1,like=A())
np.array([1,2],dtype='f4',like=A())
np.array([1,2],like=arr)
np.array([1,2],like=None)
np.array([1,2],like=5)
np.array([1,2],like=Off())
np.array([1,2],like=No())
np.array([1,2],like=arr.view(T))
np.array([1,2],like=arr.view(S))
np.array(object=[1,2],like=Bad())
np.zeros(3,like=A())
np.zeros(3,like=arr)
np.empty((2,3),'f4',like=A())
np.arange(3,like=A())
np.arange(1,3,dtype='f4',like=A())
np.arange(3,like=5)
np.arange(3,like=arr)
np.array(1,dtype='nope',like=A())
""")
def test_array_function(line, late):
    same_line(START + "\n" + CLASSES + "\n;; " + line, late)


def test_arguments_of_the_dispatcher():
    # The real NumPy crashes.
    dispatcher = compiled("numpy._core._multiarray_umath")._ArrayFunctionDispatcher
    for args, message in [
        ((), "_ArrayFunctionDispatcher() takes exactly 2 positional arguments (0 given)"),
        ((len,), "_ArrayFunctionDispatcher() takes exactly 2 positional arguments (1 given)"),
    ]:
        with pytest.raises(TypeError) as e:
            dispatcher(*args)
        assert str(e.value) == message


def test_references():
    umath = compiled("numpy._core._multiarray_umath")

    class A:
        def __array_function__(self, func, types, args, kwargs):
            return NotImplemented if args[0] is None else 5

    def implementation(a, b=None):
        return b

    f = umath._ArrayFunctionDispatcher(lambda a, b=None: (a, b), implementation)
    f.__name__ = f.__qualname__ = "f"
    f.__module__ = "m"
    a, key, array = A(), object(), umath.arange(3)
    watched = (a, key, array, f, implementation, A)
    before = [sys.getrefcount(x) for x in watched]
    for _ in range(1000):
        f(a, key)
        f(key, b=key)
        f(array, key)
        umath.array(1, like=a)
        with pytest.raises(TypeError):
            f(None, a)
        with pytest.raises(TypeError):
            f(1, 2, 3)
    gc.collect()
    after = [sys.getrefcount(x) for x in watched]
    assert all(abs(x - y) < 10 for x, y in zip(before, after)), (before, after)
