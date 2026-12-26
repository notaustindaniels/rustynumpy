"""Types made with `TypeBuilder`: slots, memory, garbage collection, subclasses."""

import copy
import ctypes
import gc
import inspect
import pickle
import resource
import sys
import weakref

import pytest
from conftest import compiled, selftest


@pytest.fixture
def Node():
    return selftest().Node


def test_attributes_of_the_type(Node):
    assert Node.__module__ == "_rustynumpy" and Node.__qualname__ == Node.__name__ == "Node"
    assert repr(Node) == "<class '_rustynumpy.Node'>"
    assert Node.__doc__ is None and Node.__base__ is object
    assert "__weakref__" not in vars(Node) and "__dictoffset__" not in vars(Node)
    with pytest.raises(TypeError, match="cannot set 'x' attribute of immutable type '_rustynumpy.Node'"):
        Node.x = 1
    assert Node.add.__doc__ == "Add a child."
    assert str(inspect.signature(Node.add)) == "(self, child, /)"
    assert Node.first.__doc__ == "The first child." and Node.double.__doc__ is None
    assert type(vars(Node)["from_number"]).__name__ == "classmethod_descriptor"


def test_slots(Node):
    n = Node(5)
    assert repr(n) == str(n) == "Node(5, 0)"
    assert int(n) == 5 and bool(n) and not Node()
    assert (n + Node(2)).number == 7
    assert n**2 == (n, 2, None) and pow(n, 2, 3) == (n, 2, 3) and 2**n == (2, n, None)
    assert n == Node(5) and n != Node(6) and n != 5 and hash(n) == 5
    assert hash(Node(-1)) == -2, "-1 means an error"
    with pytest.raises(TypeError, match="unsupported operand"):
        n + 1
    with pytest.raises(TypeError, match="'<' not supported"):
        n < Node(6)
    a = object()
    n.add(a)
    assert len(n) == 1 and a in n and 3 not in n and n.children() == [a]
    assert n["key"] == (n, "key")
    n["x"] = 3
    assert n.x == 3 and vars(n) == {"x": 3}
    del n["x"]
    assert not hasattr(n, "x")
    with pytest.raises(TypeError, match="cannot be converted to|not.*str"):
        n[1] = 2
    assert bytes(n) == memoryview(n).tobytes() == (5).to_bytes(4, sys.byteorder)
    with pytest.raises(TypeError, match="not writable"):
        (ctypes.c_char * 4).from_buffer(n)


def test_properties(Node):
    n = Node(5)
    assert n.number == 5 and n.double == 10 and n.first is None
    n.first = "a"
    assert n.first == "a"
    n.first = "b"
    assert n.children() == ["b"]
    with pytest.raises(TypeError, match="cannot delete the first child"):
        del n.first
    for name in ("double", "number"):
        with pytest.raises(AttributeError):
            setattr(n, name, 3)


def test_arguments_of_new(Node):
    assert Node(number=3).number == 3
    for args, kwargs in [((1, 2), {}), (("a",), {}), ((), {"x": 1})]:
        with pytest.raises(TypeError):
            Node(*args, **kwargs)


def test_garbage_collection(Node):
    n = Node(1)
    n.add(n)
    n.self = n
    other = weakref.ref(n)
    assert gc.is_tracked(n)
    children = gc.get_referents(n)
    # Static types are not owned by their instances.
    assert Node not in children and children.count(n) == 1 and vars(n) in children
    del n, children
    gc.collect()
    assert other() is None


def test_weak_references(Node):
    seen = []
    n = Node(1)
    r = weakref.ref(n, seen.append)
    assert r() is n and weakref.getweakrefcount(n) == 1
    del n
    assert r() is None and seen == [r]


def test_subclasses(Node):
    class Sub(Node):
        """Mine."""

        def __new__(cls, number, extra):
            self = super().__new__(cls, number)
            self.extra = extra
            return self

        def __repr__(self):
            return "Sub"

    class Slots(Node):
        __slots__ = ("y",)

    s = Sub(4, "more")
    assert type(s) is Sub and s.number == 4 and s.extra == "more" and repr(s) == "Sub"
    assert (s + Node(1)).number == 5
    assert s(1) == (s, 1, [])
    assert Slots(3).number == 3
    t = type(Slots.from_number(3))
    assert t is Slots
    references = weakref.ref(Sub)
    s.me = s
    del s, Sub
    gc.collect()
    assert references() is None, "instances give the reference to their type back"


def test_bases_with_another_layout(Node):
    """What `Node` holds must not overlap with what belongs to the base."""
    derive = selftest().derive_node
    for base in (int, dict, type, BaseException):
        with pytest.raises(SystemError, match=f"_rustynumpy.Derived.* have no room for those of .*{base.__name__}"):
            derive(base)
    for base in (object, Node):
        assert derive(base).__base__ is base


def test_no_silent_copies(Node):
    """Python refuses to copy a C object that does not say how, instead of losing what it holds."""
    for function in (copy.copy, pickle.dumps):
        with pytest.raises(TypeError, match="cannot pickle '_rustynumpy.Node' object"):
            function(Node(3))


def test_reference_counts(Node):
    before = sys.getrefcount(Node)
    child = object()
    count = sys.getrefcount(child)
    for _ in range(1000):
        n = Node(3)
        n.add(child)
        n.x = child
        n.first = child
        n(child, a=child)
        n[child]
        n.fastcall_keywords(child, x=child)
        child in n
        list(n.children())
    del n
    assert sys.getrefcount(child) == count
    assert sys.getrefcount(Node) == before


def test_memory(Node):
    def work(n):
        for i in range(n):
            node = Node(i & 1023)
            node.add(node)
            node.x = [i]
            node.first = None
            node()
            node ** 2

    work(20_000)
    gc.collect()
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    work(100_000)
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before < 1500


def test_deallocation_keeps_the_current_exception(Node):
    def fail():
        node = Node(1)
        node.add(Node(2))
        raise KeyError("mine")

    with pytest.raises(KeyError, match="mine"):
        fail()


def test_errors_in_destructors(Node):
    """A child whose `__del__` raises while its parent goes away."""

    class Loud:
        def __del__(self):
            raise ValueError("from __del__")

    seen = []
    hook, sys.unraisablehook = sys.unraisablehook, lambda info: seen.append(str(info.exc_value))
    try:
        n = Node(1)
        n.add(Loud())
        del n
    finally:
        sys.unraisablehook = hook
    assert seen == ["from __del__"]


def test_placeholder_types_look_real():
    umath = compiled("numpy._core._multiarray_umath")
    assert repr(umath.ndarray) == "<class 'numpy.ndarray'>"
    assert issubclass(umath.character, umath.generic)
    if "_not_ported" in vars(umath.flexible):
        with pytest.raises(TypeError, match="not an acceptable base type"):
            type("X", (umath.flexible,), {})
    if "_not_ported" in vars(umath.dtype):
        assert type(umath.dtype).__name__ == "_DTypeMeta"
        with pytest.raises(TypeError, match="Preliminary-API: Cannot subclass DType."):
            type("X", (umath.dtype,), {})
