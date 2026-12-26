"""Attributes and methods of arrays, joining, printing and subclasses."""

# What `__array_finalize__` sees of a new array.
LOGGED = """\
log = []
class Logged(np.ndarray):
    def __array_finalize__(self, obj):
        log.append((type(obj).__name__, self.shape, self.dtype.str))
"""

# A method that not every result calls.
WRAPPING = """\
class Wrapping(np.ndarray):
    __array_priority__ = 5
    def __array_wrap__(self, array, context=None, return_scalar=False):
        return "wrapped", type(array).__name__, return_scalar
"""

# Other libraries hand over arrays without elements at the address 0.
NOTHING = """\
import ctypes
nothing = (ctypes.c_double * 0).from_address(0)
class Interface:
    __array_interface__ = {"version": 3, "data": (0, False), "shape": (0, 2), "typestr": ">i4"}
"""

CASES = [
    # What is checked first, and which error is the one that is raised.
    "np.zeros((2, 3)).swapaxes('a', 5)",
    "np.zeros((2, 3)).diagonal(1.5, 7, 'a')",
    "np.zeros(3).getfield('i4', 2 ** 64)",
    "np.zeros(3).setfield(1, 'i4', 'a')",
    "np.zeros(3).resize(2, refcheck='a', foo=1)",
    "np.zeros(3).__reduce_ex__('a')",
    "np.zeros(3).__setstate__((1, 2, 3, 4, 5))",
    "np.ndarray(3, 'i4', bytes(20), 'a', 'b')",
    "np.ndarray(2, 'i4', bytes(20), 0, (1, 2, 3))",
    "np.array('M').to_device(2, 1)",
    "np.zeros(3).__format__('x')",
    "np.shares_memory([1], [1], max_work=2 ** 40)",
    "np.zeros(3).round(2 ** 40)",
    "np.frombuffer(bytes(8), count=2 ** 70)",
    "np.uint16(1).choose({1})",
    "np.lexsort({1: 2})",
    "np.timedelta64(0, (0, 1))",
    "np.ndarray(-2 ** 63, strides=0)",
    "np.fromstring(3, foo=1)",
    "np.fromfile(3.5, sep=1, foo=1)",
    "np.fromiter(3, 1, dtype=1)",
    "np.frombuffer(1.5, offset=None, foo=1)",
    "np.zeros(3).tobytes(1, foo=2)",
    "np.putmask([1, 2], [1, 0], 3)",
    "np.dtype('i4').__reduce__(1)",
    "np.void(1, dtype=3, foo=1)",
    "np.packbits([1], bitorder=1, foo=1)",
    "np.dtype('i4', metadata=1, foo=2)",
    # The numbers and names of arguments.
    "np.vdot(1, a=0)",
    "np.where(True, x=1, y=2)",
    # Methods without arguments have the name of the class in their messages.
    "np.float32(1).is_integer(1.5)",
    "np.array(7).view(np.recarray).__dlpack_device__(1)",
    "np.nditer([1]).reset(1)",
    # Strides and flags, also of arrays without elements.
    "a = np.flip([]).ravel()\na.strides, a.flags.c_contiguous",
    "a = np.zeros((2, 3))\na.resize((), refcheck=False)\na.flags.f_contiguous, a.shape",
    "a = np.zeros((2, 2), 'V')\na.flags.c_contiguous, a.flags.f_contiguous, a.strides",
    "np.require(np.zeros((2, 2), 'V'), {}, 'F').flags.f_contiguous",
    NOTHING + "a = np.frombuffer(nothing)\na, a.byteswap(), a.strides, a.flags.owndata, type(a.base).__name__",
    NOTHING + "a = np.asarray(nothing)\na, a.byteswap(), np.sort(a), a.tobytes(), a.strides, a.flags.owndata",
    NOTHING + "a = np.ndarray((0, 3), 'f4', nothing, order='F')\na, a.byteswap(), a.strides, a.flags.owndata, a.flags.fnc",
    NOTHING + "a = np.asarray(Interface())\na, a.byteswap(inplace=True), a.strides, a.flags.owndata, a.base is None",
    NOTHING + "np.ndarray(0, 'S0', nothing).dtype, np.ndarray(0, 'V0', nothing).dtype",
    "np.ndarray((2,), [('a', 'O', (0,))], np.zeros(3, [('a', 'O', (0,))]))",
    "np.ndarray(0, 'O', b'')",
    "np.asfortranarray(np.arange(6).reshape(2, 3), dtype=('i', 2)).strides",
    "memoryview(np.zeros((4, 0))).strides",
    "np.empty_like([[1, 2], [3, 4]], order='K').strides",
    "a = np.arange(24).reshape(2, 3, 4)\nnp.rot90(a, 1, (0, 2)).strides",
    "np.arange(6, dtype=object).reshape(2, 3).T.tobytes('K') == np.arange(6, dtype=object).tobytes()",
    "np.array([['a', 'bc'], ['d', 'e']]).T.tobytes('K')",
    "np.arange(6, dtype='i2').reshape(2, 3).T.byteswap().strides",
    # Dtypes.
    "import pickle\npickle.loads(pickle.dumps(np.dtype('>i4').newbyteorder())).isnative",
    "import pickle\npickle.loads(pickle.dumps(np.zeros((3, 2), []))).flags.num",
    "np.asarray(memoryview(np.frombuffer(bytes(9), 'u1')[1:]).cast('l')).dtype.char",
    "np.asarray(memoryview(np.array([1], '<i4')).cast('B').cast('i')).dtype.byteorder",
    "np.uint64(3).__array__('S')",
    "np.int64(6).__array__(('i', 1))",
    "np.result_type(2 ** 64 - 1), np.result_type(-1), np.result_type(1, 1)",
    "np.c_[2 ** 64]",
    # Casts.
    "np.array([1], [('a', 'i4')]).astype('M8[s]', casting='safe')",
    "np.can_cast([('a', 'i4')], 'M8', 'safe')",
    "np.array([(1, 2)], [('b', 'i4'), ('a', 'i8')])[['a', 'b']].astype('T')",
    "np.array([(1, 2)], '>i4,>f8').astype('T')",
    # Memory that nobody else looks at must stay alive, or keep its size.
    "a = np.zeros(4)\na.strides = 16",
    "a = np.zeros((2, 2))[::-1]\na.strides = (8, 16)",
    "a = np.array(6)\na.resize((2, 2), refcheck=False)\na",
    # Assignment.
    "a = np.zeros(3)\na.flags.writeable = False\na[...] = a",
    "a = np.zeros(2, 'm8')\na.flat = np.timedelta64(1, 's')\na.dtype, a",
    "a = np.zeros(2, 'V')\na.put([0], b'abc')\na",
    "a = np.zeros(2, 'M8')\nnp.putmask(a, [1, 0], np.datetime64('2001'))\na",
    # Joining.
    "np.concatenate([np.matrix([1, 2]), [1]], axis=None)",
    "np.stack([np.matrix([[0.0], [2.0]])])",
    "np.dstack([np.matrix([[1, 2], [3, 4]])]).shape",
    "np.concatenate([np.zeros(2), np.zeros(2)], axis=2 ** 40)",
    "np.concatenate(([1], [2]), dtype='S', casting='no')",
    # Subclasses.
    "class A(np.ndarray):\n    def any(self, *args): return 'any'\n3 in np.arange(5).view(A)",
    LOGGED + "a = np.zeros((2, 3)).view(Logged)\nnp.column_stack([a, a]).shape\nlog",
    LOGGED + "a = np.zeros((2, 3)).view(Logged)\nnp.split(a, 3, axis=1)[1].shape\nlog",
    LOGGED + "a = np.arange(3).view(Logged)\na.choose([a, a, a])\nlog",
    LOGGED + "a = np.arange(3).view(Logged)\nnp.choose([0], [a, 1.5])\nlog",
    LOGGED + "a = np.arange(6).reshape(2, 3).view(Logged)\nnp.choose(0, a.T)\nlog",
    LOGGED + "a = np.zeros((2, 3), '>f8').view(Logged)\na.argmax(0)\na.argmin()\nlog",
    "np.choose([0, 1], np.matrix([[1, 2], [3, 4]]))",
    "np.compress(np.arange(3).view(np.recarray), np.arange(3))",
    "a = np.arange(6)\na.flat = Index(5, lambda: setattr(a, 'shape', (2, 3)))\na",
    "np.matrix([[1, 2], [4, 3]]).argmax(0)",
    LOGGED + "a = np.arange(3).view(Logged)\nnp.compress([1, 0, 1], a)\nlog",
    LOGGED + "a = np.arange(3).view(Logged)\na.repeat([1, 2, 3])\nlog",
    WRAPPING + "np.zeros(3) == np.array(['a', 'b']).view(Wrapping)",
    WRAPPING + "np.zeros((2, 3)).view(Wrapping).__array_wrap__()",
    "np.matrix(np.array([0, 7, 1]), dtype=('i', 2))",
    "np.dot(np.matrix([[2]]), [3])",
    # References in the memory of others.
    "a = np.ndarray(buffer=b'\\0' * 16, shape=2, dtype=object)\na, a.flags.writeable, a == None",
    "np.ndarray(buffer=b'\\0' * 16, shape=1, dtype='i8,O')",
    "a = np.ndarray(buffer=b'\\0' * 16, shape=2, dtype=object)\na[0] = 1",
    # Printing.
    "np.format_float_positional('')",
    "np.format_float_scientific(0.0, trim=1)",
    "np.set_printoptions(legacy=np.int8(1))\nrepr(np.float64())",
    "np.set_printoptions(legacy='3')\nrepr(np.array([3], [])[0])",
    "np.bytes_(b'abc').__sizeof__(), np.str_('abc').__sizeof__()",
]

RECURSIVE = "a = np.zeros(2, 'O')\na[0] = a\n"
RECURSION_ERROR = "RecursionError: maximum recursion depth exceeded"

CRASHES = {
    # An array that contains itself.
    RECURSIVE + "a == a": RECURSION_ERROR,
    RECURSIVE + "a + a": RECURSION_ERROR,
    RECURSIVE + "a.sum()": RECURSION_ERROR,
    RECURSIVE + "a.sort()": RECURSION_ERROR,
    RECURSIVE + "a.conj()": RECURSION_ERROR,
    RECURSIVE + "np.dot(a, a)": RECURSION_ERROR,
    # A long chain of arrays: of elements, with lists or scalars in between, and of views.
    "a = None\nfor _ in range(100000):\n    b = np.empty(1, 'O')\n    b[0] = a\n    a = b\ndel a, b\n1": "1",
    "a = None\nfor _ in range(100000):\n    b = np.empty(1, 'O')\n    b[0] = [a]\n    a = b\ndel a, b\n1": "1",
    "a = None\nfor _ in range(100000):\n    a = np.array([(a, 1)], 'O,i4')[0]\ndel a\n1": "1",
    "a = np.arange(3)\nfor _ in range(100000):\n    a = np.asarray(memoryview(a))\ndel a\n1": "1",
}
