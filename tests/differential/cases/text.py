"""Strings, dates, and input and output of text and files."""

CASES = [
    # Small inputs of ufuncs are cast to an array of their own class, which can refuse.
    "np.char.array('-').startswith(np.array('3', dtype='T'))",
    "np.array('a').view(np.char.chararray) + np.array(' ', dtype=object)",
    """
class A(np.ndarray):
    def __array_finalize__(self, obj):
        print(self.shape, self.dtype)
a = np.arange(3).view(A)
np.add(a, 1.5)
np.add(a[0], a, dtype='>f4', casting='unsafe')
np.logical_and(a[0], a[:1])
""",
    # Arguments that select a dtype.
    "np.add.reduce(np.array(['a']), dtype='>U')",
    "np.add(1, 2, dtype=np.dtype)",
    "np.dtypes.StringDType() == np.dtypes.StringDType(coerce=False)",
    "np.dtypes.StringDType(5)",
    "d = np.dtypes.StringDType()\nd.coerce = 1",
    "np.dtype(('i8', ''))",
    "np.frombuffer(b'a' * 16, np.dtype(('i8', '')))",
    # Files.
    "np.fromfile(path(b'0123456789'), offset=50)",
    "np.fromfile(path(b'0123456789'), 'i1', offset=11)",
    "np.fromfile(path(b'0123456789'), 'i4', offset=11)",
    # Formatting.
    "np.format_float_positional('1')",
    "np.format_float_scientific(None)",
    "np.float64(1).__format__(None)",
    "np.format_float_positional(0.0, trim='kk')",
    "np.zeros(2).to_device(None, stream=1)",
    # All elements of the results are in the same place.
    "a = np.zeros((2, 3), [('a', 'S0'), ('b', 'i4')])['a']\na[[0, 1]], a[[0, 1], [1, 1]], a[0][[0, 1]]",
    # After an error.
    "a = np.array(['ab', 'c'], dtype='T')\na.byteswap()",
    "a = np.array([['b', 'a'], ['c', None], ['z', 'd']], np.dtypes.StringDType(na_object=None))\na.sort(1)",
    "out = np.zeros(3, dtype='U9')\nnp.multiply('ab', [2, 2**62, 3], out=out)",
    # Objects that are stored as text.
    """
class Text(str):
    __len__ = lambda self: 1
    __str__ = lambda self: 'another text'
a = np.zeros(2, 'S9')
a[0] = Text('abcd')
np.array([Text('abcd')]), np.array(Text('abcd'), 'S'), np.array([Text('abcd')], object).astype('U5'), a
""",
    "np.format_float_positional(1.0, trim=type('Text', (str,), {'__len__': lambda self: 1})('kk'))",
    "a = np.zeros(2, 'S3')\na[0] = memoryview(b'a')",
    # Dates.
    """
import types
moment = types.SimpleNamespace(year=2020, month=2**32 + 5, day=1)
span = types.SimpleNamespace(days=1, seconds=2**32 + 5, microseconds=2**31)
np.datetime64(moment), np.timedelta64(span)
""",
    """
import datetime
class Zone(datetime.tzinfo):
    def fromutc(self, date):
        return None
np.datetime_as_string(np.datetime64('2020-01-01T05'), timezone=Zone())
""",
    """
import datetime
class Zone(datetime.tzinfo):
    def fromutc(self, date):
        return date.replace(year=date.year - 3)
a = np.array(['2020-01-01T05', '0001-01-01T05'], 'M8[h]')
attempt(np.datetime_as_string, a[:1], timezone=Zone()), attempt(np.datetime_as_string, a, timezone=Zone())
""",
    "np.datetime_as_string(np.array([['2020-01-01']], 'M8[D]').view(np.matrix))",
    "np.busday_offset(np.ma.array(np.array([1, 2], 'M8[D]'), mask=[0, 1]), 1, roll='forward')",
    "np.is_busday(np.array([1, 2], 'M8[D]').view(Subclass)).origin, np.busday_count([[1, 2]], np.matrix([[3, 4]], 'M8[D]'))",
    "np.array([1, 2]).astype('m8').searchsorted(np.array([1]).astype('M8'))",
    "hash(np.timedelta64(-1000000000000000000, 'fs')), hash(np.timedelta64(-1000, 's'))",
    # The layout of results.
    "a = np.ndarray((2, 3), 'U0', order='F')\nnp.strings.strip(a).strides, np.add(a, a).strides",
    "np.array([['a', 'b', 'c'], ['d', 'e', 'f']]).T == np.ones(2)",
]
