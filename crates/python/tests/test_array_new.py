"""`numpy.ndarray(...)`. Every line runs with both libraries."""

from conftest import lines, same_line


@lines(r"""
np.ndarray(3,'i8',np.arange(4),8)
np.ndarray(3,'i8',np.arange(4)[::2])
np.ndarray(3,'i8',5)
np.ndarray(3,'i8','abc')
np.ndarray((3,),'i8',np.arange(6),0,(16,))
np.ndarray((3,),'i8',np.arange(6),40,(-16,))
np.ndarray((3,),'i8',np.arange(6),40,(-24,))
np.ndarray((),'i8',np.arange(6),8)
np.ndarray(None,'i8',np.arange(6),8)
np.ndarray((0,3),'i8',b'')
np.ndarray((2,2),'i8',np.arange(4),order='F')
np.ndarray((2,2),'i8',np.arange(4),order='K')
np.ndarray((2,2),'i8',np.arange(4),order='z')
np.ndarray((2,3), 'i4', b'x'*24)
np.ndarray((2,3), 'i4', bytearray(48), 4)
np.ndarray((2,3), 'i4', bytearray(48), 4, (4, 8))
np.ndarray((2,3), 'i4', bytearray(48), 4, (4, 80))
np.ndarray((2,3), 'i4', bytearray(48), order='F')
np.ndarray((2,3), 'i4', bytearray(20))
np.ndarray((2,3), 'i4', bytearray(48), strides=(4,))
np.ndarray((-2,3), 'i4')
np.ndarray(5, 'O')
np.ndarray((2,), 'S')
np.ndarray((2,), 'V')
np.ndarray(shape=(1,), dtype=[('a','i4'),('b','f8',(2,))], buffer=bytes(range(20)))
np.ndarray((2,), ('i4',(2,)), buffer=bytes(range(16)))
np.ndarray('a')
np.ndarray()
np.ndarray((2,), bogus=1)
np.ndarray((-1,),'i4',b'x'*9,10).shape
np.ndarray((0,3),'i4',b'x'*9,100).shape
""")
def test_new(line, late):
    same_line(line, late)
