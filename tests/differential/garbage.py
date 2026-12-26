"""Memory with garbage in it, for NumPy.

In a few places NumPy shows what was in the memory before, or decides by it. Such a result
often looks as if it could be relied on, because some code gets the memory that it has just
given up. This makes sure that there is something else.
"""

import ctypes

# At most so many bytes of an array are filled.
LIMIT = 1 << 20
# Lets malloc fill what it hands out (`mallopt`). Python and glibc must not keep memory for
# themselves: see `ENVIRONMENT` in compare.py.
M_PERTURB = -6

pointer, size = ctypes.c_void_p, ctypes.c_size_t
malloc_type = ctypes.CFUNCTYPE(pointer, pointer, size)
calloc_type = ctypes.CFUNCTYPE(pointer, pointer, size, size)
realloc_type = ctypes.CFUNCTYPE(pointer, pointer, pointer, size)
free_type = ctypes.CFUNCTYPE(None, pointer, pointer, size)

libc = ctypes.CDLL(None)
libc.malloc.restype, libc.malloc.argtypes = pointer, [size]
libc.calloc.restype, libc.calloc.argtypes = pointer, [size, size]
libc.realloc.restype, libc.realloc.argtypes = pointer, [pointer, size]


class Handler(ctypes.Structure):
    """``PyDataMem_Handler``"""

    _fields_ = [
        ("name", ctypes.c_char * 127),
        ("version", ctypes.c_uint8),
        ("ctx", pointer),
        ("malloc", malloc_type),
        ("calloc", calloc_type),
        ("realloc", realloc_type),
        ("free", free_type),
    ]


class Garbage:
    """Fills new arrays with a byte."""

    def __init__(self, numpy):
        self.byte = 0

        def malloc(_, n):
            block = libc.malloc(n)
            if block:
                ctypes.memset(block, self.byte, min(n, LIMIT))
            return block

        self.handler = Handler(
            b"garbage",
            1,
            None,
            malloc_type(malloc),
            calloc_type(lambda _, count, n: libc.calloc(count, n)),
            realloc_type(lambda _, block, n: libc.realloc(block, n)),
            # Arrays are given up while there is an exception, when Python functions must not
            # be called. Any function of C will do, because the arrays are small and few.
            free_type(("getpid", libc)),
        )
        python = ctypes.pythonapi
        python.PyCapsule_New.restype = ctypes.py_object
        python.PyCapsule_New.argtypes = [pointer, ctypes.c_char_p, pointer]
        # NumPy finds the handler by this name, which must exist as long as the capsule.
        self.name = ctypes.create_string_buffer(b"mem_handler")
        self.capsule = python.PyCapsule_New(ctypes.addressof(self.handler), self.name, None)
        python.PyCapsule_GetPointer.restype = pointer
        python.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
        table = python.PyCapsule_GetPointer(numpy._core._multiarray_umath._ARRAY_API, None)
        function = ctypes.cast(table, ctypes.POINTER(pointer))[304]
        self.set_handler = ctypes.PYFUNCTYPE(ctypes.py_object, ctypes.py_object)(function)

    def use(self, byte):
        """Lets NumPy use such memory from now on in this context.

        What does not belong to an array is filled with the complement of the byte.
        """
        self.byte = byte
        self.set_handler(self.capsule)
        libc.mallopt(M_PERTURB, byte)

    def end(self):
        libc.mallopt(M_PERTURB, 0)
