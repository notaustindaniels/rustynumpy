// Build this consumer as both C and C++ against the installed wheel.
#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_2_0_API_VERSION
#define NPY_TARGET_VERSION NPY_2_5_API_VERSION
#include <Python.h>
#include <stddef.h>
#include <sys/types.h>
#include <numpy/arrayobject.h>
#include <numpy/ufuncobject.h>

#define CHECK(expr) do { if (!(expr)) { \
    PyErr_SetString(PyExc_AssertionError, #expr); \
    return NULL; \
} } while (0)

static PyObject *make_array(PyObject *self, PyObject *unused) {
    CHECK(NPY_SIZEOF_OFF_T == sizeof(off_t));
    CHECK(sizeof(npy_off_t) == 8);
    CHECK(NPY_SIZEOF_LONG == sizeof(long));
    CHECK(NPY_SIZEOF_WCHAR_T == sizeof(wchar_t));
    CHECK(NPY_SIZEOF_LONGDOUBLE == sizeof(npy_longdouble));
    CHECK(NPY_SIZEOF_COMPLEX_LONGDOUBLE == sizeof(npy_clongdouble));
    CHECK(NPY_ABI_VERSION == PyArray_GetNDArrayCVersion());
    CHECK(NPY_API_VERSION == PyArray_GetNDArrayCFeatureVersion());
    CHECK(sizeof(PyArrayIterObject) == (size_t)PyArrayIter_Type.tp_basicsize);
    CHECK(sizeof(PyUFuncObject) == (size_t)PyUFunc_Type.tp_basicsize);
    // The public iters member is flexible in C, and has 32 entries in
    // C++. The runtime reserves room for all 64 iterator pointers.
    CHECK(offsetof(PyArrayMultiIterObject, iters) + 64 * sizeof(void *) ==
          (size_t)PyArrayMultiIter_Type.tp_basicsize);

    npy_intp dims[] = {2, 3};
    PyObject *a = PyArray_New(&PyArray_Type, 2, dims, 'i', NULL, NULL, 0, 0, NULL);
    if (a == NULL) return NULL;
    if (PyArray_TYPE((PyArrayObject *)a) != NPY_INT) {
        Py_DECREF(a);
        PyErr_SetString(PyExc_AssertionError, "expected an array of C ints");
        return NULL;
    }
    int *data = (int *)PyArray_DATA((PyArrayObject *)a);
    for (int i = 0; i < 6; ++i) data[i] = i - 2;
    return a;
}

static PyMethodDef methods[] = {
    {"make_array", make_array, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "client", NULL, -1, methods
};

PyMODINIT_FUNC PyInit_client(void) {
    if (PyArray_ImportNumPyAPI() < 0 || PyUFunc_ImportUFuncAPI() < 0) return NULL;
    return PyModule_Create(&module);
}
