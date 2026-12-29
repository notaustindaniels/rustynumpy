// Exercise PyArray_Resize with a known number of strong references.
// A Python call to ndarray.resize can add a stack reference of its own.
#define NPY_TARGET_VERSION NPY_2_5_API_VERSION
#define NPY_NO_DEPRECATED_API NPY_2_0_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>

PyObject *resize_with_owners(int count, int refcheck, npy_intp size) {
    if (PyArray_ImportNumPyAPI() < 0) return NULL;
    npy_intp length = 2;
    PyArrayObject *a = (PyArrayObject *)PyArray_SimpleNew(1, &length, NPY_INT);
    if (!a) return NULL;
    int *values = PyArray_DATA(a);
    values[0] = 7;
    values[1] = -3;
    for (int i = 1; i < count; i++) Py_INCREF(a);
    PyArray_Dims shape = {&size, 1};
    PyObject *result = PyArray_Resize(a, &shape, refcheck, NPY_CORDER);
    int valid = Py_REFCNT(a) == count && PyArray_NDIM(a) == 1 &&
                PyArray_DIM(a, 0) == (result ? size : length);
    for (int i = 1; i < count; i++) Py_DECREF(a);
    if (!valid || (result && result != Py_None)) {
        Py_XDECREF(result);
        Py_DECREF(a);
        PyErr_SetString(PyExc_AssertionError, "resize changed ownership, shape or return type");
        return NULL;
    }
    if (!result) {
        Py_DECREF(a);
        return NULL;
    }
    Py_DECREF(result);
    return (PyObject *)a;
}
