// Exercise descriptor, constructor and ownership slots from a C caller.
// A null result without a Python exception is a distinct ABI outcome.
#define NPY_TARGET_VERSION NPY_2_5_API_VERSION
#define NPY_NO_DEPRECATED_API NPY_2_0_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <stdio.h>

static PyObject *outcome(PyObject *obj) {
    if (obj || PyErr_Occurred()) return obj;
    Py_RETURN_NONE;
}

PyObject *construct(int slot, int code, int width) {
    if (PyArray_ImportNumPyAPI() < 0) return NULL;
    npy_intp dims[] = {2, 3};
    PyArray_Descr *dt;
    switch (slot) {
        case 45:
            return outcome((PyObject *)PyArray_DescrFromType(code));
        case 46:
            return outcome(PyArray_TypeObjectFromType(code));
        case 91:
            // Only valid types are passed to PyArray_ValidType.
            return PyLong_FromLong(PyArray_ValidType(code));
        case 93:
            return outcome(PyArray_New(&PyArray_Type, 2, dims, code, NULL,
                                       NULL, width, 0, NULL));
        case 95:
            dt = PyArray_DescrFromType(code);
            if (!dt) return outcome(NULL);
            PyArray_Descr *copy = PyArray_DescrNew(dt);
            Py_DECREF(dt);
            return outcome((PyObject *)copy);
        case 96:
            return outcome((PyObject *)PyArray_DescrNewFromType(code));
    }
    PyErr_SetString(PyExc_AssertionError, "unknown constructor");
    return NULL;
}

PyObject *null_input(int which, PyArrayObject *a) {
    if (PyArray_ImportNumPyAPI() < 0) return NULL;
    npy_intp dims[] = {2};
    char bytes[sizeof(double)] = {0};
    switch (which) {
        case 0: {
            FILE *stream = tmpfile();
            if (!stream) return PyErr_SetFromErrno(PyExc_OSError);
            PyObject *result = PyArray_FromFile(stream, NULL, 0, NULL);
            fclose(stream);
            return outcome(result);
        }
        case 1: return outcome(PyArray_FromString(bytes, sizeof bytes, NULL, 0, ""));
        case 2: return outcome(PyArray_FromBuffer((PyObject *)a, NULL, 0, 0));
        case 3: return outcome(PyArray_FromIter((PyObject *)a, NULL, 0));
        case 4: return outcome(PyArray_New(NULL, 1, dims, NPY_INT, NULL, NULL, 0, 0, NULL));
        case 5: return outcome(PyArray_NewFromDescr(&PyArray_Type, NULL, 1, dims, NULL,
                                                   NULL, 0, NULL));
        case 6: {
            PyArray_Descr *dt = PyArray_DescrNewFromType(NPY_INT);
            if (!dt) return NULL;
            Py_INCREF(dt);
            PyObject *result = PyArray_NewFromDescr(NULL, dt, 1, dims, NULL, NULL, 0, NULL);
            if (Py_REFCNT(dt) != 1) {
                PyErr_SetString(PyExc_AssertionError, "constructor did not consume the descriptor");
            }
            Py_DECREF(dt);
            return outcome(result);
        }
        case 7:
            if (PyArray_SetBaseObject(a, NULL) < 0) return NULL;
            Py_RETURN_NONE;
        case 8:
            if (PyArray_SetWritebackIfCopyBase(a, NULL) < 0) return NULL;
            Py_RETURN_NONE;
    }
    PyErr_SetString(PyExc_AssertionError, "unknown null input");
    return NULL;
}
