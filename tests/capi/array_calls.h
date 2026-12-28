// A caller compiled with typed API macros. Only the choices exercised by
// array_calls.py are valid. Return owned results, including for in-place calls.
PyObject *array_call(int slot, PyObject *input, PyObject *x, PyObject *y) {
    if (_import_array() < 0) return NULL;
    PyArrayObject *a = (PyArrayObject *)input;
    npy_intp shape[] = {2, 3}, pos[] = {1, 0};
    PyArray_Dims dims = {shape, 2}, axes = {pos, 2};
    int axis = -1;
    switch (slot) {
        case 44:
            PyArray_SetStringFunction(Py_None, 0);
            if (PyErr_Occurred()) return NULL;
            Py_RETURN_NONE;
        case 49: return PyArray_CastToType(a, PyArray_DescrFromType(NPY_INT), 1);
        case 51:
            if (PyArray_CopyAnyInto(a, (PyArrayObject *)x) < 0) return NULL;
            return Py_NewRef(input);
        case 60: return PyArray_Scalar(PyArray_DATA(a), PyArray_DESCR(a), input);
        case 69: return PyArray_FromAny(input, PyArray_DescrFromType(NPY_DOUBLE),
                                         1, 2, NPY_ARRAY_CARRAY, NULL);
        case 70: return PyArray_EnsureArray(Py_NewRef(input));
        case 71: return PyArray_EnsureAnyArray(Py_NewRef(input));
        case 75: return PyArray_FromIter(input, PyArray_DescrFromType(NPY_SHORT), -1);
        case 77: return PyArray_GetField(a, PyArray_DescrFromType(NPY_INT32), 4);
        case 78:
            if (PyArray_SetField(a, PyArray_DescrFromType(NPY_INT32), 4, x) < 0)
                return NULL;
            return Py_NewRef(input);
        case 79: return PyArray_Byteswap(a, NPY_FALSE);
        case 84:
            if (PyArray_CopyObject(a, x) < 0) return NULL;
            return Py_NewRef(input);
        case 86: return PyArray_ToList(a);
        case 87: return PyArray_ToString(a, NPY_FORTRANORDER);
        case 89:
            if (PyArray_Dump(input, x, 4) < 0) return NULL;
            Py_RETURN_NONE;
        case 90: return PyArray_Dumps(input, 4);
        case 93: return PyArray_New(&PyArray_Type, 2, shape, NPY_STRING, NULL,
                                    NULL, 3, 0, NULL);
        case 95: return (PyObject *)PyArray_DescrNew(PyArray_DESCR(a));
        case 106: return (PyObject *)PyArray_DescrNewByteorder(PyArray_DESCR(a), NPY_SWAP);
        case 107: return PyArray_IterAllButAxis(input, &axis);
        case 108: return PyArray_CheckFromAny(input, NULL, 0, 0,
                                              NPY_ARRAY_NOTSWAPPED, NULL);
        case 109: return PyArray_FromArray(a, NULL, NPY_ARRAY_ENSURECOPY);
        case 110: return PyArray_FromInterface(input);
        case 111: return PyArray_FromStructInterface(input);
        case 112: return PyArray_FromArrayAttr(input, NULL, NULL);
        case 123: return PyArray_Transpose(a, &axes);
        case 125: return PyArray_PutTo(a, x, y, NPY_WRAP);
        case 126: return PyArray_PutMask(a, x, y);
        case 130: return PyArray_ArgSort(a, 0, NPY_STABLESORT);
        case 131: return PyArray_SearchSorted(a, x, NPY_SEARCHRIGHT, NULL);
        case 133: return PyArray_ArgMin(a, 1, NULL);
        case 134: return PyArray_Reshape(a, x);
        case 135: return PyArray_Newshape(a, &dims, NPY_FORTRANORDER);
        case 136: return PyArray_Squeeze(a);
        case 137: return PyArray_View(a, NULL, NULL);
        case 138: return PyArray_SwapAxes(a, 0, 1);
        case 143: return PyArray_Trace(a, 0, 0, 1, NPY_DOUBLE, NULL);
        case 145: return PyArray_Clip(a, x, y, NULL);
        case 146: return PyArray_Conjugate(a, NULL);
        case 147: return PyArray_Nonzero(a);
        case 155: return PyArray_Compress(a, x, 0, NULL);
        case 156: return PyArray_Flatten(a, NPY_FORTRANORDER);
        case 157: return PyArray_Ravel(a, NPY_CORDER);
        case 160: return PyArray_GETITEM(a, PyArray_GetPtr(a, pos));
        case 172: return PyArray_Correlate(input, x, 2);
        case 183: return PyArray_Zeros(2, shape, PyArray_DescrFromType(NPY_INT32), 1);
        case 184: return PyArray_Empty(2, shape, PyArray_DescrFromType(NPY_OBJECT), 0);
        case 185: return PyArray_Where(input, x, y);
        case 186: return PyArray_Arange(1., 7., 2., NPY_SHORT);
        case 187: return PyArray_ArangeObj(input, x, y, NULL);
        case 200: return PyArray_BroadcastToShape(input, shape, 2);
        case 206: return PyArray_CheckAxis(a, &axis, NPY_ARRAY_CARRAY);
        case 212: return PyArray_Correlate2(input, x, 2);
        case 261: {
            NpyIter *it = NpyIter_New(a, NPY_ITER_READONLY, NPY_KEEPORDER,
                                     NPY_NO_CASTING, NULL);
            if (!it) return NULL;
            NpyIter_DebugPrint(it);
            if (NpyIter_Deallocate(it) != NPY_SUCCEED) return NULL;
            fflush(stdout);
            Py_RETURN_NONE;
        }
        case 279: {
            NPY_CLIPMODE modes[3];
            if (!PyArray_ConvertClipmodeSequence(input, modes, 3)) return NULL;
            return Py_BuildValue("iii", modes[0], modes[1], modes[2]);
        }
        case 284: {
            const npy_bool remove[] = {0, 1, 0};
            PyArray_RemoveAxesInPlace(a, remove);
            if (PyErr_Occurred()) return NULL;
            return Py_NewRef(input);
        }
        case 285:
            PyArray_DebugPrint(a);
            fflush(stdout);
            Py_RETURN_NONE;
        case 296:
            if (PyArray_Partition(a, (PyArrayObject *)x, -1, NPY_INTROSELECT) < 0)
                return NULL;
            return Py_NewRef(input);
        case 297: return PyArray_ArgPartition(a, (PyArrayObject *)x, -1, NPY_INTROSELECT);
        default:
            PyErr_SetString(PyExc_ValueError, "unrecognized test case");
            return NULL;
    }
}
