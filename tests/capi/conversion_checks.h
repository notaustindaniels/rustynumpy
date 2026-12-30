// Call the converters the way a compiled extension parsing arguments does.
PyObject *converted_input(PyObject *arg) {
    if (_import_array() < 0) return NULL;
    PyObject *input;
    if (!PyArray_Converter(arg, &input)) return NULL;
    PyArrayObject *output;
    if (!PyArray_OutputConverter(input, &output) || (PyObject *)output != input ||
            !PyArray_OutputConverter(Py_None, &output) || output != NULL) {
        Py_DECREF(input);
        PyErr_SetString(PyExc_AssertionError, "invalid borrowed output");
        return NULL;
    }
    return input;
}

PyObject *dimensions_prefix(PyObject *arg) {
    if (_import_array() < 0) return NULL;
    npy_intp values[4] = {17, 19, 23, 29};
    int count = PyArray_IntpFromSequence(arg, values, 3);
    if (count < 0) return NULL;
    return Py_BuildValue("iN", count, PyArray_IntTupleFromIntp(4, values));
}

int convert_shape(PyObject *shape, PyObject *buffer) {
    if (_import_array() < 0) return -1;
    PyArray_Dims dims;
    if (!PyArray_IntpConverter(shape, &dims)) return -1;
    npy_intp sizes[] = {3, 2, 4}, overflow[] = {NPY_MAX_INTP, 2};
    int lengths[] = {3, 2, 4};
    int ok = dims.len == 3 && PyArray_CompareLists(dims.ptr, sizes, 3)
        && PyArray_MultiplyList(dims.ptr, 3) == 24
        && PyArray_MultiplyIntList(lengths, 3) == 24
        && PyArray_OverflowMultiplyList(dims.ptr, 3) == 24
        && PyArray_OverflowMultiplyList(overflow, 2) == -1;
    PyDimMem_FREE(dims.ptr);
    if (!ok) return 1;
    PyArray_Chunk chunk;
    if (!PyArray_BufferConverter(buffer, &chunk)) return -1;
    if (chunk.base != buffer || chunk.len != 6 || !chunk.ptr ||
        (chunk.flags & NPY_ARRAY_WRITEABLE) || memcmp(chunk.ptr, "abcdef", 6)) return 2;
    PyArrayObject *a = (PyArrayObject *)PyArray_FromBuffer(
        buffer, PyArray_DescrFromType(NPY_UINT8), 3, 2);
    if (!a) return -1;
    ok = PyArray_Size((PyObject *)a) == 3 && !PyArray_ISWRITEABLE(a)
        && PyArray_DATA(a) == (char *)chunk.ptr + 2
        && PyArray_ElementStrides((PyObject *)a);
    Py_DECREF(a);
    return ok ? 0 : 3;
}

int convert_rules(PyObject *args) {
    if (_import_array() < 0) return -1;
    npy_bool b;
    char order;
    NPY_ORDER layout;
    NPY_SORTKIND sort;
    NPY_CLIPMODE clip;
    NPY_SEARCHSIDE side;
    NPY_CASTING casting;
    NPY_SELECTKIND select;
    if (!PyArg_ParseTuple(args, "O&O&O&O&O&O&O&O&",
            PyArray_BoolConverter, &b, PyArray_ByteorderConverter, &order,
            PyArray_OrderConverter, &layout, PyArray_SortkindConverter, &sort,
            PyArray_ClipmodeConverter, &clip, PyArray_SearchsideConverter, &side,
            PyArray_CastingConverter, &casting, PyArray_SelectkindConverter, &select))
        return -1;
    int axis = 7;
    if (PyArray_AxisConverter(Py_True, &axis) || axis != -1 ||
            !PyErr_ExceptionMatches(PyExc_TypeError)) return 2;
    PyErr_Clear();
    // same_value is accepted by astype, but not by this public converter.
    PyObject *rule = PyUnicode_FromString("same_value");
    if (!rule) return -1;
    NPY_CASTING unused;
    int status = PyArray_CastingConverter(rule, &unused);
    Py_DECREF(rule);
    if (status || !PyErr_ExceptionMatches(PyExc_ValueError)) return 3;
    PyErr_Clear();
    return !(b && order == NPY_SWAP && layout == NPY_KEEPORDER &&
             sort == NPY_STABLESORT && clip == NPY_WRAP && side == NPY_SEARCHRIGHT &&
             casting == NPY_EQUIV_CASTING && select == NPY_INTROSELECT);
}

// Exercise the converter and promotion APIs with native and packed records.
int parsed_dtypes(PyObject *spec, PyArrayObject *a, PyObject *number) {
    if (_import_array() < 0) return -1;
    PyArray_Descr *packed = NULL, *aligned = NULL, *d = NULL;
    PyArray_Descr *other = NULL, *promoted = NULL, *result = NULL;
    PyArray_DTypeMeta *common = NULL;
    PyObject *type = NULL;
    int error = -1;
    if (!PyArray_DescrConverter2(Py_None, &packed) || packed ||
        !PyArray_DescrAlignConverter2(Py_None, &aligned) || aligned) return 1;
    if (!PyArray_DescrConverter(spec, &packed)) goto done;
    if (!PyArray_DescrAlignConverter(spec, &aligned)) goto done;
    if (PyDataType_ELSIZE(packed) != 5 || PyDataType_ELSIZE(aligned) != 8 ||
        PyArray_EquivTypes(packed, aligned)) { error = 2; goto done; }
    if (!PyArray_ValidType(NPY_FLOAT) || !PyArray_EquivTypenums(NPY_DOUBLE, NPY_FLOAT64)
            || PyArray_GetEndianness() != (NPY_BYTE_ORDER == NPY_LITTLE_ENDIAN
                                          ? NPY_CPU_LITTLE : NPY_CPU_BIG)) { error = 3; goto done; }

    type = PyArray_TypeObjectFromType(NPY_SHORT);
    if (!type) goto done;
    d = PyArray_DescrFromTypeObject(type);
    other = PyArray_DescrFromObject((PyObject *)a, NULL);
    if (!d || !other) goto done;
    if (d->type_num != NPY_SHORT || other->type_num != NPY_FLOAT ||
            PyArray_ObjectType((PyObject *)a, NPY_SHORT) != NPY_FLOAT)
        { error = 4; goto done; }
    if (!PyArray_CanCastSafely(NPY_SHORT, NPY_FLOAT)
            || !PyArray_CanCastScalar(d->typeobj, other->typeobj)
            || !PyArray_CanCastTo(d, other)
            || !PyArray_CanCastTypeTo(d, other, NPY_SAFE_CASTING)
            || PyArray_CanCastArrayTo(a, d, NPY_SAFE_CASTING))
        { error = 5; goto done; }

    promoted = PyArray_PromoteTypes(d, other);
    result = PyArray_ResultType(1, &a, 1, &d);
    common = PyArray_CommonDType(NPY_DTYPE(d), NPY_DTYPE(other));
    if (!promoted || !result || !common) goto done;
    if (common != NPY_DTYPE(other) || !PyArray_EquivTypes(result, promoted)
            || !PyArray_EquivTypes(result, other)) { error = 6; goto done; }

    npy_short value;
    if (PyArray_Pack(d, &value, number) < 0) goto done;
    if (value != 23 || PyArray_PyIntAsIntp(number) != 23 ||
        PyArray_PyIntAsInt(number) != 23 || PyArray_GetPriority((PyObject *)a, 8) != 0)
        { error = 7; goto done; }
    error = 0;
done:
    Py_XDECREF(type);
    Py_XDECREF(packed);
    Py_XDECREF(aligned);
    Py_XDECREF(d);
    Py_XDECREF(other);
    Py_XDECREF(promoted);
    Py_XDECREF(result);
    Py_XDECREF(common);
    return error;
}

PyObject *scalar_roundtrip(PyObject *number) {
    if (_import_array() < 0) return NULL;
    if (!PyArray_CheckAnyScalarExact(number)) {
        PyErr_SetString(PyExc_TypeError, "expected a scalar");
        return NULL;
    }
    PyArrayObject *a = (PyArrayObject *)PyArray_FromScalar(
        number, PyArray_DescrFromType(NPY_DOUBLE));
    if (!a) return NULL;
    PyObject *minimum = (PyObject *)PyArray_MinScalarType(a);
    if (!minimum) { Py_DECREF(a); return NULL; }
    PyObject *scalar = PyArray_Return(a);  // consumes a
    if (!scalar) { Py_DECREF(minimum); return NULL; }
    return Py_BuildValue("NN", minimum, scalar);
}

int common_arrays(PyObject *arrays) {
    if (_import_array() < 0) return -1;
    int n;
    PyArrayObject **values = PyArray_ConvertToCommonType(arrays, &n);
    if (!values) return -1;
    int ok = n == 2;
    for (int i = 0; i < n; ++i) {
        ok &= PyArray_TYPE(values[i]) == NPY_FLOAT && PyArray_ISCARRAY(values[i]);
        Py_DECREF(values[i]);
    }
    PyDataMem_FREE(values);
    return ok ? 0 : 1;
}

// Record what compiled numerical kernels see for contiguous arrays and
// strided views. Inspect only the public metadata and the logical elements.
PyObject *converted_view_info(PyArrayObject *input, int minimum, int mode) {
    if (_import_array() < 0) return NULL;
    int ndim = PyArray_NDIM(input);
    PyObject *obj = (PyObject *)input;
    int type = PyArray_ObjectType(obj, minimum);
    if (type < 0) return NULL;
    PyObject *result;
    switch (mode) {
        case 0: result = Py_NewRef(obj); break;
        case 1: result = PyArray_FromObject(obj, type, ndim, ndim); break;
        case 2: result = PyArray_ContiguousFromObject(obj, type, ndim, ndim); break;
        case 3: result = PyArray_FROMANY(obj, type, ndim, ndim, NPY_ARRAY_ALIGNED); break;
        case 4: result = PyArray_FROM_OTF(obj, type, NPY_ARRAY_IN_ARRAY); break;
        case 5: result = PyArray_FROM_OTF(obj, type, NPY_ARRAY_ENSURECOPY); break;
        case 6: result = PyArray_ContiguousFromAny(obj, type, ndim, ndim); break;
        default: PyErr_SetString(PyExc_ValueError, "unknown conversion"); return NULL;
    }
    if (!result) return NULL;
    PyArrayObject *a = (PyArrayObject *)result;
    if (!PyArray_Check(result) || PyArray_NDIM(a) != ndim) {
        Py_DECREF(result);
        PyErr_SetString(PyExc_ValueError, "wrong result rank");
        return NULL;
    }
    PyObject *shape = PyArray_IntTupleFromIntp(ndim, PyArray_DIMS(a));
    if (!shape) { Py_DECREF(result); return NULL; }
    PyObject *strides = PyArray_IntTupleFromIntp(ndim, PyArray_STRIDES(a));
    if (!strides) { Py_DECREF(shape); Py_DECREF(result); return NULL; }
    return Py_BuildValue("iiiiinnNNN", type, PyArray_TYPE(a), PyArray_FLAGS(a),
                         PyArray_ISNOTSWAPPED(a), PyArray_DATA(a) == PyArray_DATA(input),
                         (Py_ssize_t)PyArray_ITEMSIZE(a), (Py_ssize_t)PyArray_NBYTES(a),
                         shape, strides, result);
}
