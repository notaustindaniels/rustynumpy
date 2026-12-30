// The regular headers replace these limited-ABI calls with field accesses.
// Invoke the table entries directly and compare with the compiler's offsets.
#define ITEM_ADDRESS(slot, type, obj) \
    ((void *)((type##_fields *(*)(const type *))PyArray_API[slot])(obj))

int item_offsets(PyArrayObject *a, PyArrayIterObject *i, PyArrayMultiIterObject *m,
                 PyObject *dt, PyObject *td) {
    if (_import_array() < 0) return -1;
    PyArray_Descr *descr = PyArray_DESCR(a);
    _PyArray_LegacyDescr *legacy = (_PyArray_LegacyDescr *)descr;
    if (ITEM_ADDRESS(369, PyArrayObject, a) != &((PyArrayObject_fields *)a)->data)
        return 1;
    if (ITEM_ADDRESS(370, PyArrayIterObject, i) != &i->nd_m1) return 2;
    if (ITEM_ADDRESS(371, _PyArray_LegacyDescr, legacy) != &legacy->typeobj)
        return 3;
    if (ITEM_ADDRESS(372, PyArray_Descr, descr) != &descr->typeobj) return 4;
    if (ITEM_ADDRESS(373, PyArrayMultiIterObject, m) != &m->numiter) return 5;

    npy_intp bounds[] = {-1, 1, -1, 1};
    PyArrayNeighborhoodIterObject *n = (void *)PyArray_NeighborhoodIterNew(
        i, bounds, NPY_NEIGHBORHOOD_ITER_ZERO_PADDING, NULL);
    if (!n) return -1;
    int ok = ITEM_ADDRESS(374, PyArrayNeighborhoodIterObject, n) == &n->nd_m1;
    Py_DECREF(n);
    if (!ok) return 6;

    typedef PyArray_DatetimeMetaData (*get_meta)(PyObject *);
    PyArray_DatetimeMetaData d = ((get_meta)PyArray_API[375])(dt);
    PyArray_DatetimeMetaData t = ((get_meta)PyArray_API[376])(td);
    if (d.base != NPY_FR_h || d.num != 2 || t.base != NPY_FR_ms || t.num != 5)
        return 7;
    if (((npy_datetime (*)(PyObject *))PyArray_API[377])(dt) != -7) return 8;
    if (((npy_timedelta (*)(PyObject *))PyArray_API[378])(td) != 23) return 9;
    return 0;
}
#undef ITEM_ADDRESS

int object_refs(PyArrayObject *a, PyObject *item) {
    if (_import_array() < 0) return -1;
    Py_ssize_t before = Py_REFCNT(item);
    if (PyArray_INCREF(a) < 0) return -1;
    int ok = Py_REFCNT(item) == before + 3;
    if (PyArray_XDECREF(a) < 0) return -1;
    if (!ok || Py_REFCNT(item) != before) return 1;

    char *ptr = PyArray_BYTES(a) + PyArray_STRIDE(a, 0);
    PyArray_Item_INCREF(ptr, PyArray_DESCR(a));
    ok = Py_REFCNT(item) == before + 1;
    PyArray_Item_XDECREF(ptr, PyArray_DESCR(a));
    return ok && Py_REFCNT(item) == before ? 0 : 2;
}

// Hand out a live block so Python can check the public tracemalloc
// domain between operations. These slots also work without the GIL.
void *new_block(size_t size, int zeroed) {
    if (_import_array() < 0) return NULL;
    void *p;
    Py_BEGIN_ALLOW_THREADS
    p = zeroed ? PyDataMem_NEW_ZEROED(size, 1) : PyDataMem_NEW(size);
    Py_END_ALLOW_THREADS
    return p;
}

void *resize_block(void *p, size_t size) {
    void *q;
    Py_BEGIN_ALLOW_THREADS
    q = PyDataMem_RENEW(p, size);
    Py_END_ALLOW_THREADS
    return q;
}

void release_block(void *p) {
    Py_BEGIN_ALLOW_THREADS
    PyDataMem_FREE(p);
    Py_END_ALLOW_THREADS
}

int data_blocks(void) {
    if (_import_array() < 0) return -1;
    unsigned char *p = PyDataMem_NEW(13);
    if (!p) return 1;
    memset(p, 73, 13);
    unsigned char *q = PyDataMem_RENEW(p, 4000);
    if (!q) { PyDataMem_FREE(p); return 2; }
    int ok = 1;
    for (int i = 0; i < 13; ++i) ok &= q[i] == 73;
    PyDataMem_FREE(q);
    if (!ok) return 3;
    q = PyDataMem_NEW_ZEROED(11, 7);
    if (!q) return 4;
    for (int i = 0; i < 77; ++i) ok &= q[i] == 0;
    PyDataMem_FREE(q);
    return ok ? 0 : 5;
}

int copy_back(PyArrayObject *target, PyObject *value) {
    if (_import_array() < 0) return -1;
    PyArrayObject *temp = (PyArrayObject *)PyArray_NewCopy(target, NPY_CORDER);
    if (!temp) return -1;
    int error = 0;
    if (PyArray_SetUpdateIfCopyBase(temp, target) != -1 ||
            !PyErr_ExceptionMatches(PyExc_RuntimeError)) { error = 1; goto done; }
    PyErr_Clear();
    Py_INCREF(target);
    if (PyArray_SetWritebackIfCopyBase(temp, target) < 0) { error = -1; goto done; }
    if (PyArray_ISWRITEABLE(target) || PyArray_BASE(temp) != (PyObject *)target)
        error = 2;
    if (PyArray_FailUnlessWriteable(target, "target") != -1 ||
            !PyErr_ExceptionMatches(PyExc_ValueError)) error = 3;
    PyErr_Clear();
    if (PyArray_FillWithScalar(temp, value) < 0) error = -1;
    if (PyArray_ResolveWritebackIfCopy(temp) != 1 ||
            PyArray_ResolveWritebackIfCopy(temp) != 0 ||
            PyArray_ResolveWritebackIfCopy(NULL) != 0) error = 4;
    if (!PyArray_ISWRITEABLE(target) || PyArray_BASE(temp)) error = 5;
done:
    Py_DECREF(temp);
    return error;
}

PyObject *owned_view(PyArrayObject *a) {
    if (_import_array() < 0) return NULL;
    PyArray_Descr *d = PyArray_DESCR(a);
    Py_INCREF(d);
    PyArrayObject *v = (PyArrayObject *)PyArray_NewFromDescr(
        &PyArray_Type, d, PyArray_NDIM(a), PyArray_DIMS(a), PyArray_STRIDES(a),
        PyArray_DATA(a), NPY_ARRAY_WRITEABLE, NULL);
    if (!v) return NULL;
    if (PyArray_SetBaseObject(v, Py_NewRef(a)) < 0) { Py_DECREF(v); return NULL; }
    PyArray_UpdateFlags(v, NPY_ARRAY_UPDATE_ALL);
    return (PyObject *)v;
}
