// A consumer compiled with the reference wheel's headers. No NumPy library
// is linked, and no Rust implementation detail appears here.
#define NPY_TARGET_VERSION NPY_2_5_API_VERSION
#define NPY_NO_DEPRECATED_API NPY_2_0_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <numpy/arrayscalars.h>
#include <numpy/ufuncobject.h>
#include <stddef.h>
#include <string.h>

int ravel_axis(PyArrayObject *a, PyObject *arrays, PyObject *copies) {
    if (_import_array() < 0) return 1;
    int axis = 0;
    if (!PyArray_AxisConverter(Py_None, &axis) || axis != NPY_RAVEL_AXIS) return 2;
    PyArrayObject *r = (PyArrayObject *)PyArray_Repeat(a, copies, axis);
    if (!r) return 3;
    int ok = PyArray_NDIM(r) == 1 && PyArray_SIZE(r) == 12;
    Py_DECREF(r);
    if (!ok) return 4;
    r = (PyArrayObject *)PyArray_Concatenate(arrays, axis);
    if (!r) return 5;
    ok = PyArray_NDIM(r) == 1 && PyArray_SIZE(r) == 12;
    Py_DECREF(r);
    if (!ok) return 6;
    PyObject *bad = PyArray_Repeat(a, copies, NPY_MAXDIMS);
    if (bad || !PyErr_ExceptionMatches(PyExc_IndexError)) {
        Py_XDECREF(bad);
        return 7;
    }
    PyErr_Clear();
    bad = PyArray_Concatenate(arrays, NPY_MAXDIMS);
    if (bad || !PyErr_ExceptionMatches(PyExc_IndexError)) {
        Py_XDECREF(bad);
        return 8;
    }
    PyErr_Clear();
    return 0;
}

int flat(PyArrayIterObject *it, PyArrayObject *base) {
    if (sizeof *it != (size_t)Py_TYPE(it)->tp_basicsize) return 1;
    if (it->ao != base || it->size != 6 || it->nd_m1 != 1) return 2;
    if (it->strides[0] != -8 || it->strides[1] != 24) return 3;
    if (it->dims_m1[0] != 2 || it->factors[0] != 2 || it->backstrides[0] != -16) return 4;
    npy_intp pos[] = {1, 1};
    PyArray_ITER_GOTO1D(it, 3);
    if (it->translate(it, pos) != PyArray_ITER_DATA(it)) return 5;
    if (*(double *)PyArray_ITER_DATA(it) != 4.) return 6;
    PyArray_ITER_NEXT(it);
    return 0;
}

int multi(PyArrayMultiIterObject *m) {
    if (offsetof(PyArrayMultiIterObject, iters) + 64 * sizeof(void *) !=
            (size_t)Py_TYPE(m)->tp_basicsize) return 1;
    if (m->numiter != 2 || m->nd != 2 || m->size != 6) return 2;
    if (m->dimensions[0] != 2 || m->dimensions[1] != 3) return 3;
    PyArray_MultiIter_RESET(m);
    PyArray_MultiIter_NEXT(m);
    if (*(double *)PyArray_MultiIter_DATA(m, 0) != 1.) return 4;
    if (*(double *)PyArray_MultiIter_DATA(m, 1) != 5.) return 5;
    return 0;
}

// Public prefix documented by ufunc._get_strided_loop.
typedef struct {
    PyArrayMethod_StridedLoop *loop;
    PyArrayMethod_Context *context;
    NpyAuxData *auxdata;
    npy_bool needs_python;
    npy_bool no_fp_errors;
} CallInfo;

static CallInfo *loop_info(PyObject *capsule) {
    return PyCapsule_GetPointer(capsule, "numpy_1.24_ufunc_call_info");
}

int header_flags(PyUFuncObject *op) {
    return op->_ufunc_flags;
}

int loop_flags(PyUFuncObject *ufunc, PyObject *capsule, PyObject *types, int bound) {
    CallInfo *info = loop_info(capsule);
    if (!info || !info->context || !!info->loop != bound) return -1;
    PyArrayMethod_Context *ctx = info->context;
    if (ctx->caller != (PyObject *)ufunc || !ctx->method) return -2;
    if (!ctx->descriptors || PyTuple_GET_SIZE(types) != ufunc->nargs) return -3;
    for (int i = 0; i < ufunc->nargs; i++) {
        if ((PyObject *)ctx->descriptors[i] != PyTuple_GET_ITEM(types, i)) return -4;
    }
    int flags = ufunc->_ufunc_flags << 2;
    if (bound) {
        flags |= (info->needs_python << 1) | info->no_fp_errors;
        if (info->auxdata) {
            if (!info->auxdata->free) return -5;
            flags |= 1 << 16;
            if (info->auxdata->clone) flags |= 1 << 17;
        }
    } else if (info->auxdata) return -6;
    return flags;
}

PyObject *loop_method(PyObject *capsule) {
    CallInfo *info = loop_info(capsule);
    if (!info) return NULL;
    return Py_NewRef((PyObject *)info->context->method);
}

int invoke_negative(PyObject *capsule) {
    // No Python reference to the tuple of dtypes is required.
    CallInfo *info = loop_info(capsule);
    if (!info || !info->loop || info->needs_python) return 1;
    if (info->context->descriptors[0]->type_num != NPY_DOUBLE ||
        info->context->descriptors[1]->type_num != NPY_DOUBLE) return 2;
    double source[] = {1., 2., -3.}, result[] = {0., 0., 0.};
    char *data[] = {(char *)&source[2], (char *)result};
    npy_intp size = 3, steps[] = {-(npy_intp)sizeof(double), sizeof(double)};
    int rc;
    PyArrayMethod_Context copy = *info->context;
    Py_BEGIN_ALLOW_THREADS
    rc = info->loop(&copy, data, &size, steps, info->auxdata);
    Py_END_ALLOW_THREADS
    if (rc != 0) return 3;
    return result[0] != 3. || result[1] != -2. || result[2] != -1. ? 4 : 0;
}

int add(PyUFuncObject *f) {
    if (sizeof *f != (size_t)Py_TYPE(f)->tp_basicsize) return 1;
    if (f->nin != 2 || f->nout != 1 || f->nargs != 3 || strcmp(f->name, "add")) return 2;
    if (!f->functions || !f->data || !f->types || !f->doc || !f->vectorcall) return 3;
    for (int i = 0; i < f->ntypes; i++) {
        const char *t = f->types + 3 * i;
        if (t[0] != NPY_DOUBLE || t[1] != NPY_DOUBLE || t[2] != NPY_DOUBLE) continue;
        double a[] = {1., 2.}, b = 7., c[] = {0., 0.};
        char *p[] = {(char *)a, (char *)&b, (char *)c};
        npy_intp n = 2, strides[] = {sizeof(double), 0, sizeof(double)};
        f->functions[i](p, &n, strides, f->data[i]);
        return (c[0] == 8. && c[1] == 9.) ? 0 : 4;
    }
    return 5;
}

int gufunc(PyUFuncObject *f) {
    if (!f->core_enabled || f->core_num_dim_ix != 3) return 1;
    if (strcmp(f->core_signature, "(n?,k),(k,m?)->(n?,m?)")) return 2;
    if (f->core_num_dims[0] != 2 || f->core_offsets[2] != 4) return 3;
    if (f->core_dim_ixs[5] != 2 || f->core_dim_sizes[1] != -1) return 4;
    if (!(f->core_dim_flags[0] & UFUNC_CORE_DIM_CAN_IGNORE)) return 5;
    return 0;
}

static void offset_loop(char **args, npy_intp const *dims,
                        npy_intp const *strides, void *data) {
    for (npy_intp i = 0; i < dims[0]; ++i) {
        *(double *)(args[1] + i * strides[1]) =
            *(double *)(args[0] + i * strides[0]) + *(double *)data;
    }
}

PyObject *consumer(PyObject *input) {
    if (_import_array() < 0 || _import_umath() < 0) return NULL;
    if (PyArray_GetNDArrayCVersion() != NPY_VERSION ||
            PyArray_GetNDArrayCFeatureVersion() != NPY_API_VERSION) {
        PyErr_SetString(PyExc_ValueError, "ABI or feature version mismatch");
        return NULL;
    }
    PyArrayObject *a = (PyArrayObject *)PyArray_FROM_OTF(
        input, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);
    if (!a) return NULL;
    PyArrayObject *b = (PyArrayObject *)PyArray_NewLikeArray(
        a, NPY_CORDER, NULL, 0);
    if (!b) { Py_DECREF(a); return NULL; }
    int error = PyArray_CopyInto(b, a);
    Py_DECREF(a);
    if (error < 0) { Py_DECREF(b); return NULL; }
    if (PyArray_SIZE(b) != 6 || PyArray_TYPE(b) != NPY_DOUBLE ||
            Py_TYPE(b) != &PyArray_Type || Py_TYPE(PyArray_DESCR(b)) !=
            (PyTypeObject *)&PyArray_DoubleDType) {
        Py_DECREF(b);
        PyErr_SetString(PyExc_ValueError, "wrong shape or dtype");
        return NULL;
    }
    char *p = PyArray_GETPTR2(b, 0, 1);
    PyObject *x = PyArray_GETITEM(b, p);
    if (!x) { Py_DECREF(b); return NULL; }
    error = PyArray_SETITEM(b, PyArray_GETPTR2(b, 1, 1), x);
    Py_DECREF(x);
    if (error < 0) { Py_DECREF(b); return NULL; }
    static PyUFuncGenericFunction loops[] = {offset_loop};
    static double offset = 2.5;
    static void *data[] = {&offset};
    static const char types[] = {NPY_DOUBLE, NPY_DOUBLE};
    PyObject *f = PyUFunc_FromFuncAndData(loops, data, types, 1, 1, 1,
        PyUFunc_None, "offset", "Add 2.5.", 0);
    if (!f) { Py_DECREF(b); return NULL; }
    PyObject *answer = PyObject_CallOneArg(f, (PyObject *)b);
    Py_DECREF(f);
    Py_DECREF(b);
    if (!answer) return NULL;
    return Py_BuildValue("(NOO)", answer, PyArrayScalar_False, PyArrayScalar_True);
}

int multi_new(PyObject *input) {
    if (_import_array() < 0) return -1;
    PyObject *a = PyArray_MultiIterNew(2, input, input);
    if (!a) return -1;
    PyObject *items[] = {input};
    PyObject *b = PyArray_MultiIterFromObjects(items, 1, 1, input);
    if (!b) { Py_DECREF(a); return -1; }
    PyArrayMultiIterObject *m = (PyArrayMultiIterObject *)a;
    PyArrayMultiIterObject *n = (PyArrayMultiIterObject *)b;
    PyArrayIterObject *it = m->iters[0];
    int error = 0;
    if (m->size != 6 || n->size != 6 || n->numiter != 2) error = 1;
    if (PyArray_RemoveSmallest(m) != 0 || m->size != 2) error = 2;
    if (PyArray_Broadcast(m) || m->size != 6 || m->iters[0] != it) error = 3;
    if (it->size != 6 || it->strides[0] != -(npy_intp)sizeof(double)) error = 4;
    Py_DECREF(a);
    Py_DECREF(b);
    return error;
}

static double square(double x) { return x * x; }
static double sum(double x, double y) { return x + y; }
static long double suml(long double x, long double y) { return x + y; }
static void cmul(double *a, double *b, double *out) {
    out[0] = a[0] * b[0] - a[1] * b[1];
    out[1] = a[1] * b[0] + a[0] * b[1];
}
static void negate_loop(char **args, npy_intp const *dims,
                        npy_intp const *strides, void *data) {
    offset_loop(args, dims, strides, data);
    for (npy_intp i = 0; i < dims[0]; ++i) {
        double *p = (double *)(args[1] + i * strides[1]);
        *p = -*p;
    }
}

int generic_loops(void) {
    if (_import_array() < 0 || _import_umath() < 0) return -1;
    npy_intp count = 2;
    float x[] = {1, 2}, y = 3, z[] = {0, 0};
    char *args[] = {(char *)(x+1), (char *)&y, (char *)z};
    npy_intp strides[] = {-(npy_intp)sizeof(float), 0, sizeof(float)};
    PyUFunc_ff_f_As_dd_d(args, &count, strides, (void *)sum);
    if (z[0] != 5 || z[1] != 4) return 1;
    npy_half h[] = {0x4000, 0x4200}, out[] = {0, 0};
    char *halves[] = {(char *)h, (char *)out};
    npy_intp hs[] = {sizeof(npy_half), sizeof(npy_half)};
    PyUFunc_e_e_As_d_d(halves, &count, hs, (void *)square);
    if (out[0] != 0x4400 || out[1] != 0x4880) return 2;
    count = 1;
    float q[] = {1, 2}, b[] = {3, 4}, c[] = {0, 0};
    char *complex_args[] = {(char *)q, (char *)b, (char *)c};
    PyUFunc_FF_F_As_DD_D(complex_args, &count, strides, (void *)cmul);
    if (c[0] != -5 || c[1] != 10) return 3;
    long double l = 2.25L, r = 1.125L, d = 0;
    char *long_args[] = {(char *)&l, (char *)&r, (char *)&d};
    PyUFunc_gg_g(long_args, &count, strides, (void *)suml);
    if (d != 3.375L) return 4;
    PyObject *v = PyLong_FromLong(7), *w = NULL;
    if (!v) return -1;
    char *objects[] = {(char *)&v, (char *)&v, (char *)&w};
    PyUFunc_OO_O(objects, &count, strides, (void *)PyNumber_Add);
    Py_DECREF(v);
    if (!w) return -1;
    long value = PyLong_AsLong(w);
    Py_DECREF(w);
    return value == 14 ? 0 : 5;
}

PyObject *exchange_loop(PyObject *input) {
    if (_import_array() < 0 || _import_umath() < 0) return NULL;
    static PyUFuncGenericFunction loops[] = {offset_loop};
    static double offset = 2.5;
    static void *data[] = {&offset};
    static const char types[] = {NPY_DOUBLE, NPY_DOUBLE};
    PyObject *f = PyUFunc_FromFuncAndData(loops, data, types, 1, 1, 1,
        PyUFunc_None, "offset", "Add 2.5.", 0);
    if (!f) return NULL;
    const int signature[] = {NPY_DOUBLE, NPY_DOUBLE};
    PyUFuncGenericFunction previous = NULL;
    int status = PyUFunc_ReplaceLoopBySignature((PyUFuncObject *)f, negate_loop,
                                              signature, &previous);
    if (status < 0 || previous != offset_loop) {
        Py_DECREF(f);
        PyErr_SetString(PyExc_ValueError, "cannot replace the loop");
        return NULL;
    }
    PyObject *result = PyObject_CallOneArg(f, input);
    loops[0] = previous;
    Py_DECREF(f);
    return result;
}

/* These return arrays even when the Python methods return scalars.
 * The third argument of PyArray_Choose is a caller-owned destination. */
PyObject *scalar_selection(PyArrayObject *indices, PyObject *choices,
                           PyArrayObject *out, PyArrayObject *source) {
    if (_import_array() < 0) return NULL;
    PyObject *wrapped = NULL, *clipped = NULL, *taken = NULL, *order = NULL;
    PyObject *rounded = NULL, *results = NULL;
    wrapped = PyArray_Choose(indices, choices, NULL, NPY_WRAP);
    if (!wrapped) goto done;
    clipped = PyArray_Choose(indices, choices, out, NPY_CLIP);
    if (!clipped) goto done;
    taken = PyArray_TakeFrom(source, (PyObject *)indices, 0, NULL, NPY_RAISE);
    if (!taken) goto done;
    order = PyArray_LexSort(choices, -1);
    if (!order) goto done;
    rounded = PyArray_Round(indices, 2, NULL);
    if (rounded)
        results = PyTuple_Pack(5, wrapped, clipped, taken, order, rounded);
done:
    Py_XDECREF(wrapped);
    Py_XDECREF(clipped);
    Py_XDECREF(taken);
    Py_XDECREF(order);
    Py_XDECREF(rounded);
    return results;
}

PyObject *vector_products(PyObject *left, PyObject *right, PyArrayObject *out) {
    if (_import_array() < 0) return NULL;
    PyObject *inner = PyArray_InnerProduct(left, right);
    if (!inner) return NULL;
    PyObject *dot = PyArray_MatrixProduct(left, right);
    PyObject *into = dot ? PyArray_MatrixProduct2(left, right, out) : NULL;
    PyObject *results = into ? PyTuple_Pack(3, inner, dot, into) : NULL;
    Py_DECREF(inner);
    Py_XDECREF(dot);
    Py_XDECREF(into);
    return results;
}

PyObject *axis_operation(int slot, PyArrayObject *a, int axis, PyObject *output) {
    if (_import_array() < 0) return NULL;
    PyArrayObject *out = output == Py_None ? NULL : (PyArrayObject *)output;
    switch (slot) {
        case 139: return PyArray_Max(a, axis, out);
        case 140: return PyArray_Min(a, axis, out);
        case 141: return PyArray_Ptp(a, axis, out);
        case 142: return PyArray_Mean(a, axis, NPY_NOTYPE, out);
        case 148: return PyArray_Std(a, axis, NPY_NOTYPE, out, 0);
        case -148: return PyArray_Std(a, axis, NPY_NOTYPE, out, 1);
        case 149: return PyArray_Sum(a, axis, NPY_DOUBLE, out);
        case 150: return PyArray_CumSum(a, axis, NPY_NOTYPE, out);
        case 151: return PyArray_Prod(a, axis, NPY_NOTYPE, out);
        case 152: return PyArray_CumProd(a, axis, NPY_NOTYPE, out);
        case 153: return PyArray_All(a, axis, out);
        case 154: return PyArray_Any(a, axis, out);
        default:
            PyErr_SetString(PyExc_ValueError, "unknown reduction");
            return NULL;
    }
}

PyObject *selection(PyObject *input) {
    if (_import_array() < 0) return NULL;
    PyArrayObject *a = (PyArrayObject *)input;
    PyArrayObject *work = (PyArrayObject *)PyArray_NewCopy(a, NPY_FORTRANORDER);
    PyObject *arg = NULL, *keys = NULL, *taken = NULL, *sum = NULL, *out = NULL;
    PyObject *prod = NULL, *diagonal = NULL, *mean = NULL;
    if (!work || PyArray_Sort(work, 0, NPY_STABLESORT) < 0) goto fail;
    arg = PyArray_ArgMax(a, NPY_RAVEL_AXIS, NULL);
    if (!arg || !PyArray_Check(arg)) goto fail;
    keys = Py_BuildValue("[ii]", 2, 0);
    if (!keys) goto fail;
    taken = PyArray_TakeFrom(work, keys, 0, NULL, NPY_RAISE);
    if (!taken) goto fail;
    sum = PyArray_Sum(a, 1, NPY_DOUBLE, NULL);
    if (!sum) goto fail;
    mean = PyArray_Mean(a, NPY_RAVEL_AXIS, NPY_DOUBLE, NULL);
    if (!mean) goto fail;
    PyArrayObject *operands[] = {a, a};
    prod = (PyObject *)PyArray_EinsteinSum("ij,ij->j", 2, operands, NULL,
                                          NPY_KEEPORDER, NPY_SAFE_CASTING, NULL);
    if (!prod) goto fail;
    diagonal = PyArray_Diagonal(a, 0, 0, 1);
    if (!diagonal) goto fail;
    out = Py_BuildValue("(OOOOOOn)", arg, taken, sum, mean, prod, diagonal,
                        PyArray_CountNonzero(a));
fail:
    Py_XDECREF(work);
    Py_XDECREF(arg);
    Py_XDECREF(keys);
    Py_XDECREF(taken);
    Py_XDECREF(sum);
    Py_XDECREF(mean);
    Py_XDECREF(prod);
    Py_XDECREF(diagonal);
    return out;
}

int storage(PyObject *input) {
    if (_import_array() < 0) return -1;
    PyObject *obj = input;
    double **rows = NULL;
    npy_intp dims[2] = {0};
    if (PyArray_AsCArray(&obj, &rows, dims, 2,
                         PyArray_DescrFromType(NPY_DOUBLE)) < 0) return -1;
    int error = dims[0] != 3 || dims[1] != 2 || rows[1][1] != 4;
    if (PyArray_Free(obj, rows) < 0) return 2;
    if (error) return 1;
    FILE *file = tmpfile();
    if (!file) return 3;
    if (PyArray_ToFile((PyArrayObject *)input, file, NULL, NULL) < 0) {
        fclose(file);
        return -1;
    }
    rewind(file);
    obj = PyArray_FromFile(file, PyArray_DescrFromType(NPY_DOUBLE), -1, NULL);
    fclose(file);
    if (!obj) return -1;
    PyArrayObject *a = (PyArrayObject *)obj;
    error = PyArray_SIZE(a) != 6 || ((double *)PyArray_DATA(a))[5] != 3;
    Py_DECREF(obj);
    if (error) return 4;
    obj = PyArray_FromString("", 0, PyArray_DescrFromType(NPY_INT), -1, " ");
    if (!obj) return -1;
    a = (PyArrayObject *)obj;
    error = PyArray_SIZE(a) != 0 || PyArray_STRIDE(a, 0) != sizeof(int);
    Py_DECREF(obj);
    if (error) return 91;
    file = tmpfile();
    if (!file) return 92;
    obj = PyArray_FromFile(file, PyArray_DescrFromType(NPY_DOUBLE), -1, ",");
    fclose(file);
    if (!obj) return -1;
    a = (PyArrayObject *)obj;
    error = PyArray_SIZE(a) != 0 || PyArray_STRIDE(a, 0) != sizeof(double);
    Py_DECREF(obj);
    if (error) return 93;
    char text[] = "3, 5, 7";
    obj = PyArray_FromString(text, strlen(text), PyArray_DescrFromType(NPY_INT), -1, ",");
    if (!obj) return -1;
    a = (PyArrayObject *)obj;
    error = PyArray_SIZE(a) != 3 || ((int *)PyArray_DATA(a))[2] != 7;
    Py_DECREF(obj);
    if (error) return 5;
    PyArray_Descr *dt = PyArray_DescrNewFromType(NPY_STRING);
    if (!dt) return -1;
    PyDataType_SET_ELSIZE(dt, 3);
    obj = PyArray_FromString("abcdef", 6, dt, 2, NULL);
    if (!obj) return -1;
    a = (PyArrayObject *)obj;
    error = PyArray_ITEMSIZE(a) != 3 || memcmp(PyArray_DATA(a), "abcdef", 6);
    Py_DECREF(obj);
    return error ? 6 : 0;
}

// Fresh time descriptors may be initialized by a C owner before array
// construction (borrowed Arrow storage) or just afterwards (copied blocks).
PyObject *new_ticks(int duration, int early, int multiplier) {
    if (_import_array() < 0) return NULL;
    int type = duration ? NPY_TIMEDELTA : NPY_DATETIME;
    PyArray_Descr *descr = PyArray_DescrNewFromType(type);
    if (!descr) return NULL;
    if (early) {
        PyArray_Descr *copy = PyArray_DescrNew(descr);
        Py_DECREF(descr);
        if (!copy) return NULL;
        descr = copy;
        PyArray_DatetimeDTypeMetaData *info = (void *)PyDataType_C_METADATA(descr);
        info->meta.base = NPY_FR_ms;
        info->meta.num = multiplier;
    }
    npy_intp n = 2;
    PyArrayObject *a = (PyArrayObject *)PyArray_SimpleNewFromDescr(1, &n, descr);
    if (!a) return NULL;
    if (!early) {
        PyArray_DatetimeDTypeMetaData *info = (void *)PyDataType_C_METADATA(PyArray_DESCR(a));
        info->meta.base = NPY_FR_ms;
        info->meta.num = multiplier;
    }
    npy_int64 *data = (npy_int64 *)PyArray_DATA(a);
    data[0] = 13;
    data[1] = -4;
    return (PyObject *)a;
}

// Both scalar casts must read a datetime's raw tick count. In particular
// a seconds-resolution scalar need not be convertible with Python int().
int scalar_ticks(PyObject *value) {
    if (PyArray_ImportNumPyAPI() < 0) return -1;
    PyArray_Descr *src = PyArray_DescrFromScalar(value);
    if (!src) return -1;
    PyArray_Descr *dst = PyArray_DescrFromType(NPY_INT64);
    if (!dst) { Py_DECREF(src); return -1; }
    npy_int64 a = 0, b = 0;
    int status = PyArray_CastScalarToCtype(value, &a, dst);
    if (!status) status = PyArray_CastScalarDirect(value, src, &b, NPY_INT64);
    Py_DECREF(src);
    Py_DECREF(dst);
    if (status < 0) return -1;
    return a == 1577836800 && b == a ? 0 : 1;
}

int metadata(PyObject *input, PyObject *stamp, PyObject *pydate) {
    if (_import_array() < 0) return -1;
    PyArrayObject *a = (PyArrayObject *)input;
    npy_stride_sort_item order[2];
    PyArray_CreateSortedStridePerm(2, PyArray_STRIDES(a), order);
    if (order[0].perm != 1 || order[1].perm != 0) return 1;
    if (!PyArray_CheckStrides(8, 2, 48, 16, PyArray_DIMS(a), PyArray_STRIDES(a))) return 2;
    if (PyArray_CheckStrides(8, 2, 48, 0, PyArray_DIMS(a), PyArray_STRIDES(a))) return 3;
    double *zero = (double *)PyArray_Zero(a), *one = (double *)PyArray_One(a);
    if (!zero || !one || *zero != 0 || *one != 1) return 4;
    PyDataMem_FREE(zero);
    PyDataMem_FREE(one);
    PyArray_DTypeMeta *classes[] = {&PyArray_IntDType, &PyArray_DoubleDType};
    PyArray_DTypeMeta *result = PyArray_PromoteDTypeSequence(2, classes);
    if (!result) return -1;
    PyArray_Descr *dtype = PyArray_GetDefaultDescr(result);
    Py_DECREF(result);
    if (!dtype || dtype != PyArray_DESCR(a)) return 5;
    Py_DECREF(dtype);
    PyArray_DatetimeDTypeMetaData *info = (PyArray_DatetimeDTypeMetaData *)
        PyDataType_C_METADATA((PyArray_Descr *)stamp);
    if (!info || info->meta.base != NPY_FR_m || info->meta.num != 15) return 6;
    npy_datetimestruct dt;
    if (NpyDatetime_ConvertDatetime64ToDatetimeStruct(&info->meta, 7, &dt) < 0) return -1;
    if (dt.year != 1970 || dt.hour != 1 || dt.min != 45) return 7;
    npy_datetime ticks;
    if (NpyDatetime_ConvertDatetimeStructToDatetime64(&info->meta, &dt, &ticks) < 0) return -1;
    if (ticks != 7) return 8;
    NPY_DATETIMEUNIT best;
    if (NpyDatetime_ConvertPyDateTimeToDatetimeStruct(pydate, &dt, &best, 0)) return 9;
    if (dt.year != 2024 || dt.day != 29 || best != NPY_FR_D) return 10;
    npy_bool special = 1;
    if (NpyDatetime_ParseISO8601Datetime("2020-02-29T10:15", 16, NPY_FR_m,
            NPY_SAFE_CASTING, &dt, &best, &special) < 0) return -1;
    if (special || dt.day != 29 || dt.hour != 10 || best != NPY_FR_m) return 11;
    char buf[128] = {0};
    int length = NpyDatetime_GetDatetimeISO8601StrLen(0, best);
    if (length > 128 || length < 16) return 12;
    if (NpyDatetime_MakeISO8601Datetime(&dt, buf, sizeof buf, 0, 0, best, -1,
                                       NPY_SAFE_CASTING) < 0) return -1;
    if (strcmp(buf, "2020-02-29T10:15")) return 13;
    dt.year = 1960;
    if (NpyDatetime_MakeISO8601Datetime(&dt, buf, sizeof buf, 1, 1, best, -1,
                                       NPY_SAFE_CASTING) < 0) return -1;
    return strcmp(buf, "1960-02-29T10:15Z") ? 14 : 0;
}

int iterator(PyObject *input) {
    if (_import_array() < 0) return -1;
    PyArrayObject *a = (PyArrayObject *)input;
    NpyIter *iter = NpyIter_New(a, NPY_ITER_READONLY | NPY_ITER_MULTI_INDEX |
                               NPY_ITER_C_INDEX, NPY_CORDER, NPY_NO_CASTING, NULL);
    if (!iter) return -1;
    int error = 0;
    npy_intp shape[2], index[2] = {1, 0};
    if (NpyIter_GetNDim(iter) != 2 || NpyIter_GetNOp(iter) != 1 ||
        NpyIter_GetIterSize(iter) != 6 || !NpyIter_HasMultiIndex(iter) ||
        !NpyIter_HasIndex(iter) || NpyIter_IsBuffered(iter)) error = 1;
    if (!NpyIter_GetShape(iter, shape) || shape[0] != 3 || shape[1] != 2) error = 2;
    NpyIter_IterNextFunc *next = NpyIter_GetIterNext(iter, NULL);
    NpyIter_GetMultiIndexFunc *multi = NpyIter_GetGetMultiIndex(iter, NULL);
    char **ptrs = NpyIter_GetDataPtrArray(iter);
    npy_intp *flat = NpyIter_GetIndexPtr(iter);
    if (!next || !multi || !ptrs || !flat) error = 3;
    if (!error) {
        if (!NpyIter_GotoMultiIndex(iter, index) || *flat != 2 ||
            *(double *)ptrs[0] != 1) error = 4;
        if (!next(iter) || *flat != 3 || *(double *)ptrs[0] != 4) error = 5;
        multi(iter, index);
        if (index[0] != 1 || index[1] != 1) error = 6;
        NpyIter *other = NpyIter_Copy(iter);
        if (!other || NpyIter_GetIterIndex(other) != 3 ||
            !NpyIter_GotoIndex(other, 5) ||
            *(double *)NpyIter_GetDataPtrArray(other)[0] != 3 ||
            *flat != 3) error = 7;
        NpyIter_Deallocate(other);
        if (!NpyIter_Reset(iter, NULL) || *flat != 0 || *(double *)ptrs[0] != 2)
            error = 8;
        PyArrayObject *view = NpyIter_GetIterView(iter, 0);
        if (!view || PyArray_SIZE(view) != 6) error = 9;
        Py_XDECREF(view);
    }
    if (!NpyIter_Deallocate(iter) || error) return error ? error : 10;
    PyArrayObject *op[] = {a, NULL};
    npy_uint32 flags[] = {NPY_ITER_READONLY | NPY_ITER_CONTIG,
                          NPY_ITER_WRITEONLY | NPY_ITER_ALLOCATE};
    iter = NpyIter_AdvancedNew(2, op, NPY_ITER_EXTERNAL_LOOP | NPY_ITER_BUFFERED,
                               NPY_CORDER, NPY_SAFE_CASTING, flags, NULL,
                               -1, NULL, NULL, 2);
    if (!iter) return -1;
    PyArrayObject *output = NpyIter_GetOperandArray(iter)[1];
    Py_INCREF(output);
    npy_intp *steps = NpyIter_GetInnerStrideArray(iter);
    npy_intp *len = NpyIter_GetInnerLoopSizePtr(iter);
    next = NpyIter_GetIterNext(iter, NULL);
    ptrs = NpyIter_GetDataPtrArray(iter);
    int visited = 0;
    do {
        for (npy_intp j = 0; j < *len; ++j) {
            *(double *)(ptrs[1] + steps[1]*j) =
                3 * *(double *)(ptrs[0] + steps[0]*j);
            ++visited;
        }
    } while (next(iter));
    if (*len != 0) error = 13;
    if (!NpyIter_Deallocate(iter) || visited != 6) error = 11;
    if (*(double *)PyArray_GETPTR2(output, 0, 1) != 15 ||
        *(double *)PyArray_GETPTR2(output, 2, 0) != 0) error = 12;
    Py_DECREF(output);
    return error;
}

// NumExpr's full-block loop advances with the GIL released and inspects
// *len, even when iternext returned false. Never spin on a stale size.
int buffer_end(PyArrayObject *a) {
    if (_import_array() < 0) return -1;
    PyArrayObject *ops[] = {a, NULL};
    npy_uint32 flags[] = {NPY_ITER_READONLY, NPY_ITER_WRITEONLY | NPY_ITER_ALLOCATE};
    NpyIter *it = NpyIter_AdvancedNew(2, ops,
        NPY_ITER_BUFFERED | NPY_ITER_EXTERNAL_LOOP | NPY_ITER_RANGED |
        NPY_ITER_DELAY_BUFALLOC | NPY_ITER_REDUCE_OK, NPY_KEEPORDER,
        NPY_SAFE_CASTING, flags, NULL, -1, NULL, NULL, 1024);
    if (!it) return -1;
    int error = 0;
    npy_intp lengths[] = {2048, 1025, 1024, 1023, 1};
    for (int i = 0; i < 5; ++i) {
        if (!NpyIter_ResetToIterIndexRange(it, 1, lengths[i] + 1, NULL)) {
            error = -1;
            break;
        }
        npy_intp *len = NpyIter_GetInnerLoopSizePtr(it);
        NpyIter_IterNextFunc *next = NpyIter_GetIterNext(it, NULL);
        if (!next) { error = -1; break; }
        npy_intp total = 0;
        Py_BEGIN_ALLOW_THREADS
        do {
            if (*len <= 0 || *len > 1024 || total + *len > lengths[i]) {
                error = 1;
                break;
            }
            total += *len;
        } while (next(it));
        Py_END_ALLOW_THREADS
        if (error || total != lengths[i] || *len != 0) { error = 2 + i; break; }
    }
    if (!NpyIter_Deallocate(it)) return -1;
    return error;
}

/* a and b are two C-contiguous (2, 3) arrays of int16. */
int iterator_state(PyArrayObject *a, PyArrayObject *b, PyArrayObject *row) {
    if (_import_array() < 0) return -1;
    int error = 0;
    PyArrayObject *arrays[] = {a, b};
    npy_uint32 flags[] = {NPY_ITER_READONLY, NPY_ITER_WRITEONLY};
    NpyIter *it = NpyIter_MultiNew(2, arrays, NPY_ITER_RANGED | NPY_ITER_MULTI_INDEX,
            NPY_CORDER, NPY_NO_CASTING, flags, NULL);
    if (!it) return -1;
    char read[2], write[2];
    NpyIter_GetReadFlags(it, read);
    NpyIter_GetWriteFlags(it, write);
    if (!read[0] || read[1] || write[0] || !write[1]) error = 1;
    PyArray_Descr **descs = NpyIter_GetDescrArray(it);
    if (descs[0] != PyArray_DESCR(a) || descs[1] != PyArray_DESCR(b)) error = 2;
    if (NpyIter_IterationNeedsAPI(it) ||
        (NpyIter_GetTransferFlags(it) & NPY_METH_REQUIRES_PYAPI) ||
        NpyIter_RequiresBuffering(it) || NpyIter_HasExternalLoop(it)) error = 3;
    npy_intp *axis = NpyIter_GetAxisStrideArray(it, 0), strides[2];
    if (!axis || axis[0] != 6 || axis[1] != 6) error = 4;
    if (!NpyIter_CreateCompatibleStrides(it, 4, strides) ||
        strides[0] != 12 || strides[1] != 4) error = 5;
    char **data = NpyIter_GetDataPtrArray(it);
    char **initial = NpyIter_GetInitialDataPtrArray(it);
    if (!NpyIter_ResetToIterIndexRange(it, 1, 5, NULL)) error = 6;
    npy_intp start = -1, end = -1;
    NpyIter_GetIterIndexRange(it, &start, &end);
    if (start != 1 || end != 5 || data[0] != initial[0] + 2) error = 7;
    if (!NpyIter_GotoIterIndex(it, 3) || data[1] != initial[1] + 6) error = 8;
    char *bases[] = {PyArray_BYTES(b), PyArray_BYTES(a)};
    if (!NpyIter_ResetBasePointers(it, bases, NULL) || initial[0] != bases[0] ||
        data[1] != bases[1] + 2) error = 9;
    if (!NpyIter_Deallocate(it) || error) return error ? error : 10;

    it = NpyIter_New(a, NPY_ITER_READONLY | NPY_ITER_MULTI_INDEX,
                     NPY_CORDER, NPY_NO_CASTING, NULL);
    if (!it) return -1;
    if (!NpyIter_RemoveAxis(it, 0) || NpyIter_GetIterSize(it) != 3 ||
        !NpyIter_RemoveMultiIndex(it) || NpyIter_HasMultiIndex(it) ||
        !NpyIter_EnableExternalLoop(it) || !NpyIter_HasExternalLoop(it) ||
        *NpyIter_GetInnerLoopSizePtr(it) != 3) error = 11;
    if (!NpyIter_Deallocate(it) || error) return error ? error : 12;

    PyArray_Descr *dt = PyArray_DescrFromType(NPY_DOUBLE);
    if (!dt) return -1;
    it = NpyIter_New(a, NPY_ITER_READONLY | NPY_ITER_BUFFERED |
                     NPY_ITER_EXTERNAL_LOOP | NPY_ITER_GROWINNER |
                     NPY_ITER_DELAY_BUFALLOC, NPY_CORDER, NPY_SAFE_CASTING, dt);
    Py_DECREF(dt);
    if (!it) return -1;
    if (!NpyIter_HasDelayedBufAlloc(it) || !NpyIter_IsGrowInner(it) ||
        !NpyIter_RequiresBuffering(it) || NpyIter_GetBufferSize(it) <= 0) error = 13;
    if (!NpyIter_Reset(it, NULL) || NpyIter_HasDelayedBufAlloc(it)) error = 14;
    NpyIter_GetInnerFixedStrideArray(it, strides);
    if (strides[0] != sizeof(double) || *NpyIter_GetInnerLoopSizePtr(it) != 6)
        error = 15;
    if (!NpyIter_Deallocate(it) || error) return error ? error : 16;

    /* Reduction into a row which we see twice, once per input row. */
    arrays[1] = row;
    flags[1] = NPY_ITER_READWRITE;
    it = NpyIter_MultiNew(2, arrays, NPY_ITER_REDUCE_OK | NPY_ITER_EXTERNAL_LOOP,
                         NPY_CORDER, NPY_NO_CASTING, flags, NULL);
    if (!it) return -1;
    NpyIter_IterNextFunc *next = NpyIter_GetIterNext(it, NULL);
    if (!next || !NpyIter_IsFirstVisit(it, 1) || !next(it) ||
        NpyIter_IsFirstVisit(it, 1) || next(it)) error = 17;
    if (!NpyIter_Deallocate(it)) return 18;
    return error;
}

// Same-rank ndarray.resize must update a cached PyArray_DIMS pointer.
int resize_shape(PyArrayObject *a) {
    npy_intp *shape = PyArray_DIMS(a), *strides = PyArray_STRIDES(a);
    for (int i = 0; i < 8; i++) {
        npy_intp dims[] = {2 * shape[0] + 1, shape[1] + 1};
        PyArray_Dims requested = {dims, 2};
        PyObject *r = PyArray_Resize(a, &requested, 0, NPY_CORDER);
        if (!r) return 1;
        Py_DECREF(r);
        if (PyArray_DIMS(a) != shape || PyArray_STRIDES(a) != strides) return 2;
        if (shape[0] != dims[0] || shape[1] != dims[1]) return 3;
        if (strides[0] != dims[1] * (npy_intp)sizeof(int)) return 4;
    }
    return 0;
}

typedef struct {
    int allocs, zeros, resizes, releases, bad_size;
} Activity;
static Activity activity;

static void *test_alloc(void *ctx, size_t n) {
    ((Activity *)ctx)->allocs++;
    size_t *m = malloc(n + 64);
    if (!m) return NULL;
    *m = n;
    return (char *)m + 64;
}
static void *test_zero(void *ctx, size_t n, size_t width) {
    ((Activity *)ctx)->zeros++;
    void *r = test_alloc(ctx, n * width);
    if (r) memset(r, 0, n * width);
    return r;
}
static void *test_resize(void *ctx, void *p, size_t n) {
    ((Activity *)ctx)->resizes++;
    size_t *m = realloc((char *)p - 64, n + 64);
    if (!m) return NULL;
    *m = n;
    return (char *)m + 64;
}
static void test_free(void *ctx, void *p, size_t n) {
    ((Activity *)ctx)->releases++;
    size_t *m = (size_t *)((char *)p - 64);
    if (*m != n) ((Activity *)ctx)->bad_size++;
    free(m);
}
static PyDataMem_Handler test_handler = {
    "probe_allocator", 1,
    {&activity, test_alloc, test_zero, test_resize, test_free}
};

int set_policy(void) {
    PyObject *value = PyCapsule_New(&test_handler, "mem_handler", NULL);
    if (!value) return 1;
    PyObject *old = PyDataMem_SetHandler(value);
    Py_DECREF(value);
    if (!old) return 2;
    if (old != PyDataMem_DefaultHandler) return 3;
    Py_DECREF(old);
    PyObject *current = PyDataMem_GetHandler();
    if (current != value) return 4;
    Py_DECREF(current);
    return 0;
}

int reset_policy(void) {
    PyObject *old = PyDataMem_SetHandler(NULL);
    if (!old) return 1;
    if (old == PyDataMem_DefaultHandler) return 2;
    Py_DECREF(old);
    return 0;
}

int check_policy(void) {
    if (activity.allocs < 3 || activity.zeros < 1 || activity.resizes < 1) return 1;
    if (activity.releases != activity.allocs || activity.bad_size) return 2;
    return 0;
}

// Public StringDType fields and the no-GIL allocator API, including a
// duplicate and a non-string operand.
int string_values(PyArrayObject *a, PyArrayObject *b) {
    PyArray_StringDTypeObject *dtype = (PyArray_StringDTypeObject *)PyArray_DESCR(a);
    if (dtype->coerce || !dtype->array_owned || dtype->has_nan_na || !dtype->has_string_na) return 1;
    if (!dtype->na_object || PyUnicode_CompareWithASCIIString(dtype->na_object, "NA")) return 2;
    if (dtype->default_string.size != 2 || memcmp(dtype->default_string.buf, "NA", 2)) return 3;
    if (dtype->na_name.size != 2 || memcmp(dtype->na_name.buf, "NA", 2)) return 4;
    PyArray_Descr *plain = PyArray_DescrFromType(NPY_INT);
    PyArray_Descr *descs[] = {PyArray_DESCR(a), plain, PyArray_DESCR(b), PyArray_DESCR(a)};
    npy_string_allocator *locks[4];
    npy_packed_static_string *first = (void *)PyArray_GETPTR1(a, 0);
    npy_packed_static_string *second = (void *)PyArray_GETPTR1(a, 1);
    npy_packed_static_string *third = (void *)PyArray_GETPTR1(a, 2);
    npy_static_string value = {0, NULL};
    int result = 0;
    Py_BEGIN_ALLOW_THREADS
    NpyString_acquire_allocators(4, descs, locks);
    if (!locks[0] || locks[0] != dtype->allocator || locks[1] || !locks[2] ||
        locks[0] == locks[2] || locks[0] != locks[3]) result = 5;
    else if (NpyString_load(locks[0], first, &value) || value.size != 3 ||
             memcmp(value.buf, "one", 3)) result = 6;
    else if (NpyString_load(locks[0], second, &value) || value.size != 26 ||
             memcmp(value.buf, "abcdefghijklmnopqrstuvwxyz", 26)) result = 7;
    else if (NpyString_pack(locks[0], first, value.buf, value.size)) result = 8;
    else if (NpyString_pack_null(locks[0], second) ||
             NpyString_load(locks[0], second, &value) != 1 || value.size || value.buf) result = 9;
    NpyString_release_allocators(4, locks);
    npy_string_allocator *allocator = NpyString_acquire_allocator(dtype);
    if (NpyString_pack(allocator, third, "a\0b", 3)) result = 10;
    NpyString_release_allocator(allocator);
    Py_END_ALLOW_THREADS
    Py_DECREF(plain);
    return result;
}

int neighborhood(PyArrayObject *a, PyArrayObject *fill) {
    PyArrayIterObject *p = (PyArrayIterObject *)PyArray_IterNew((PyObject *)a);
    if (!p) return 1;
    npy_intp bounds[] = {-2, 2};
    const double expected[][5] = {
        {0, 0, 3, 2, 1}, {1, 1, 3, 2, 1}, {9, 9, 3, 2, 1},
        {2, 1, 3, 2, 1}, {2, 3, 3, 2, 1}
    };
    for (int mode = 0; mode < 5; mode++) {
        PyArrayNeighborhoodIterObject *n = (void *)PyArray_NeighborhoodIterNew(p, bounds, mode, fill);
        if (!n) return 2;
        if (sizeof *n != (size_t)Py_TYPE(n)->tp_basicsize || n->nd != 1 ||
            n->size != 5 || n->_internal_iter != p || n->dimensions[0] != 3) return 3;
        for (int i = 0; i < 5; i++) {
            if (*(double *)n->dataptr != expected[mode][i]) return 10 + mode;
            PyArrayNeighborhoodIter_Next(n);
        }
        PyArray_ITER_NEXT(p);
        PyArrayNeighborhoodIter_Reset(n);
        if (*(double *)n->dataptr != expected[mode][1]) return 20 + mode;
        PyArray_ITER_RESET(p);
        if (mode == NPY_NEIGHBORHOOD_ITER_CONSTANT_PADDING) {
            PyArrayNeighborhoodIter_Reset(n);
            npy_intp more[] = {-1, 2};
            PyArrayNeighborhoodIterObject *outer = (void *)
                PyArray_NeighborhoodIterNew((PyArrayIterObject *)n, more, 1, NULL);
            if (!outer) return 30;
            const double nested[] = {1, 9, 9, 3};
            for (int i = 0; i < 4; i++) {
                if (*(double *)outer->dataptr != nested[i]) return 31;
                PyArrayNeighborhoodIter_Next(outer);
            }
            Py_DECREF(outer);
        }
        Py_DECREF(n);
    }
    Py_DECREF(p);
    return 0;
}

// A legacy user dtype with real callbacks. Numeric conversions through
// RegisterCastFunc exercise both the fixed table and the cast dictionary.
static PyTypeObject BoxedInt = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "consumer.BoxedInt",
    .tp_basicsize = sizeof(PyObject) + sizeof(int),
    .tp_flags = Py_TPFLAGS_DEFAULT,
};
static PyObject *boxed_get(void *src, void *arr) {
    int value;
    memcpy(&value, src, sizeof value);
    return PyLong_FromLong(value);
}
static int boxed_set(PyObject *obj, void *dst, void *arr) {
    int value = (int)PyLong_AsLong(obj);
    if (PyErr_Occurred()) return -1;
    memcpy(dst, &value, sizeof value);
    return 0;
}
static void boxed_swap(void *dst, void *src, int swap, void *arr) {
    unsigned char *s = dst;
    if (src) memmove(dst, src, sizeof(int));
    if (swap) {
        for (size_t i = 0; i < sizeof(int) / 2; i++) {
            unsigned char t = s[i];
            s[i] = s[sizeof(int)-1-i];
            s[sizeof(int)-1-i] = t;
        }
    }
}
static void boxed_swapn(void *dst, npy_intp ds, void *src, npy_intp ss,
                        npy_intp n, int swap, void *arr) {
    for (npy_intp i = 0; i < n; i++) {
        boxed_swap((char *)dst + i*ds, src ? (char *)src + i*ss : NULL, swap, arr);
    }
}
static int boxed_compare(const void *a, const void *b, void *arr) {
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}
static int boxed_max(void *ptr, npy_intp n, npy_intp *out, void *arr) {
    int *x = ptr;
    *out = 0;
    for (npy_intp i = 1; i < n; i++) if (x[i] > x[*out]) *out = i;
    return 0;
}
static npy_bool boxed_truth(void *p, void *arr) {
    int value;
    memcpy(&value, p, sizeof value);
    return value > 0;
}
static int boxed_kind(void *arr) {
    return arr ? NPY_INTPOS_SCALAR : NPY_FLOAT_SCALAR;
}

static int boxed_fill(void *data, npy_intp n, void *arr) {
    int *x = data;
    for (npy_intp i = 2; i < n; i++) x[i] = x[i-1] + (x[1] - x[0]);
    return 0;
}
static void boxed_dot(void *x, npy_intp sx, void *y, npy_intp sy,
                      void *out, npy_intp n, void *arr) {
    int sum = 0;
    for (npy_intp i = 0; i < n; i++)
        sum += *(int *)((char *)x + i*sx) * *(int *)((char *)y + i*sy);
    *(int *)out = sum;
}
static void ints_to_boxes(void *x, void *y, npy_intp n, void *a, void *b) {
    for (npy_intp i = 0; i < n; i++) ((int *)y)[i] = ((int *)x)[i] + 7;
}
static void boxes_to_ints(void *x, void *y, npy_intp n, void *a, void *b) {
    for (npy_intp i = 0; i < n; i++) ((int *)y)[i] = ((int *)x)[i] - 7;
}
static void neg_boxes(char **ptr, const npy_intp *n, const npy_intp *steps, void *data) {
    for (npy_intp i = 0; i < *n; i++) {
        *(int *)(ptr[1] + i*steps[1]) = -*(int *)(ptr[0] + i*steps[0]);
    }
}

PyObject *register_boxes(PyObject *negative) {
    if (_import_array() < 0 || _import_umath() < 0) return NULL;
    static PyArray_ArrFuncs ops;
    static PyArray_DescrProto proto;
    BoxedInt.tp_base = &PyGenericArrType_Type;
    if (PyType_Ready(&BoxedInt) < 0) return NULL;
    PyArray_InitArrFuncs(&ops);
    ops.getitem = boxed_get;
    ops.setitem = boxed_set;
    ops.copyswap = boxed_swap;
    ops.copyswapn = boxed_swapn;
    ops.compare = boxed_compare;
    ops.argmax = boxed_max;
    ops.nonzero = boxed_truth;
    ops.dotfunc = boxed_dot;
    ops.fill = boxed_fill;
    ops.scalarkind = boxed_kind;
    Py_SET_TYPE(&proto, &PyArrayDescr_Type);
    proto.typeobj = &BoxedInt;
    proto.kind = 'V';
    proto.type = 'r';
    proto.byteorder = '=';
    proto.flags = NPY_USE_GETITEM | NPY_USE_SETITEM | NPY_NEEDS_PYAPI;
    proto.elsize = sizeof(int);
    proto.alignment = sizeof(int);
    proto.f = &ops;
    int before = NPY_NUMUSERTYPES;
    int id = PyArray_RegisterDataType(&proto);
    if (id < 0) return NULL;
    if (id != NPY_USERDEF + before || !PyTypeNum_ISUSERDEF(id) || id != proto.type_num ||
        PyArray_RegisterDataType(&proto) != id || NPY_NUMUSERTYPES != before + 1) {
        PyErr_SetString(PyExc_AssertionError, "bad user type number");
        return NULL;
    }
    PyArray_Descr *dt = PyArray_DescrFromType(id);
    PyArray_Descr *base = PyArray_DescrFromType(NPY_INT);
    if (dt == NULL || base == NULL) return NULL;
    if (PyArray_RegisterCastFunc(base, id, ints_to_boxes) < 0 ||
        PyArray_RegisterCastFunc(dt, NPY_INT, boxes_to_ints) < 0 ||
        PyArray_RegisterCanCast(base, id, NPY_NOSCALAR) < 0 ||
        PyUFunc_RegisterLoopForType((PyUFuncObject *)negative, id, neg_boxes, NULL, NULL) < 0)
        return NULL;
    if (PyArray_ScalarKind(id, NULL) != NPY_FLOAT_SCALAR ||
        PyArray_CanCoerceScalar(id, NPY_INT, NPY_FLOAT_SCALAR) ||
        PyArray_RegisterCanCast(dt, NPY_INT, NPY_FLOAT_SCALAR) < 0 ||
        !PyArray_CanCoerceScalar(id, NPY_INT, NPY_FLOAT_SCALAR) ||
        PyArray_CanCoerceScalar(id, NPY_INT, NPY_COMPLEX_SCALAR)) {
        PyErr_SetString(PyExc_AssertionError, "incorrect user scalar cast classes");
        return NULL;
    }
    Py_DECREF(base);
    return (PyObject *)dt;
}

static PyArray_DTypeMeta *box_class;
static PyArray_Descr *box_descr;
static int bound_loops, freed_loops, promotions, resolutions, translated;

static NPY_CASTING resolve_box(struct PyArrayMethodObject_tag *method,
        PyArray_DTypeMeta *const types[], PyArray_Descr *const given[],
        PyArray_Descr **out, npy_intp *view_offset) {
    resolutions++;
    for (int i = 0; i < 2; i++) out[i] = (PyArray_Descr *)Py_NewRef(box_descr);
    return NPY_NO_CASTING;
}

static int box_positive(PyArrayMethod_Context *ctx, char *const p[],
        const npy_intp *n, const npy_intp *steps, NpyAuxData *aux) {
    if (ctx->method == NULL || NPY_DTYPE(ctx->descriptors[1]) != box_class) return -1;
    for (npy_intp i = 0; i < *n; i++) {
        *(int *)(p[1]+steps[1]*i) = *(int *)(p[0]+steps[0]*i) + 1;
    }
    return 0;
}

static int box_add(PyArrayMethod_Context *ctx, char *const p[],
        const npy_intp *n, const npy_intp *steps, NpyAuxData *aux) {
    if (aux == NULL) return -1;
    for (npy_intp i = 0; i < *n; i++) {
        *(int *)(p[2]+steps[2]*i) = *(int *)(p[0]+steps[0]*i) + *(int *)(p[1]+steps[1]*i);
    }
    return 0;
}
static void free_loop(NpyAuxData *aux) {
    freed_loops++;
    free(aux);
}
static int box_get_loop(PyArrayMethod_Context *ctx, int aligned, int move,
        const npy_intp *strides, PyArrayMethod_StridedLoop **out,
        NpyAuxData **aux, NPY_ARRAYMETHOD_FLAGS *flags) {
    *out = box_add;
    *aux = calloc(1, sizeof(NpyAuxData));
    if (!*aux) return -1;
    (*aux)->free = free_loop;
    *flags = NPY_METH_NO_FLOATINGPOINT_ERRORS;
    bound_loops++;
    return 0;
}

// A third-party getter supplies the public loop pointer and auxiliary data.
// A caller can recognize the loop, inspect the bits and use the same aux
// pointer that the capsule will eventually destroy.
int invoke_box_capsule(PyObject *capsule, PyObject *op) {
    CallInfo *info = loop_info(capsule);
    if (!info || !info->context || info->context->caller != op) return 1;
    if (info->needs_python || !info->context->method) return 2;
    int unary = ((PyUFuncObject *)op)->nin == 1;
    if (unary) {
        if (info->loop != box_positive || info->auxdata || info->no_fp_errors) return 3;
    } else {
        if (info->loop != box_add || !info->auxdata) return 4;
        if (info->auxdata->free != free_loop || bound_loops != freed_loops + 1) return 5;
        if (info->no_fp_errors != NPY_METH_NO_FLOATINGPOINT_ERRORS) return 6;
    }
    int a[] = {1, 3}, b[] = {-4, 5}, out[] = {0, 0};
    char *data[] = {(char *)a, (char *)(unary ? out : b), (char *)out};
    npy_intp n = 2, strides[] = {sizeof(int), sizeof(int), sizeof(int)};
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = info->loop(info->context, data, &n, strides, info->auxdata);
    Py_END_ALLOW_THREADS
    if (rc < 0 || out[0] != (unary ? 2 : -3) || out[1] != (unary ? 4 : 8)) return 7;
    return 0;
}

static int indexed_calls;
int box_indexed_calls(void) { return indexed_calls; }

static int box_add_at(PyArrayMethod_Context *ctx, char *const p[],
        const npy_intp *n, const npy_intp *steps, NpyAuxData *aux) {
    if (aux || !ctx->caller || !ctx->method || !p[2]) return -1;
    if (NPY_DTYPE(ctx->descriptors[1]) != box_class || steps[3] != 4) return -1;
    indexed_calls++;
    for (npy_intp i = 0; i < *n; i++) {
        npy_intp at = *(npy_intp *)(p[1] + i*steps[1]);
        if (at < 0) at += steps[3];
        if (at < 0 || at >= steps[3]) return -1;
        *(int *)(p[0] + at*steps[0]) += *(int *)(p[2] + i*steps[2]);
    }
    return 0;
}

static int box_initial(PyArrayMethod_Context *ctx, npy_bool empty, void *out) {
    if (!empty) return 0;
    *(int *)out = 42;
    return 1;
}
static int box_promote(PyObject *ufunc, PyArray_DTypeMeta *const ops[],
                       PyArray_DTypeMeta *const sig[], PyArray_DTypeMeta *out[]) {
    promotions++;
    for (int i = 0; i < 3; i++) out[i] = (PyArray_DTypeMeta *)Py_NewRef(box_class);
    return 0;
}
static int given_boxes(int nin, int nout, PyArray_DTypeMeta *const wrapped[],
        PyArray_Descr *const given[], PyArray_Descr *out[]) {
    translated++;
    for (int i = 0; i < nin+nout; i++)
        out[i] = given[i] ? PyArray_DescrFromType(NPY_INT) : NULL;
    return 0;
}
static int loop_boxes(int nin, int nout, PyArray_DTypeMeta *const wrapped[],
        PyArray_Descr *const given[], PyArray_Descr *original[], PyArray_Descr *out[]) {
    for (int i = 0; i < nin+nout; i++)
        out[i] = (PyArray_Descr *)Py_NewRef(box_descr);
    return 0;
}

int box_methods(PyArray_Descr *descr, PyObject *positive, PyObject *add, PyObject *subtract) {
    if (_import_array() < 0 || _import_umath() < 0) return -1;
    box_descr = (PyArray_Descr *)Py_NewRef(descr);
    box_class = NPY_DTYPE(descr);
    PyArray_DTypeMeta *boxes[] = {box_class, box_class, box_class};
    PyType_Slot slots[] = {
        {NPY_METH_resolve_descriptors, resolve_box},
        {NPY_METH_strided_loop, box_positive}, {0, NULL}
    };
    PyArrayMethod_Spec unary = {"box_positive", 1, 1, NPY_NO_CASTING, 0, boxes, slots};
    if (PyUFunc_AddLoopFromSpec(positive, &unary) < 0) return 1;
    PyType_Slot add_slots[] = {
        {NPY_METH_contiguous_indexed_loop, box_add_at},
        {NPY_METH_get_loop, box_get_loop}, {NPY_METH_get_reduction_initial, box_initial},
        {0, NULL}
    };
    PyArrayMethod_Spec binary = {"box_add", 2, 1, NPY_NO_CASTING, 0, boxes, add_slots};
    PyUFunc_LoopSlot bulk[] = {{"numpy:add", &binary}, {NULL, NULL}};
    if (PyUFunc_AddLoopsFromSpecs(bulk) < 0) return 2;
    PyArray_Descr *integer = PyArray_DescrFromType(NPY_INT);
    PyArray_DTypeMeta *base = NPY_DTYPE(integer);
    PyObject *capsule = PyCapsule_New(box_promote, "numpy._ufunc_promoter", NULL);
    PyObject *signature = PyTuple_Pack(3, box_class, base, Py_None);
    int rc = PyUFunc_AddPromoter(add, signature, capsule);
    Py_DECREF(signature);
    Py_DECREF(capsule);
    if (rc < 0) return 3;
    PyArray_DTypeMeta *ints[] = {base, base, base};
    rc = PyUFunc_AddWrappingLoop(subtract, boxes, ints, given_boxes, loop_boxes);
    Py_DECREF(integer);
    return rc;
}
int method_counts(void) {
    if (!resolutions || !promotions || !translated || !bound_loops) return 1;
    if (bound_loops != freed_loops) return 2;
    return 0;
}

// The bytes immediately after the public descriptor belong to the DType.
// No extension-private state can be stored there by the array library.
typedef struct {
    PyArray_Descr base;
    int shift;
} Shifted;

static PyObject *shift_new(PyTypeObject *type, PyObject *args, PyObject *kw) {
    int shift = 0;
    if (args != NULL && !PyArg_ParseTuple(args, "|i", &shift)) return NULL;
    Shifted *d = (Shifted *)PyArrayDescr_Type.tp_new(type, NULL, NULL);
    if (d == NULL) return NULL;
    d->base.elsize = sizeof(int);
    d->base.alignment = sizeof(int);
    d->base.kind = 'V';
    d->base.type = 'Q';
    d->shift = shift;
    return (PyObject *)d;
}

static PyObject *shift_repr(PyObject *d) {
    return PyUnicode_FromFormat("Shifted(%d)", ((Shifted *)d)->shift);
}

static PyArray_DTypeMeta Shift = {{{
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "consumer.Shifted",
    .tp_basicsize = sizeof(Shifted),
    .tp_new = shift_new, .tp_repr = shift_repr, .tp_str = shift_repr,
}}};
static PyArray_DTypeMeta Legacy = {{{
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "consumer.Legacy",
}}};
static PyTypeObject ShiftScalar = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "consumer.ShiftScalar", .tp_basicsize = sizeof(PyObject) + sizeof(int),
};
static PyTypeObject LegacyScalar = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "consumer.LegacyScalar", .tp_basicsize = sizeof(PyObject) + sizeof(int),
};

static int shift_of(PyArray_Descr *d) {
    return NPY_DTYPE(d) == &Shift ? ((Shifted *)d)->shift : 0;
}

typedef struct {
    NpyAuxData base;
    npy_intp stride;
    const PyArray_Descr *descr;
    int aligned;
} ShiftAux;
static int zero_allocations;

int live_zero_loops(void) { return zero_allocations; }

static void free_zero_loop(NpyAuxData *aux) {
    zero_allocations--;
    free(aux);
}

static int shift_fill_zero(void *ctx, const PyArray_Descr *d, char *data,
        npy_intp size, npy_intp stride, NpyAuxData *aux) {
    ShiftAux *info = (ShiftAux *)aux;
    if (ctx || !info || info->descr != d || info->stride != stride) {
        PyErr_SetString(PyExc_RuntimeError, "bad traversal context");
        return -1;
    }
    int zero = ((const Shifted *)d)->shift;
    if (zero == 10001) {
        PyErr_SetString(PyExc_ValueError, "failed while filling zeros");
        return -1;
    }
    for (npy_intp i = 0; i < size; i++) {
        if (info->aligned && (uintptr_t)(data + i*stride) % sizeof(int)) {
            PyErr_SetString(PyExc_RuntimeError, "bad traversal alignment");
            return -1;
        }
        memcpy(data + i*stride, &zero, sizeof(int));
    }
    return 0;
}

static int shift_zero_loop(void *ctx, const PyArray_Descr *d, int aligned,
        npy_intp stride, PyArrayMethod_TraverseLoop **loop, NpyAuxData **aux,
        NPY_ARRAYMETHOD_FLAGS *flags) {
    if (ctx || *loop || *aux) {
        PyErr_SetString(PyExc_RuntimeError, "expected null traversal arguments");
        return -1;
    }
    int shift = ((const Shifted *)d)->shift;
    if (shift == 0) return 0;
    if (shift == 10002) {
        PyErr_SetString(PyExc_ValueError, "failed to get zero loop");
        return -1;
    }
    ShiftAux *info = calloc(1, sizeof(ShiftAux));
    if (info == NULL) {
        PyErr_NoMemory();
        return -1;
    }
    zero_allocations++;
    info->base.free = free_zero_loop;
    info->stride = stride;
    info->aligned = aligned;
    info->descr = d;
    *loop = shift_fill_zero;
    *aux = &info->base;
    *flags = NPY_METH_REQUIRES_PYAPI;
    return 0;
}

static PyObject *shift_get(PyArray_Descr *d, char *p) {
    int x;
    memcpy(&x, p, sizeof x);
    return PyLong_FromLong(x - shift_of(d));
}
static int shift_set(PyArray_Descr *d, PyObject *o, char *p) {
    int x = (int)PyLong_AsLong(o);
    if (PyErr_Occurred()) return -1;
    x += shift_of(d);
    memcpy(p, &x, sizeof x);
    return 0;
}
static PyArray_Descr *shift_discover(PyArray_DTypeMeta *cls, PyObject *obj) {
    return (PyArray_Descr *)PyObject_CallFunction((PyObject *)cls, "i", 3);
}
static PyArray_Descr *shift_common(PyArray_Descr *a, PyArray_Descr *b) {
    return (PyArray_Descr *)Py_NewRef(shift_of(a) > shift_of(b) ? a : b);
}
static int finalized;
static PyArray_Descr *shift_finish(PyArray_Descr *d) {
    finalized++;
    return (PyArray_Descr *)Py_NewRef(d);
}
int shift_finalized(void) { return finalized; }
static int shift_const(PyArray_Descr *d, int id, void *ptr) {
    if (id >= (1<<16)) {
        npy_intp value = id - (1<<16) + 20;
        memcpy(ptr, &value, sizeof value);
    } else {
        int value = id + shift_of(d);
        memcpy(ptr, &value, sizeof value);
    }
    return 1;
}
static PyArray_Descr *shift_canonical(PyArray_Descr *a) {
    return (PyArray_Descr *)Py_NewRef(a);
}
static NPY_CASTING shift_resolve(struct PyArrayMethodObject_tag *method,
        PyArray_DTypeMeta *const types[], PyArray_Descr *const given[],
        PyArray_Descr **out, npy_intp *offset) {
    out[0] = (PyArray_Descr *)Py_NewRef(given[0]);
    if (given[1]) out[1] = (PyArray_Descr *)Py_NewRef(given[1]);
    else if (types[0] == types[1]) out[1] = (PyArray_Descr *)Py_NewRef(given[0]);
    else out[1] = PyArray_GetDefaultDescr(types[1]);
    if (!out[1]) { Py_DECREF(out[0]); return -1; }
    if (types[0] != types[1]) return NPY_SAFE_CASTING;
    if (shift_of(out[0]) != shift_of(out[1])) return NPY_EQUIV_CASTING;
    *offset = 0;
    return NPY_NO_CASTING;
}
static int shift_cast(PyArrayMethod_Context *ctx, char *const p[],
        const npy_intp *n, const npy_intp *steps, NpyAuxData *aux) {
    int change = shift_of(ctx->descriptors[1]) - shift_of(ctx->descriptors[0]);
    for (npy_intp i = 0; i < *n; i++) {
        int x;
        memcpy(&x, p[0] + i*steps[0], sizeof x);
        x += change;
        memcpy(p[1] + i*steps[1], &x, sizeof x);
    }
    return 0;
}

PyObject *register_shift(void) {
    if (_import_array() < 0) return NULL;
    PyType_Slot loops[] = {
        {NPY_METH_resolve_descriptors, shift_resolve},
        {NPY_METH_strided_loop, shift_cast},
        {NPY_METH_unaligned_strided_loop, shift_cast}, {0, NULL}
    };
    PyArray_DTypeMeta *within[] = {NULL, NULL}, *to[] = {NULL, &PyArray_IntDType};
    PyArray_DTypeMeta *from[] = {&PyArray_IntDType, NULL};
    PyArrayMethod_Spec copy = {"copy", 1, 1, NPY_EQUIV_CASTING, NPY_METH_SUPPORTS_UNALIGNED, within, loops};
    PyArrayMethod_Spec to_int = {"to_int", 1, 1, NPY_SAFE_CASTING, NPY_METH_SUPPORTS_UNALIGNED, to, loops};
    PyArrayMethod_Spec from_int = {"from_int", 1, 1, NPY_SAFE_CASTING, NPY_METH_SUPPORTS_UNALIGNED, from, loops};
    PyArrayMethod_Spec *casts[] = {&copy, &to_int, &from_int, NULL};
    PyType_Slot slots[] = {
        {NPY_DT_discover_descr_from_pyobject, shift_discover},
        {NPY_DT_common_instance, shift_common},
        {NPY_DT_ensure_canonical, shift_canonical},
        {NPY_DT_get_fill_zero_loop, shift_zero_loop},
        {NPY_DT_finalize_descr, shift_finish}, {NPY_DT_get_constant, shift_const},
        {NPY_DT_getitem, shift_get}, {NPY_DT_setitem, shift_set}, {0, NULL}
    };
    PyArrayDTypeMeta_Spec spec = {
        &ShiftScalar, NPY_DT_PARAMETRIC | NPY_DT_NUMERIC, casts, slots, NULL
    };
    ShiftScalar.tp_base = LegacyScalar.tp_base = &PyGenericArrType_Type;
    if (PyType_Ready(&ShiftScalar) < 0 || PyType_Ready(&LegacyScalar) < 0) return NULL;
    Py_SET_TYPE(&Shift, &PyArrayDTypeMeta_Type);
    ((PyTypeObject *)&Shift)->tp_base = &PyArrayDescr_Type;
    if (PyType_Ready((PyTypeObject *)&Shift) < 0 ||
        PyArrayInitDTypeMeta_FromSpec(&Shift, &spec) < 0) return NULL;
    static PyArray_DescrProto proto;
    static PyArray_ArrFuncs ops;
    PyArray_InitArrFuncs(&ops);
    ops.getitem = boxed_get; ops.setitem = boxed_set; ops.copyswap = boxed_swap;
    ops.compare = boxed_compare;
    Py_SET_TYPE(&proto, &PyArrayDescr_Type);
    proto.typeobj = &LegacyScalar;
    proto.kind = 'V'; proto.type = 'v'; proto.byteorder = '=';
    proto.flags = NPY_USE_GETITEM | NPY_USE_SETITEM | NPY_NEEDS_PYAPI;
    proto.elsize = proto.alignment = sizeof(int);
    proto.f = &ops;
    PyType_Slot legacy_slots[] = {
        {NPY_DT_legacy_descriptor_proto, &proto},
        {NPY_DT_getitem, shift_get}, {NPY_DT_setitem, shift_set}, {0, NULL}
    };
    spec.slots = legacy_slots;
    spec.flags = 0;
    spec.typeobj = &LegacyScalar;
    copy.casting = NPY_NO_CASTING;
    Py_SET_TYPE(&Legacy, &PyArrayDTypeMeta_Type);
    ((PyTypeObject *)&Legacy)->tp_base = &PyArrayDescr_Type;
    if (PyType_Ready((PyTypeObject *)&Legacy) < 0 ||
        PyArrayInitDTypeMeta_FromSpec(&Legacy, &spec) < 0) return NULL;
    if (Legacy.type_num < NPY_USERDEF || Legacy.type_num != proto.type_num ||
        Shift.type_num != -1 || Shift.scalar_type != &ShiftScalar) {
        PyErr_SetString(PyExc_AssertionError, "DType metadata");
        return NULL;
    }
    return PyTuple_Pack(2, &Shift, &Legacy);
}

// Read the very same extended scalars that the array loops just produced.
// This reaches beyond the first eight bytes on both supported Linux ABIs.
#include <float.h>
int long_storage(PyObject *real, PyObject *complex_value,
                 PyArrayObject *x, PyArrayObject *z) {
    if (_import_array() < 0) return -1;
    if (Py_TYPE(real) != &PyLongDoubleArrType_Type ||
        Py_TYPE(complex_value) != &PyCLongDoubleArrType_Type) return 1;
    if (Py_TYPE(real)->tp_basicsize != sizeof(PyLongDoubleScalarObject) ||
        Py_TYPE(complex_value)->tp_basicsize != sizeof(PyCLongDoubleScalarObject)) return 2;
    if (PyArray_ITEMSIZE(x) != sizeof(npy_longdouble) ||
        PyArray_ITEMSIZE(z) != sizeof(npy_clongdouble)) return 3;
    if (PyDataType_ALIGNMENT(PyArray_DESCR(x)) != _Alignof(npy_longdouble) ||
        PyDataType_ALIGNMENT(PyArray_DESCR(z)) != _Alignof(npy_clongdouble)) return 4;
    const long double expected = 1.0L + LDBL_EPSILON;
    if (PyArrayScalar_VAL(real, LongDouble) != expected) return 5;
    long double parts[2];
    memcpy(parts, &PyArrayScalar_VAL(complex_value, CLongDouble), sizeof parts);
    if (parts[0] != expected || parts[1] != -expected) return 6;
    if (*(long double *)PyArray_GETPTR1(x, 1) != expected) return 7;
    memcpy(parts, PyArray_GETPTR1(z, 1), sizeof parts);
    if (parts[0] != expected || parts[1] != -expected) return 8;
    PyObject *scalar = PyArray_GETITEM(x, PyArray_GETPTR1(x, 1));
    if (!scalar) return -1;
    long double from_api = 0;
    PyArray_ScalarAsCtype(scalar, &from_api);
    Py_DECREF(scalar);
    if (from_api != expected) return 9;
    return 0;
}

// Exercise each pointer on raw native storage. In particular, argsort
// receives an existing vector of indices, not an output buffer.
int direct_sort(PyArrayObject *a, PyArrayObject *indices, int kind) {
    if (_import_array() < 0) return -1;
    PyArray_ArrFuncs *f = PyDataType_GetArrFuncs(PyArray_DESCR(a));
    if (!f || !f->sort[kind] || !f->argsort[kind]) return 1;
    npy_intp n = PyArray_SIZE(a);
    if (f->argsort[kind](PyArray_DATA(a), PyArray_DATA(indices), n, NULL)) return 2;
    if (f->sort[kind](PyArray_DATA(a), n, NULL)) return 3;
    return 0;
}

// The legacy float16 comparator puts NaNs first. All six typed sorting
// functions put them last, including the two heapsort entry points.
int half_sort_hooks(PyArrayObject *a) {
    if (_import_array() < 0) return -1;
    PyArray_ArrFuncs *f = PyDataType_GetArrFuncs(PyArray_DESCR(a));
    npy_half sample[] = {0x7e41, 0x3c00, 0xc000, 0x0000, 0xfe01};
    if (!f || !f->compare || f->compare(sample, sample + 1, a) >= 0) return 1;
    for (int k = 0; k < NPY_NSORTS; k++) {
        npy_half values[5];
        memcpy(values, sample, sizeof(values));
        npy_intp order[] = {4, 3, 2, 1, 0};
        if (!f->argsort[k] || f->argsort[k](values, order, 5, a)) return 2;
        if (order[0] != 2 || order[1] != 3 || order[2] != 1) return 3;
        if (k == NPY_STABLESORT && (order[3] != 4 || order[4] != 0)) return 4;
        if (!f->sort[k] || f->sort[k](values, 5, a)) return 5;
        if (values[0] != 0xc000 || values[1] || values[2] != 0x3c00) return 6;
        if ((values[3] & 0x7fff) <= 0x7c00 || (values[4] & 0x7fff) <= 0x7c00) return 7;
        if (k == NPY_STABLESORT && (values[3] != sample[0] || values[4] != sample[4])) return 8;
    }
    return 0;
}

// Legacy consumers can obtain a table through a descriptor rather than a
// capsule slot. Use the pointers directly, including raw stack buffers.
int element_hooks(PyArrayObject *ints, PyArrayObject *text, PyArrayObject *objects) {
    if (_import_array() < 0) return -1;
    PyArray_Descr *d = PyArray_DESCR(ints);
    PyArray_ArrFuncs *f = PyDataType_GetArrFuncs(d);
    if (!f || !f->compare || !f->argmax || !f->argmin || !f->dotfunc ||
        !f->fill || !f->fillwithscalar || !f->fromstr || !f->scanfunc ||
        !f->cast[NPY_STRING]) return 1;
    int v[] = {4, 2, -12, 7, 0};
    npy_intp index;
    if (f->compare(v, v + 1, ints) <= 0 || f->compare(v, v, NULL)) return 2;
    if (f->argmax(v, 5, &index, NULL) || index != 3) return 3;
    if (f->argmin(v, 5, &index, ints) || index != 2) return 4;
    int result = 0;
    f->dotfunc(v, sizeof(int), v + 4, -(npy_intp)sizeof(int), &result, 5, ints);
    if (result != 172) return 5;
    int values[] = {7, 5, 0, 0, 0};
    if (f->fill(values, 5, ints) || values[2] != 3 || values[4] != -1) return 6;
    f->fillwithscalar(values, 5, v, ints);
    if (values[0] != 4 || values[4] != 4) return 7;
    for (int k = 0; k < NPY_NSORTS; k++) {
        int b[] = {3, 1, 3, 2};
        npy_intp order[] = {3, 2, 1, 0};
        if (!f->sort[k] || !f->argsort[k]) return 8;
        if (f->argsort[k](b, order, 4, ints) ||
            order[0] != 1 || order[1] != 3) return 9;
        if (k == NPY_STABLESORT && order[2] != 2) return 10;
        if (f->sort[k](b, 4, ints) || b[0] != 1 || b[1] != 2 || b[3] != 3) return 11;
    }
    char token[] = " -413%";
    char *end = NULL;
    if (f->fromstr(token, &result, &end, d) || result != -413 || end != token + 5) return 12;
    FILE *fp = tmpfile();
    if (!fp) return 13;
    fputs(" 37;", fp);
    rewind(fp);
    int read = f->scanfunc(fp, &result, NULL, d);
    int next = fgetc(fp);
    fclose(fp);
    if (read != 1 || result != 37 || next != ';') return 14;
    PyArray_ArrFuncs *s = PyDataType_GetArrFuncs(PyArray_DESCR(text));
    if (!s || !s->cast[NPY_INT]) return 15;
    f->cast[NPY_STRING](v, PyArray_DATA(text), 5, ints, text);
    if (PyErr_Occurred()) return -1;
    s->cast[NPY_INT](PyArray_DATA(text), values, 5, text, ints);
    if (PyErr_Occurred()) return -1;
    if (memcmp(values, v, sizeof(v))) return 16;
    PyArray_ArrFuncs *o = PyDataType_GetArrFuncs(PyArray_DESCR(objects));
    PyObject **p = PyArray_DATA(objects);
    Py_ssize_t count = Py_REFCNT(p[0]);
    o->copyswap(&p[1], &p[0], 0, objects);
    if (p[1] != p[0] || Py_REFCNT(p[0]) != count + 1) return 17;
    return 0;
}

/* A specialized resolver and the default C entry point must not be
 * interchanged. The generic linear search promotes bool to signed byte. */
int legacy_resolvers(PyUFuncObject *negative, PyArrayObject *truth,
                     PyUFuncObject *add, PyArrayObject *single,
                     PyArrayObject *weak) {
    if (_import_array() < 0 || _import_umath() < 0) return -1;
    PyArrayObject *ops[3] = {truth, NULL, NULL};
    PyArray_Descr *out[3] = {NULL, NULL, NULL};
    if (!negative->type_resolver || !add->type_resolver) return 1;
    if (negative->type_resolver(negative, NPY_SAME_KIND_CASTING, ops,
                                NULL, out) >= 0) return 2;
    if (!PyErr_ExceptionMatches(PyExc_TypeError)) return 3;
    PyErr_Clear();
    if (PyUFunc_DefaultTypeResolver(negative, NPY_SAME_KIND_CASTING, ops,
                                    NULL, out) < 0) return 4;
    int ok = out[0]->type_num == NPY_BYTE && out[1]->type_num == NPY_BYTE;
    Py_CLEAR(out[0]);
    Py_CLEAR(out[1]);
    if (!ok) return 5;
    ops[0] = single;
    ops[1] = weak;
    /* NPY_ARRAY_WAS_PYTHON_FLOAT in arrayobject.h */
    PyArray_ENABLEFLAGS(weak, 1 << 29);
    int status = add->type_resolver(add, NPY_SAME_KIND_CASTING, ops, NULL, out);
    PyArray_CLEARFLAGS(weak, 1 << 29);
    if (status < 0) return 6;
    for (int i = 0; i < 3; i++) {
        ok &= out[i]->type_num == NPY_FLOAT;
        Py_CLEAR(out[i]);
    }
    return ok ? 0 : 7;
}

/* VOID_compare receives the array whose fields describe the original
   bytes. Its callers do not repack records or swap individual fields. */
int compare_records(PyArrayObject *records) {
    if (_import_array() < 0) return -1;
    PyArray_ArrFuncs *ops = PyDataType_GetArrFuncs(PyArray_DESCR(records));
    if (!ops || !ops->compare) return 1;
    char *a = PyArray_GETPTR1(records, 0);
    char *b = PyArray_GETPTR1(records, 1);
    if (ops->compare(a, b, records) >= 0) return 2;
    if (ops->compare(b, a, records) <= 0) return 3;
    if (ops->compare(b, b, records) != 0) return 4;
    return 0;
}

#include "loop_checks.h"
#include "memory_checks.h"
#include "conversion_checks.h"
#include "array_calls.h"
