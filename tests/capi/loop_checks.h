// Included by layout.c after the two API tables have been declared.
// Use actual C callbacks, including native long double and raw half bits.
#include <fenv.h>

static float twice_f(float x) { return 2 * x; }
static double twice_d(double x) { return 2 * x; }
static long double twice_g(long double x) { return 2 * x; }
static float add_f(float x, float y) { return x + y; }
static double add_d(double x, double y) { return x + y; }
static long double add_g(long double x, long double y) { return x + y; }
static npy_half neg_e(npy_half x) { return x ^ 0x8000; }
static npy_half sign_e(npy_half x, npy_half y) { return x | (y & 0x8000); }

#define DEFINE_COMPLEX_CALLBACKS(T, suffix)                                  \
    static void swap_##suffix(T *a, T *out) {                               \
        out[0] = a[1]; out[1] = a[0];                                       \
    }                                                                        \
    static void plus_##suffix(T *a, T *b, T *out) {                         \
        out[0] = a[0] + b[0]; out[1] = a[1] + b[1];                        \
    }
DEFINE_COMPLEX_CALLBACKS(float, f)
DEFINE_COMPLEX_CALLBACKS(double, d)
DEFINE_COMPLEX_CALLBACKS(long double, g)
#undef DEFINE_COMPLEX_CALLBACKS

int numeric_callbacks(void) {
    if (_import_array() < 0 || _import_umath() < 0) return -1;
    npy_intp n = 2;
    // Traverse A in reverse and broadcast B, checking both output lanes.
#define CHECK_REAL(T, unary, binary, scale, add) do {                       \
        T a[] = {1, 3}, b = 4, dst[] = {0, 0};                             \
        char *args[] = {(char *)(a + 1), (char *)dst, (char *)dst};          \
        npy_intp s[] = {-(npy_intp)sizeof(T), sizeof(T), sizeof(T)};          \
        unary(args, &n, s, (void *)scale);                                   \
        if (dst[0] != 6 || dst[1] != 2) return __LINE__;                     \
        args[1] = (char *)&b; s[1] = 0;                                     \
        binary(args, &n, s, (void *)add);                                    \
        if (dst[0] != 7 || dst[1] != 5) return __LINE__;                     \
    } while (0)
    CHECK_REAL(float, PyUFunc_f_f, PyUFunc_ff_f, twice_f, add_f);
    CHECK_REAL(float, PyUFunc_f_f_As_d_d, PyUFunc_ff_f_As_dd_d, twice_d, add_d);
    CHECK_REAL(double, PyUFunc_d_d, PyUFunc_dd_d, twice_d, add_d);
    CHECK_REAL(long double, PyUFunc_g_g, PyUFunc_gg_g, twice_g, add_g);
#undef CHECK_REAL

#define CHECK_PAIR(T, unary, binary, swap, add) do {                         \
        T a[] = {1, 2, 3, 4}, b[] = {5, 6}, dst[4] = {0};                  \
        char *args[] = {(char *)a, (char *)dst, (char *)dst};                \
        npy_intp s[] = {2*sizeof(T), 2*sizeof(T), 2*sizeof(T)};              \
        unary(args, &n, s, (void *)swap);                                    \
        if (dst[0] != 2 || dst[1] != 1 || dst[2] != 4 || dst[3] != 3)        \
            return __LINE__;                                                 \
        args[1] = (char *)b; s[1] = 0;                                      \
        binary(args, &n, s, (void *)add);                                    \
        if (dst[0] != 6 || dst[1] != 8 || dst[2] != 8 || dst[3] != 10)       \
            return __LINE__;                                                 \
    } while (0)
    CHECK_PAIR(float, PyUFunc_F_F, PyUFunc_FF_F, swap_f, plus_f);
    CHECK_PAIR(float, PyUFunc_F_F_As_D_D, PyUFunc_FF_F_As_DD_D, swap_d, plus_d);
    CHECK_PAIR(double, PyUFunc_D_D, PyUFunc_DD_D, swap_d, plus_d);
    CHECK_PAIR(long double, PyUFunc_G_G, PyUFunc_GG_G, swap_g, plus_g);
#undef CHECK_PAIR

    npy_half a[] = {0x3c00, 0x4000}, b = 0xbc00, dst[2] = {0};
    char *unary[] = {(char *)a, (char *)dst};
    char *binary[] = {(char *)a, (char *)&b, (char *)dst};
    npy_intp us[] = {2, 2}, bs[] = {2, 0, 2};
    PyUFunc_e_e(unary, &n, us, (void *)neg_e);
    if (dst[0] != 0xbc00 || dst[1] != 0xc000) return __LINE__;
    PyUFunc_e_e_As_f_f(unary, &n, us, (void *)twice_f);
    if (dst[0] != 0x4000 || dst[1] != 0x4400) return __LINE__;
    PyUFunc_ee_e(binary, &n, bs, (void *)sign_e);
    if (dst[0] != 0xbc00 || dst[1] != 0xc000) return __LINE__;
    PyUFunc_ee_e_As_ff_f(binary, &n, bs, (void *)add_f);
    if (dst[0] != 0 || dst[1] != 0x3c00) return __LINE__;
    PyUFunc_ee_e_As_dd_d(binary, &n, bs, (void *)add_d);
    if (dst[0] != 0 || dst[1] != 0x3c00) return __LINE__;
    return 0;
}

int object_callbacks(PyObject *x, PyObject *y, PyObject *divmod) {
    if (_import_array() < 0 || _import_umath() < 0) return -1;
    PyObject *a = Py_NewRef(x), *b = NULL;
    char *one[] = {(char *)&x, (char *)&a};
    char *two[] = {(char *)&x, (char *)&y, (char *)&a, (char *)&b};
    npy_intp n = 1, s[4] = {0};
    int error = 0;
    PyUFunc_O_O(one, &n, s, (void *)PyNumber_Negative);
    if (!a || PyLong_AsLong(a) != -23) { error = 1; goto done; }
    PyUFunc_O_O_method(one, &n, s, "bit_length");
    if (!a || PyLong_AsLong(a) != 5) { error = 2; goto done; }
    PyUFunc_OO_O_method(two, &n, s, "__sub__");
    if (!a || PyLong_AsLong(a) != 18) { error = 3; goto done; }
    PyUFunc_PyFuncData data = {2, 2, divmod};
    PyUFunc_On_Om(two, &n, s, &data);
    if (!a || !b || PyLong_AsLong(a) != 4 || PyLong_AsLong(b) != 3) error = 4;
done:
    Py_XDECREF(a);
    Py_XDECREF(b);
    return error;
}

int fp_errors(void) {
    if (_import_umath() < 0) return -1;
    PyUFunc_clearfperr();
    if (feraiseexcept(FE_INVALID | FE_OVERFLOW)) return 1;
    int flags = PyUFunc_getfperr();
    if (flags != (NPY_FPE_INVALID | NPY_FPE_OVERFLOW)) return 2;
    if (PyUFunc_getfperr()) return 3;
    if (feraiseexcept(FE_DIVBYZERO)) return 4;
    PyUFunc_clearfperr();
    if (PyUFunc_getfperr()) return 5;
    return PyUFunc_GiveFloatingpointErrors("probe", NPY_FPE_INVALID);
}

static void sum_core(char **args, npy_intp const *dims,
                     npy_intp const *steps, void *data) {
    for (npy_intp i = 0; i < dims[0]; ++i) {
        double result = 0.0;
        for (npy_intp j = 0; j < dims[1]; ++j) {
            double x;
            memcpy(&x, args[0] + i*steps[0] + j*steps[2], sizeof x);
            result += x;
        }
        memcpy(args[1] + i*steps[1], &result, sizeof result);
    }
}

static void shifted_sum(char **args, npy_intp const *dims,
                        npy_intp const *steps, void *data) {
    for (npy_intp i = 0; i < dims[0]; ++i) {
        double x, y;
        memcpy(&x, args[0] + i*steps[0], sizeof x);
        memcpy(&y, args[1] + i*steps[1], sizeof y);
        double result = x + y - *(double *)data;
        memcpy(args[2] + i*steps[2], &result, sizeof result);
    }
}

static void field_plus_one(char **args, npy_intp const *dims,
                           npy_intp const *steps, void *data) {
    for (npy_intp i = 0; i < dims[0]; ++i) {
        npy_uint32 x;
        memcpy(&x, args[0] + i*steps[0], sizeof x);
        ++x;
        memcpy(args[1] + i*steps[1], &x, sizeof x);
    }
}

PyObject *custom_ufuncs(PyArray_Descr *record, PyObject *identity) {
    if (_import_array() < 0 || _import_umath() < 0) return NULL;
    static PyUFuncGenericFunction sum_loop[] = {sum_core}, shifted[] = {shifted_sum};
    static double offset = 7;
    static void *empty[] = {NULL}, *data[] = {&offset};
    static const char codes[] = {NPY_DOUBLE, NPY_DOUBLE, NPY_DOUBLE};
    PyObject *g = PyUFunc_FromFuncAndDataAndSignature(
        sum_loop, empty, codes, 1, 1, 1, PyUFunc_None,
        "sum_core", "Sum one core dimension.", 0, "(n)->()");
    if (!g) return NULL;
    PyObject *f = PyUFunc_FromFuncAndDataAndSignatureAndIdentity(
        shifted, data, codes, 1, 2, 1, PyUFunc_IdentityValue,
        "shifted_sum", "Add with a nonzero identity.", 0, NULL, identity);
    PyObject *inc = NULL, *result = NULL;
    if (!f) goto done;
    if (((PyUFuncObject *)f)->identity_value != identity) {
        PyErr_SetString(PyExc_AssertionError, "wrong identity field");
        goto done;
    }
    inc = PyUFunc_FromFuncAndData(NULL, NULL, NULL, 0, 1, 1,
        PyUFunc_None, "field_plus_one", "Increment a structured uint32.", 0);
    if (!inc) goto done;
    PyArray_Descr *descrs[] = {record, record};
    if (PyUFunc_RegisterLoopForDescr((PyUFuncObject *)inc, record,
                                    field_plus_one, descrs, NULL) < 0) goto done;
    result = PyTuple_Pack(3, g, f, inc);
done:
    Py_DECREF(g);
    Py_XDECREF(f);
    Py_XDECREF(inc);
    return result;
}

int validate_loops(PyUFuncObject *add, PyArrayObject *a, PyArrayObject *b) {
    if (_import_array() < 0 || _import_umath() < 0) return -1;
    if (Py_TYPE((PyObject *)add) != &PyUFunc_Type) return 5;
    // Non-limited headers inline the field accessor. Exercise the function
    // exported for limited ABI users and compare its offset to that layout.
    typedef PyUFuncObject_fields *(*get_fields)(const PyUFuncObject *);
    if ((void *)((get_fields)PyUFunc_API[48])(add) != (void *)&add->nin)
        return 1;
    PyArrayObject *arrays[] = {a, a, b};
    PyArray_Descr *dtype = PyArray_DESCR(b);
    PyArray_Descr *dtypes[] = {dtype, dtype, dtype};
    if (PyUFunc_ValidateCasting(add, NPY_SAFE_CASTING, arrays, dtypes) != 0)
        return 2;
    if (PyUFunc_ValidateCasting(add, NPY_NO_CASTING, arrays, dtypes) != -1)
        return 3;
    if (!PyErr_ExceptionMatches(PyExc_TypeError)) return 4;
    PyErr_Clear();
    return 0;
}
