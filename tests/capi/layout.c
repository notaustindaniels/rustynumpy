// A consumer compiled with the reference wheel's headers. No NumPy library
// is linked, and no Rust implementation detail appears here.
#define NPY_TARGET_VERSION NPY_2_5_API_VERSION
#define NPY_NO_DEPRECATED_API NPY_2_0_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <numpy/ufuncobject.h>
#include <stddef.h>
#include <string.h>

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
