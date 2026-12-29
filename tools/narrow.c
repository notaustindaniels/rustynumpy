// Consume every 8-bit npy_bool result in wider C arithmetic.
#define NPY_TARGET_VERSION NPY_2_5_API_VERSION
#define NPY_NO_DEPRECATED_API NPY_2_0_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>

_Static_assert(_Generic((npy_bool)0, unsigned char:1, default:0), "expected unsigned char");
npy_bool sample_byte(unsigned int x) { return (npy_bool)x; }

int cast_results(PyArrayObject *a, PyArray_Descr *to, unsigned int *out) {
    if (_import_array() < 0) return -1;
    PyArray_Descr *from = PyArray_DESCR(a);
    *out++ = PyArray_CanCastTo(from, to);
    *out++ = PyArray_CanCastScalar(from->typeobj, to->typeobj);
    *out++ = PyArray_EquivTypes(from, to);
    *out++ = PyArray_EquivTypenums(from->type_num, to->type_num);
    for (int casting = 0; casting <= 4; casting++) {
        *out++ = PyArray_CanCastArrayTo(a, to, (NPY_CASTING)casting);
        *out++ = PyArray_CanCastTypeTo(from, to, (NPY_CASTING)casting);
    }
    return 14;
}

int iteration_results(PyArrayObject *a, PyArrayObject *row, unsigned int *out) {
    if (_import_array() < 0) return -1;
    unsigned int *start = out;
    npy_intp dims[] = {2, 3}, strides[] = {24, -8};
    *out++ = PyArray_CheckStrides(8, 2, 48, 16, dims, strides);
    *out++ = PyArray_CheckStrides(8, 2, 48, 0, dims, strides);
    const npy_uint32 modes[] = {0, NPY_ITER_C_INDEX, NPY_ITER_MULTI_INDEX, NPY_ITER_EXTERNAL_LOOP,
        NPY_ITER_BUFFERED, NPY_ITER_BUFFERED | NPY_ITER_DELAY_BUFALLOC,
        NPY_ITER_BUFFERED | NPY_ITER_EXTERNAL_LOOP | NPY_ITER_GROWINNER};
    for (int j=0; j<7; j++) {
        NpyIter *it = NpyIter_New(a, NPY_ITER_READONLY | NPY_ITER_REFS_OK | modes[j],
                                 NPY_CORDER, NPY_NO_CASTING, NULL);
        if (it == NULL) return -1;
        *out++ = NpyIter_HasDelayedBufAlloc(it);
        *out++ = NpyIter_HasExternalLoop(it);
        *out++ = NpyIter_HasMultiIndex(it);
        *out++ = NpyIter_HasIndex(it);
        *out++ = NpyIter_IsBuffered(it);
        *out++ = NpyIter_IsGrowInner(it);
        *out++ = NpyIter_IterationNeedsAPI(it);
        *out++ = NpyIter_RequiresBuffering(it);
        if (!NpyIter_Deallocate(it)) return -2;
    }
    PyArrayObject *arrays[] = {a, row};
    npy_uint32 flags[] = {NPY_ITER_READONLY, NPY_ITER_READWRITE};
    NpyIter *it = NpyIter_MultiNew(2, arrays, NPY_ITER_REDUCE_OK | NPY_ITER_EXTERNAL_LOOP | NPY_ITER_REFS_OK,
                                   NPY_CORDER, NPY_NO_CASTING, flags, NULL);
    if (!it) return -3;
    NpyIter_IterNextFunc *next = NpyIter_GetIterNext(it, NULL);
    if (!next) return -4;
    *out++ = NpyIter_IsFirstVisit(it, 1);
    if (!next(it)) return -5;
    *out++ = NpyIter_IsFirstVisit(it, 1);
    if (!NpyIter_Deallocate(it)) return -6;
    return (int)(out-start);
}
