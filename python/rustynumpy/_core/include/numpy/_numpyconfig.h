#ifdef __linux__
#define NPY_HAVE_ENDIAN_H 1
#endif

#define NPY_SIZEOF_SHORT 2
#define NPY_SIZEOF_INT 4
#ifdef _WIN32
#define NPY_SIZEOF_LONG 4
#else
#define NPY_SIZEOF_LONG 8
#endif
#define NPY_SIZEOF_FLOAT 4
#define NPY_SIZEOF_COMPLEX_FLOAT 8
#define NPY_SIZEOF_DOUBLE 8
#define NPY_SIZEOF_COMPLEX_DOUBLE 16
#if !defined(_WIN32) && (defined(__x86_64__) || (defined(__aarch64__) && defined(__linux__)))
#define NPY_SIZEOF_LONGDOUBLE 16
#else
#define NPY_SIZEOF_LONGDOUBLE 8
#endif
#if !defined(_WIN32) && (defined(__x86_64__) || (defined(__aarch64__) && defined(__linux__)))
#define NPY_SIZEOF_COMPLEX_LONGDOUBLE 32
#else
#define NPY_SIZEOF_COMPLEX_LONGDOUBLE 16
#endif
#define NPY_SIZEOF_PY_INTPTR_T 8
#define NPY_SIZEOF_INTP 8
#define NPY_SIZEOF_UINTP 8
#ifdef _WIN32
#define NPY_SIZEOF_WCHAR_T 2
#else
#define NPY_SIZEOF_WCHAR_T 4
#endif
#ifdef _WIN32
#define NPY_SIZEOF_OFF_T 4
#else
#define NPY_SIZEOF_OFF_T 8
#endif
#define NPY_SIZEOF_PY_LONG_LONG 8
#define NPY_SIZEOF_LONGLONG 8

/*
 * Defined to 1 or 0. Note that Pyodide hardcodes NPY_NO_SMP (and other defines
 * in this header) for better cross-compilation, so don't rename them without a
 * good reason.
 */
#define NPY_NO_SMP 0

#ifdef _WIN32
#define NPY_VISIBILITY_HIDDEN
#else
#define NPY_VISIBILITY_HIDDEN __attribute__((visibility("hidden")))
#endif
#define NPY_ABI_VERSION 0x02000000
#define NPY_API_VERSION 0x00000016

#ifndef __STDC_FORMAT_MACROS
#define __STDC_FORMAT_MACROS 1
#endif
