"""Build native callers from the installed rustynumpy wheel with no NumPy.

The CPython extension imports both capsules, consumes an actual bitgenerator
and links both archives. The Cython extension uses the shipped declarations.
The Unix hosts also run the installed Fortran wrapper generator.
"""
from importlib.util import find_spec
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys

import rustynumpy as np

C = r"""
#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <numpy/ufuncobject.h>
#include <numpy/halffloat.h>
#include <numpy/random/distributions.h>

static PyObject *copy_array(PyObject *self, PyObject *arg) {
    PyArrayObject *a = (PyArrayObject *)PyArray_FROM_OTF(
        arg, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);
    if (a == NULL) return NULL;
    PyArrayObject *b = (PyArrayObject *)PyArray_NewCopy(a, NPY_CORDER);
    Py_DECREF(a);
    if (b == NULL) return NULL;
    double *p = PyArray_DATA(b);
    for (npy_intp i=0; i<PyArray_SIZE(b); i++) {
        p[i] = npy_half_to_double(npy_double_to_half(2*p[i]+1));
    }
    return (PyObject *)b;
}

static PyObject *draw(PyObject *self, PyObject *capsule) {
    bitgen_t *bitgen = PyCapsule_GetPointer(capsule, "BitGenerator");
    if (!bitgen) return NULL;
    return PyFloat_FromDouble(random_standard_uniform(bitgen));
}

static PyMethodDef methods[] = {
    {"copy_array",copy_array,METH_O,NULL},{"draw",draw,METH_O,NULL},{NULL}
};
static struct PyModuleDef m = {PyModuleDef_HEAD_INIT,"sample_c",NULL,-1,methods};

PyMODINIT_FUNC PyInit_sample_c(void) {
    import_array();
    import_umath();
    return PyModule_Create(&m);
}
"""

CYTHON = """
from libc.stdint cimport uint64_t
cimport rustynumpy as cnp
from rustynumpy.random cimport BitGenerator, SeedSequence
cnp.import_array()

def total(cnp.ndarray[cnp.float64_t,ndim=2] a):
    cdef Py_ssize_t i, j
    cdef double value = 0
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            value += a[i,j]
    return value

def raw(BitGenerator g, SeedSequence seq):
    cdef uint64_t x
    with g.lock, nogil:
        x = g._bitgen.next_raw(g._bitgen.state)
    return x, seq.entropy, seq.pool_size
"""

SETUP = """
from pathlib import Path
from setuptools import Extension,setup
from Cython.Build import cythonize
import sys
import rustynumpy as np
base = Path(np.__file__).parent
inc = [np.get_include()]
folders = [str(base/x/"lib") for x in ["random","_core"]]
libs = ["npyrandom","npymath"] + ([] if sys.platform=="win32" else ["m"])
modules = [
    Extension("sample_c",["sample_c.c"],include_dirs=inc,library_dirs=folders,libraries=libs),
    Extension("sample_cy",["sample_cy.pyx"],include_dirs=inc),
]
setup(name="standalone_probe",ext_modules=cythonize(modules, language_level=3))
"""

FORTRAN = """
subroutine affine(x,y,n)
    implicit none
    integer, intent(in) :: n
    real(8), intent(in) :: x(n)
    real(8), intent(out) :: y(n)
    y = 2*x+1
end subroutine affine
"""


def main():
    assert sys.flags.isolated and find_spec("numpy") is None
    assert Path(np.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    path = Path(np.get_include())
    for filename in ["arrayobject.h","ufuncobject.h","__multiarray_api.h",
                     "__ufunc_api.h","random/distributions.h"]:
        assert (path / "numpy" / filename).is_file(), filename
    print("Using installed headers",path)
    flags = subprocess.check_output(["rustynumpy-config","--cflags"],text=True).strip()
    assert flags.startswith("-I") and Path(flags[2:]).samefile(path), flags
    for dest,src in [("sample_c.c",C),("sample_cy.pyx",CYTHON),("setup.py",SETUP)]:
        Path(dest).write_text(src)
    subprocess.run([sys.executable,"-I","setup.py","build_ext","--inplace"], check=True)
    sys.path.insert(0,str(Path.cwd()))
    import sample_c
    import sample_cy
    data = np.arange(28,dtype="d").reshape(4,7)[::-1,::-2]
    out = sample_c.copy_array(data)
    assert type(out) is np.ndarray and out.flags.c_contiguous and out.base is None
    assert out.tolist()==[[2*x+1 for x in row] for row in data.tolist()]
    assert sample_cy.total(data) == sum(map(sum,data.tolist()))
    checks = 0
    for bitgen in ("PCG64","PCG64DXSM","MT19937","SFC64","Philox"):
        cls = getattr(np.random,bitgen)
        seed = np.random.SeedSequence(917)
        left,right = cls(seed),cls(917)
        other = np.random.Generator(right)
        for i in range(256):
            with left.lock:
                assert sample_c.draw(left.capsule)==other.random()
            assert sample_cy.raw(left,seed)==(right.random_raw(),917,4)
            checks += 2
    print("Native C and Cython callers matched", checks, "draws on five bit generators")
    record = dict(runtime=np.__version__, cpython=sys.version.split()[0],draws=checks,
                  array=out.tolist(),include=str(path),tool="rustynumpy-config")
    if os.name != "nt":
        compilers = ["gfortran"] + [f"gfortran-{v}" for v in range(18,11,-1)]
        fc = next((shutil.which(v) for v in compilers if shutil.which(v)),None)
        assert fc, "runner lacks a Fortran compiler"
        print("Fortran compiler",fc)
        Path("affine.f90").write_text(FORTRAN)
        subprocess.run(["rustynumpy-f2py","-c","-m","sample_f","affine.f90",
                        "--backend","meson"],env=os.environ | {"FC":fc},check=True)
        import sample_f
        for row,correct in zip(data,out.tolist(),strict=True):
            a = sample_f.affine(row)
            assert type(a) is np.ndarray and a.tolist()==correct
        print("Compiled f2py extension matched the C extension on a strided input")
        record["fortran"]=fc
    assert "numpy" not in sys.modules and find_spec("numpy") is None
    Path("native.json").write_text(json.dumps(record,indent=2))
    print("Finished without an upstream NumPy installation")


if __name__=="__main__":
    main()
