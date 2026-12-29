"""Compare public header trees, Cython declarations and effective C layout."""
import hashlib
import json
import re
import subprocess
import sys
import sysconfig
from pathlib import Path

import numpy as np


def files(root):
    paths = [
        *root.glob("_core/include/**/*.h"),
        *root.glob("*.pxd"),
        *root.glob("random/*.pxd"),
        *root.glob("f2py/src/fortranobject.[ch]"),
    ]
    return {p.relative_to(root).as_posix():p for p in paths}


def source(macros):
    lines = [
        "#define NPY_NO_DEPRECATED_API NPY_2_0_API_VERSION",
        "#define NPY_TARGET_VERSION NPY_2_5_API_VERSION",
        "#include <Python.h>",
        "#include <numpy/arrayobject.h>",
        "#include <numpy/ufuncobject.h>",
        "#include <stddef.h>",
        "#define AS_STR(x) #x",
        "#define EXPR(x) AS_STR(value x)",
        'static struct PyModuleDef settings = {PyModuleDef_HEAD_INIT, "header_probe", NULL, -1, NULL};',
        "PyMODINIT_FUNC PyInit_header_probe(void) {",
        "  PyObject *obj = PyModule_Create(&settings);",
        "  if (obj == NULL) return NULL;",
    ]
    for name in sorted(macros):
        lines += [
            "#ifdef "+name,
            f'  if (PyModule_AddStringConstant(obj, "{name}", EXPR({name})) < 0) goto error;',
            "#endif",
        ]
    for name in ("PyArray_DescrProto","PyArray_Descr","PyArray_Dims","PyArrayObject_fields",
                 "PyArrayIterObject","PyArrayMultiIterObject","PyUFuncObject",
                 "npy_longdouble","npy_clongdouble","npy_intp","npy_uintp","npy_datetime",
                 "npy_cfloat","npy_cdouble","npy_bool","npy_long","wchar_t"):
        lines.append(f'  if (PyModule_AddIntConstant(obj,"size_{name}",(int)sizeof({name}))<0) goto error;')
    members = {
        "PyArrayObject_fields":"data nd dimensions strides base descr flags weakreflist mem_handler",
        "PyArray_Descr":"typeobj kind type byteorder type_num flags elsize alignment metadata hash",
        "PyArrayIterObject":"nd_m1 index size coordinates dims_m1 strides backstrides factors ao dataptr contiguous bounds limits limits_sizes translate",
        "PyArrayMultiIterObject":"numiter size index nd dimensions iters",
        "PyUFuncObject":"nin nout nargs identity functions data ntypes name types doc ptr obj userloops core_enabled core_num_dim_ix core_num_dims core_dim_ixs core_offsets core_signature type_resolver dict vectorcall op_flags iter_flags core_dim_sizes core_dim_flags identity_value process_core_dims_func",
    }
    for name, fields in members.items():
        for field in fields.split():
            lines.append(f'  if (PyModule_AddIntConstant(obj, "offset_{name}_{field}",(int)offsetof({name},{field}))<0) goto error;')
    lines += ["  return obj;", "error:", "  Py_DECREF(obj);", "  return NULL;", "}", ""]
    return "\n".join(lines)


def compile_header(root, directory, src, lang):
    directory.mkdir()
    filename = "probe."+lang
    (directory / filename).write_text(src)
    (directory / "setup.py").write_text(
        "from setuptools import setup, Extension\n"
        "setup(name='header_probe',version='0.0',packages=[],ext_modules=["
        f"Extension('header_probe',sources=[{filename!r}],include_dirs=[{str(root/'_core/include')!r}])])\n")
    subprocess.run([sys.executable,"setup.py","build_ext","--inplace"],cwd=directory,check=True)
    result = subprocess.check_output([
        sys.executable,"-B","-c",
        "import header_probe as h,json; print(json.dumps({n:v for n,v in vars(h).items() if n.startswith(('NPY_', 'size_', 'offset_'))}))",
    ], cwd=directory)
    values = json.loads(result)
    return {k:v.removeprefix("value").strip() if isinstance(v,str) else v for k,v in values.items()}


reference = Path(np.__file__).resolve().parent
assert np.__version__=="2.5.3" and not hasattr(np,"__rustynumpy_version__")
assert Path(np.get_include()).resolve()==reference/"_core/include"
port = Path(sys.argv[1]).resolve()/"numpy"
report = Path(sys.argv[2]).resolve()
report.mkdir(parents=True)
left, right = files(reference), files(port)
config = "_core/include/numpy/_numpyconfig.h"
symbols = set(("NPY_VERSION","NPY_FEATURE_VERSION","NPY_BYTE_ORDER"))
for tree in (left,right):
    symbols.update(re.findall(r"^#\s*define\s+(NPY_\w+)",tree[config].read_text(),re.M))
assert len(symbols)>=24
src = source(symbols)
(report/"caller.c").write_text(src)
print("Original configuration",left[config].read_text())
print("Header under test",right[config].read_text())
print("Native platform",sysconfig.get_platform(),sys.version)
print("Header and declaration counts",len(left),len(right))
def diff(a,b):
    return {k:(a.get(k),b.get(k)) for k in sorted(a.keys()|b.keys()) if a.get(k)!=b.get(k)}

def hashes(tree):
    return {k:hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for k,p in tree.items()}

changed = diff(hashes(left),hashes(right))
print("Header file differences",sorted(changed))
import difflib
for path in sorted(changed):
    if path in left and path in right and path!=config:
        l, r = left[path].read_bytes(),right[path].read_bytes()
        print("Different file",path,len(l),len(r),repr(l[:120]),repr(r[:120]))
        delta = list(difflib.unified_diff(l.decode().splitlines(),r.decode().splitlines()))
        print("Diff lines",len(delta))
        print("\n".join(delta[:32]))
data = dict(system=sysconfig.get_platform(),files={"reference":hashes(left),"port":hashes(right)},changed=changed)
checks = []
for lang in ("c","cpp"):
    a=compile_header(reference,report.parent/("reference_"+lang),src,lang)
    b=compile_header(port,report.parent/("port_"+lang),src,lang)
    values=diff(a,b)
    print("Native constants with the NumPy wheel",lang,a)
    print("Native differences",lang,values)
    print("Native client",lang, len(a),len(b), "struct bytes",a["size_PyArrayMultiIterObject"],"runtime bytes",np.broadcast.__basicsize__)
    data[lang] = dict(reference=a,port=b,changes=values)
    (report/"definitions.json").write_text(json.dumps(data,indent=2,sort_keys=True))
    assert a["size_PyArrayIterObject"]==np.flatiter.__basicsize__
    assert a["size_PyUFuncObject"]==np.ufunc.__basicsize__
    assert a["offset_PyArrayMultiIterObject_iters"]+64*np.dtype("p").itemsize==np.broadcast.__basicsize__
    assert len(a)>100
    checks.append(a==b)
assert {k for k in changed if k not in (config,"_core/include/include/aligned_malloc.h")}==set()
assert left.keys()<=right.keys()
assert all(checks)
print("Verified every effective configuration macro, native structure size and field offset with C and C++")
