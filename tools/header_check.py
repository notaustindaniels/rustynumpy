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
        "#define AS_STR(...) #__VA_ARGS__",
        "#define EXPR(...) AS_STR(__VA_ARGS__)",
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
    lines += ["  return obj;", "error:", "  Py_DECREF(obj);", "  return NULL;", "}", ""]
    return "\n".join(lines)


def compile_header(root, directory, src):
    directory.mkdir()
    (directory / "probe.c").write_text(src)
    (directory / "setup.py").write_text(
        "from setuptools import setup, Extension\n"
        "setup(name='header_probe',version='0.0',packages=[],ext_modules=["
        f"Extension('header_probe',sources=['probe.c'],include_dirs=[{str(root/'_core/include')!r}])])\n")
    subprocess.run([sys.executable,"setup.py","build_ext","--inplace"],cwd=directory,check=True)
    result = subprocess.check_output([
        sys.executable,"-B","-c",
        "import header_probe as h,json; print(json.dumps({n:v for n,v in vars(h).items() if n.startswith(('NPY_', 'size_'))}))",
    ], cwd=directory)
    return json.loads(result)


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
a = compile_header(reference,report.parent/"reference_probe",src)
b = compile_header(port,report.parent/"port_probe",src)
def diff(a,b):
    return {k:(a.get(k),b.get(k)) for k in sorted(a.keys()|b.keys()) if a.get(k)!=b.get(k)}

def hashes(tree):
    return {k:hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for k,p in tree.items()}

changed = diff(hashes(left),hashes(right))
values = diff(a,b)
print("Native platform",sysconfig.get_platform())
print("Header and declaration counts",len(left),len(right),"values",len(a),len(b))
print("Header file differences",sorted(changed))
print("Native constants with the NumPy wheel",a)
print("Native differences",values)
data = dict(system=sysconfig.get_platform(), reference=a, port=b, files={"reference":hashes(left),"port":hashes(right)},
            changed=changed, native_changes=values)
(report/"definitions.json").write_text(json.dumps(data,indent=2,sort_keys=True))
(report/"caller.c").write_text(src)
assert {k for k in changed if k not in (config,"_core/include/include/aligned_malloc.h")}==set()
assert left.keys() <= right.keys()
assert a==b
print("Verified every effective configuration macro and native C size")
