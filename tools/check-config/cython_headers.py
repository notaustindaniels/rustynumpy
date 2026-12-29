"""Check both Cython trees while retaining the raw declarations and native outputs."""
from pathlib import Path
import hashlib
import json
import numpy as np
import subprocess
import sys

from wheel_headers import check


def declarations(folder, root):
    pxd=root/"random/_bounded_integers.pxd"
    raw=pxd.read_bytes()
    code=[line for line in raw.splitlines() if line.strip()]
    print("Cython",root,len(raw),"bytes, CRCRLF count",raw.count(b"\r\r\n"),"non-empty lines",len(code))
    dest=report/f"{folder}.pxd"
    dest.write_bytes(raw)
    result={"sha256":hashlib.sha256(raw).hexdigest(),"declarations":hashlib.sha256(b"\n".join(code)).hexdigest()}
    return result


def evaluate(folder, root):
    work=report.parent/f"{folder}_cython"
    work.mkdir()
    (work/"consumer.pyx").write_text(
        "from numpy.random._bounded_integers cimport _gen_mask\n"
        "def masks(inputs):\n"
        "    return [_gen_mask(i) for i in inputs]\n")
    subprocess.run([sys.executable,"-I","-m","cython","-3","-M","-I",root.parent,"consumer.pyx"],cwd=work,check=True)
    depfile,=work.glob("*.dep")
    deps=depfile.read_text()
    print(deps)
    (report/f"{folder}.dep").write_text(deps)
    matches=[line.strip().removesuffix("\\").strip() for line in deps.splitlines() if "_bounded_integers.pxd" in line]
    found=matches[0].replace("\\ "," ")
    expected=(root/"random/_bounded_integers.pxd").resolve()
    assert len(matches)==1 and (work/found).resolve()==expected,(found,expected)
    (work/"setup.py").write_text(
        "from setuptools import Extension,setup\n"
        "setup(name='consumer',packages=[],ext_modules=[Extension('consumer',['consumer.c'],"
        f"include_dirs=[{str(root/'_core/include')!r}])])\n")
    subprocess.run([sys.executable,"setup.py","build_ext","--inplace"],cwd=work,check=True)
    inputs=sorted(set([0,1]+[(1<<i)+j for i in range(1,65) for j in (-1,0,1) if (1<<i)+j<1<<64]))
    outputs=json.loads(subprocess.check_output([sys.executable,"-B","-c",
          "import consumer,json;print(json.dumps(consumer.masks("+repr(inputs)+")))"],cwd=work))
    assert outputs==[(1<<max(1,i.bit_length()))-1 if i else 0 for i in inputs]
    print("Verified",folder,len(inputs),"bounded integer mask values")
    return list(zip(inputs,outputs))


if __name__=="__main__":
    report = Path(sys.argv[1]).resolve()
    report.mkdir(exist_ok=True,parents=True)
    left=Path(np.__file__).parent.resolve()
    right=Path(sys.argv[2]).resolve()/"numpy"
    files={k:declarations(k,v) for k,v in (("reference",left),("port",right))}
    print("Declaration hashes",files)
    assert files["reference"]["declarations"]==files["port"]["declarations"]
    for root in (left,right):
        print("Checking",root)
        check("numpy",str(root/"_core/include"))
    data=evaluate("reference",left)
    assert data==evaluate("port",right)
    (report/"verified.json").write_text(json.dumps(dict(declarations=files,outputs=data),indent=2))
