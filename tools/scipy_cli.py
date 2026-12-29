"""Check the complete installed SciPy wheel using just the pytest CLI.

Two fresh NumPy installations bracket a fresh installation of the port.
Keep the full logs and JUnit XML, including all unexpected passes.
"""

from collections import Counter
from itertools import combinations
from pathlib import Path
import csv
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

CHECK = """
from hashlib import sha256
from importlib import metadata
import json
import sys
import numpy as np
import scipy
from pathlib import Path
def digest(file):
    return sha256(file.read_bytes()).hexdigest()
assert sys.version_info[:3] == (3,13,18) and sys.flags.isolated
assert not any(p.endswith("/code") for p in sys.path)
assert np.__version__ == "2.5.3" and scipy.__version__ == "1.18.1"
assert hasattr(np, "__rustynumpy_version__") == (sys.argv[1] == "port")
dist = metadata.distribution("scipy")
files = list(dist.files)
root = Path(sys.prefix)
assert all(Path(m.__file__).is_relative_to(root) for m in (np,scipy))
result = {str(f):digest(Path(f.locate())) for f in files
          if f.hash and str(f).startswith("scipy/")}
assert any("signal/tests/test_bsplines.py" in f for f in result)
numpy = Path(np.__file__).parent
extensions = sorted((str(p.relative_to(numpy)),digest(p)) for p in numpy.rglob('*.so'))
assert extensions
assert not any("rustynumpy" in path for path, digest in extensions if sys.argv[1]!="port")
assert metadata.version('numba')=="0.68.1"
assert metadata.version('sparse')=="0.19.3"
assert metadata.version('pytest')=="9.2.0"
print(json.dumps([result, sha256(json.dumps(extensions).encode()).hexdigest()],sort_keys=True))
"""


MODES = {
    "pyargs": ("left", "port", "right"),
    "importlib": ("right", "port", "left"),
}
TARGET = "scipy/signal/tests/test_bsplines.py::TestSepfir2d::test_sepfir2d_strided_3[numpy-float]"


def run(code, out, scratch):
    assert sys.platform == "darwin" and sys.flags.isolated
    assert not set(os.environ) & {"PYTHONPATH", "PYTEST_ADDOPTS", "PYTEST_PLUGINS", "MPLBACKEND"}
    for mode, order in MODES.items():
        for name in order:
            key = f"{mode}-{name}"
            print("Start", key, flush=True)
            work = scratch / f"full-{key}"
            work.mkdir()
            venv = code / "build" / name
            exe = venv / "bin/python"
            env = os.environ | {"VIRTUAL_ENV": str(venv), "PATH": str(venv / "bin")+":"+os.environ["PATH"]}
            for var in ("HOME","TMPDIR","MPLCONFIGDIR","XDG_CACHE_HOME","XDG_CONFIG_HOME",
                        "HYPOTHESIS_STORAGE_DIRECTORY"):
                path = work / var.lower()
                path.mkdir()
                env[var] = str(path)
            env.update(TEMP=env["TMPDIR"], TMP=env["TMPDIR"])

            def script(statement, *args):
                return subprocess.check_output([exe,"-I","-B","-c",statement,*args],cwd=work,env=env)

            site = Path(script('import sysconfig; print(sysconfig.get_path("platlib"))').decode().strip())
            assert site.is_relative_to(venv)
            (out / f"{key}-before.json").write_bytes(script(CHECK, name))
            script('import sys,runpy; runpy.run_path(sys.argv[1])["cache_scipy_datasets"]()',
                   code / "tools/downstream_tests.py")
            # No project code is imported into pytest. Each invocation discovers the whole wheel.
            args = [str(exe),"-I","-B","-m","pytest","--rootdir",str(site),"-vv",
                    "-rfExX","--xfail-tb","--color=no","--tb=short","--junitxml",str(out/f"{key}.xml")]
            if mode == "pyargs":
                args.extend(["--pyargs","scipy"])
            else:
                args.extend(["--confcutdir",str(site),"--import-mode=importlib",str(site/"scipy")])
            (out/f"{key}-command.json").write_text(json.dumps(args))
            with (out / f"{key}.log").open("xb") as log:
                p = subprocess.run(args, cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=3600)
            (out / f"{key}.exit").write_text(str(p.returncode))
            (out / f"{key}-after.json").write_bytes(script(CHECK, name))
            tail = (out / f"{key}.log").read_text(errors="replace").splitlines()
            print("Finished", key, p.returncode, tail[-1][:330], flush=True)
            for line in tail:
                if "test_sepfir2d_strided_3[numpy-float]" in line:
                    print(key, line[:250], flush=True)


def parse(out, key):
    log = (out / f"{key}.log").read_text(errors="replace")
    entries = {}
    for line in log.splitlines():
        m = re.fullmatch(r"((?:.*?\.py)?::.*?)\s+(PASSED|FAILED|XPASS|XFAIL|SKIPPED|ERROR)(?:\s+.*)?",line.rstrip())
        if not m or m[1].startswith(("XPASS ", "XFAIL ", "FAILED ", "ERROR ")):
            continue
        filename, params = m[1].split("::",1)
        if not filename:
            assert " <- " in params and "/site-packages/" in params
            filename = params.rsplit(" <- ",1)[1]
        filename = filename.split("/site-packages/")[-1]
        node = filename+"::"+params.split(" <- ",1)[0]
        assert node not in entries, (key,node)
        entries[node] = m[2]
    xml = ET.parse(out / f"{key}.xml")
    tests = xml.findall(".//testcase")
    # A collection skip is reported through JUnit, with no verbose test line.
    for t in tests:
        if not t.get("classname") and t.find("skipped") is not None:
            module = t.get("name").split("/site-packages/")[-1]
            assert module not in entries
            entries[module] = "SKIPPED"
    c = Counter(entries.values())
    print(key, "Parsed", len(entries), "JUnit", len(tests), c, "Filter", entries.get(TARGET), flush=True)
    assert len(entries)==len(tests)>90000, (len(entries),len(tests))
    assert len(xml.findall(".//failure")) == c["FAILED"]
    assert len(xml.findall(".//error")) == c["ERROR"] == 0
    assert len(xml.findall(".//skipped")) == c["XFAIL"] + c["SKIPPED"]
    assert int((out / f"{key}.exit").read_text()) == int(c["FAILED"] > 0)
    assert entries[TARGET] in ("XPASS","XFAIL")
    return entries


def compare(out):
    sample = None
    extensions = {}
    runs = {}
    for mode,order in MODES.items():
        for name in order:
            key = f"{mode}-{name}"
            raw = (out / f"{key}-before.json").read_bytes()
            assert raw == (out / f"{key}-after.json").read_bytes()
            scipy, ext = json.loads(raw)
            if sample is None:
                sample = scipy
            assert scipy == sample
            assert extensions.setdefault(name,ext) == ext
            runs[key] = parse(out,key)
    assert extensions["left"]==extensions["right"]!=extensions["port"]
    ids = sorted(set().union(*runs.values()))
    changed = {}
    with (out / "statuses.tsv").open("w") as stream:
        w = csv.writer(stream,delimiter="\t",lineterminator="\n")
        w.writerow(["Test ID",*runs])
        for node in ids:
            row = [v.get(node,"ABSENT") for v in runs.values()]
            w.writerow([node,*row])
            if len(set(row)) > 1:
                changed[node] = row
    differences = []
    for a,b in combinations(runs,2):
        d = sum(runs[a].get(i) != runs[b].get(i) for i in ids)
        differences.append([a,b,d])
        print("Pair",a,b,d)
    print("Variable",len(changed),"of",len(ids), "IDs in",len(sample),"SciPy files")
    for k,v in list(changed.items())[:20]:
        print(k[:240], v)
    (out/"summary.json").write_text(json.dumps(dict(columns=list(runs),ids=len(ids),changes=changed,
                                                   comparisons=differences,extensions=extensions),indent=2))
    return bool(changed)


if __name__ == "__main__":
    if sys.argv[1]=="--read-existing":
        sys.exit(compare(Path(sys.argv[2])))
    code, dest, scratch = [Path(x).resolve() for x in sys.argv[1:4]]
    run(code,dest,scratch)
    sys.exit(compare(dest))
