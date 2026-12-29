"""Run matplotlib and its toolkits via the installed pytest CLI, with no in-process recorder.

Compare every outcome and preserve the original JUnit XML and terminal output.
The installation order rotates independently of the comparison.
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

NAMES = ("left", "right", "port")
CHECK = """
from base64 import urlsafe_b64encode
from hashlib import sha256
from importlib import metadata
import json
import sys
import numpy as np
import matplotlib
from pathlib import Path
def digest(file, record=None):
    d = sha256(file.read_bytes())
    if record is not None:
        assert record.mode == "sha256"
        assert urlsafe_b64encode(d.digest()).rstrip(b"=").decode() == record.value, file
    return d.hexdigest()
assert sys.version_info[:3] == (3,13,18) and sys.flags.isolated
assert not any(p.endswith("/code") for p in sys.path)
assert np.__version__ == "2.5.3" and matplotlib.__version__ == "3.11.2"
assert hasattr(np, "__rustynumpy_version__") == (sys.argv[1] == "port")
dist = metadata.distribution("matplotlib")
files = list(dist.files)
root = Path(sys.prefix)
assert all(Path(m.__file__).is_relative_to(root) for m in (np,matplotlib))
result = {str(f):digest(Path(f.locate()), f.hash) for f in files
          if f.hash and str(f).startswith(("matplotlib/", "mpl_toolkits/"))}
for package in ("matplotlib","mpl_toolkits/axes_grid1","mpl_toolkits/axisartist","mpl_toolkits/mplot3d"):
    assert any(f.startswith(package+"/tests/test_") for f in result)
numpy = Path(np.__file__).parent
extensions = sorted((str(p.relative_to(numpy)),digest(p)) for p in numpy.rglob('*.so'))
assert extensions
print(json.dumps([result, sha256(json.dumps(extensions).encode()).hexdigest()],sort_keys=True))
"""


def run(code, out, scratch, profile):
    assert sys.platform == "darwin" and sys.flags.isolated
    assert not set(os.environ) & {"PYTHONPATH","PYTEST_ADDOPTS","PYTEST_PLUGINS","MPLBACKEND"}
    out.mkdir()
    for trial in range(3):
        for pos, name in enumerate(NAMES[trial:] + NAMES[:trial], 1):
            key = f"{trial+1}-{pos}-{name}"
            print(profile, key, flush=True)
            work = scratch / f"cli-{profile}-{key}"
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
            for stage in ("before", "after"):
                proof = subprocess.check_output([exe, "-I", "-B", "-c", CHECK, name],
                                                cwd=work, env=env)
                (out / f"{key}-{stage}.json").write_bytes(proof)
                if stage == "after":
                    break
                with (out / f"{key}.log").open("xb") as log:
                    p = subprocess.run([exe,"-I","-B","-m","pytest","--pyargs",
                                        "matplotlib.tests","mpl_toolkits.axes_grid1.tests",
                                        "mpl_toolkits.axisartist.tests","mpl_toolkits.mplot3d.tests",
                                        "-vv","-rfExX","--color=no","--tb=short",
                                        "--junitxml",str(out / f"{key}.xml")],
                                       cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       timeout=1800)
                (out / f"{key}.exit").write_text(str(p.returncode))
                tail = (out / f"{key}.log").read_text(errors="replace").splitlines()
                print("Finished", p.returncode, tail[-1][:300], flush=True)


def parse(out, key):
    log = (out / f"{key}.log").read_text(errors="replace")
    entries = {}
    for line in log.splitlines():
        m = re.fullmatch(r"(.*?\.py::.*?)\s+(PASSED|FAILED|XPASS|XFAIL|SKIPPED|ERROR)(?:\s+.*)?",line.rstrip())
        if not m or m[1].startswith(("XPASS ", "XFAIL ", "FAILED ", "SKIPPED ", "ERROR ")):
            continue
        # Pytest may append ' <- .../site-packages/path.py' to the node.
        # Keep the complete test ID and drop only its source annotation.
        filename, params = m[1].split("::",1)
        node = filename.split("/site-packages/")[-1]+"::"+params.split(" <- ",1)[0]
        assert node not in entries, node
        entries[node] = m[2]
    xml = ET.parse(out / f"{key}.xml")
    tests = xml.findall(".//testcase")
    c = Counter(entries.values())
    print(key, "Parsed", len(entries), "JUnit", len(tests), c, flush=True)
    if len(entries)!=len(tests):
        missing = Counter(t.attrib['name'] for t in tests)
        missing.subtract(node.split("::",1)[1].split("[",1)[0].rsplit("::",1)[-1] +
                         ("["+node.split("[",1)[1] if "[" in node else "") for node in entries)
        print("Names absent from one reporter", list(k for k,n in missing.items() if n)[:10])
    assert len(entries)==len(tests)>10000, (len(entries),len(tests))
    assert len(xml.findall(".//failure")) == c["FAILED"]
    assert len(xml.findall(".//error")) == c["ERROR"] == 0
    assert len(xml.findall(".//skipped")) == c["XFAIL"] + c["SKIPPED"]
    assert int((out / f"{key}.exit").read_text()) == int(c["FAILED"] > 0)
    return entries


def compare(out):
    sample = None
    extensions = {}
    runs = {}
    pairs = []
    for trial in range(3):
        current = []
        for pos,name in enumerate(NAMES[trial:]+NAMES[:trial],1):
            key = f"{trial+1}-{pos}-{name}"
            raw = (out / f"{key}-before.json").read_bytes()
            assert raw == (out / f"{key}-after.json").read_bytes()
            matplotlib, extension = json.loads(raw)
            if sample is None:
                sample = matplotlib
            assert matplotlib == sample
            assert extensions.setdefault(name,extension) == extension
            runs[key] = parse(out,key)
            current.append(key)
        pairs.extend(combinations(current,2))
    assert extensions["left"]==extensions["right"]!=extensions["port"]
    ids = sorted(set().union(*runs.values()))
    for k in ids:
        if "test_other_signal_before_sigint" in k and "show-macosx" in k:
            print("Native show", k, [v.get(k,"ABSENT") for v in runs.values()])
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
    for a,b in pairs:
        d = sum(runs[a].get(i) != runs[b].get(i) for i in ids)
        differences.append([a,b,d])
        print("Pair",a,b,d)
    print(out.name, "Variable",len(changed),"of",len(ids), "IDs in",len(sample),"matplotlib files")
    for k,v in list(changed.items())[:20]:
        print(k, v)
    (out/"summary.json").write_text(json.dumps(dict(columns=list(runs),ids=len(ids),changes=changed,
                                                   comparisons=differences,extensions=extensions),indent=2))
    return bool(changed)


if __name__ == "__main__":
    if sys.argv[1]=="--read-existing":
        # Recompute both profiles from archived test output without starting pytest.
        result = [compare(Path(sys.argv[2])/mode) for mode in ("standard","extended")]
        sys.exit(any(result))
    code, dest, scratch = [Path(x).resolve() for x in sys.argv[1:4]]
    profile = sys.argv[4]
    run(code,dest/profile,scratch,profile)
    sys.exit(compare(dest/profile))
