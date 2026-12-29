"""Observe real unmodified matplotlib GUI tests from a separate process.

Run both upstream targets with every parameter. Sample only an owned
native show subprocess still waiting after eight seconds. This is an
additional experiment and never replaces the ordinary test run.
"""

from pathlib import Path
import json
import os
import re
import subprocess
import sys
import time
import psutil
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



def observe(proc, out, work, key):
    first = {}
    sampled = set()
    times = {}
    parent = psutil.Process(proc.pid)
    while proc.poll() is None:
        try:
            children = parent.children()
        except psutil.NoSuchProcess:
            break
        for child in children:
            try:
                cmd = child.cmdline()
                if len(cmd) != 3 or cmd[1] != "-c":
                    continue
                if "_test_other_signal_before_sigint_impl('macosx', 'show'," not in cmd[2]:
                    continue
                now = time.monotonic()
                token = (child.pid,child.create_time())
                elapsed = now-first.setdefault(token,now)
                times[child.pid] = elapsed
                if token in sampled or elapsed < 8.0:
                    continue
                if not child.is_running() or child.ppid()!=proc.pid:
                    continue
                sampled.add(token)
                path = work / "owned-child.sample"
                tool = subprocess.run(["/usr/bin/sample",str(child.pid),"1","10","-file",str(path)],
                                      text=True,capture_output=True,timeout=7)
                print(key,"sample of waiting show child", round(elapsed,1), "seconds",tool.returncode)
                if tool.returncode != 0 or not path.exists():
                    print("Sampler unavailable",tool.stderr[-220:])
                    continue
                text = path.read_text(errors="replace")
                tree = text.split("Call graph:",1)[-1].split("Total number in stack",1)[0]
                tree = tree.split("Binary Images:",1)[0]
                assert "Call graph:" in text
                (out/(key+".stack")).write_text(tree)
                print(key,"stack",tree[:1550])
            except (psutil.NoSuchProcess, subprocess.TimeoutExpired):
                continue
        time.sleep(0.5)
    return list(times.values())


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
                    with subprocess.Popen([
                        exe,"-I","-B","-m","pytest","--pyargs",
                        "matplotlib.tests.test_backends_interactive::test_other_signal_before_sigint",
                        "-vv","-rfExX","--color=no","--tb=long","--xfail-tb",
                        "--junitxml",str(out / f"{key}.xml")
                    ],cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT) as proc:
                        waits = observe(proc,out,work,key)
                        status = proc.wait()
                (out / f"{key}.exit").write_text(str(status))
                (out / f"{key}.waits").write_text(json.dumps(waits))
                print("Completed",key,status,"observed native show durations",waits)


def compare(out):
    hashes = {}
    records = {}
    for xml in sorted(out.glob("*.xml")):
        key = xml.stem
        name = key.split("-")[-1]
        proof = (out/(key+"-before.json")).read_bytes()
        assert proof == (out/(key+"-after.json")).read_bytes()
        files, extension = json.loads(proof)
        assert hashes.setdefault("files",files)==files
        assert hashes.setdefault(name,extension)==extension
        log = (out/(key+".log")).read_text(errors="replace")
        entries = {}
        for line in log.splitlines():
            m = re.search(r"\.py::(test_other_signal_before_sigint\[.*?\])(?: <- .*?)?\s+(PASSED|FAILED|XPASS|XFAIL|SKIPPED|ERROR)\b",line)
            if m:
                assert m[1] not in entries
                entries[m[1]] = m[2]
        cases=ET.parse(xml).findall(".//testcase")
        assert len(entries)==len(cases)>1,(key,len(entries),len(cases))
        selected={t:s for t,s in entries.items() if "MPLBACKEND=macosx-" in t}
        assert len(selected)==2,selected
        assert (out/(key+".exit")).read_text()=="0"
        facts={f:f in log for f in ("TimeoutExpired","proc.communicate(timeout=","proc.wait_for('SIGUSR1')")}
        records[key]={"all":entries,"timed_out":facts,"stack":(out/(key+".stack")).exists()}
        print(key,selected,facts,records[key]["stack"])
    assert len(records)==9 and hashes["left"]==hashes["right"]!=hashes["port"]
    (out/"summary.json").write_text(json.dumps(records,indent=2))
    variations=0
    for test in sorted(set().union(*(r["all"] for r in records.values()))):
        states = [r["all"].get(test,"absent") for r in records.values()]
        if len(set(states))>1:
            print("Variation",out.name,test,states)
            variations+=1
    return variations


if __name__ == "__main__":
    code, dest, scratch = [Path(x).resolve() for x in sys.argv[1:4]]
    profile = sys.argv[4]
    run(code,dest/profile,scratch,profile)
    sys.exit(int(compare(dest/profile)>0))
