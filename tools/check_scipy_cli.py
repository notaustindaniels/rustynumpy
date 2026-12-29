"""Audit the hosted Mac's unmodified SciPy pytest CLI across both NumPy controls.

The XML provides all the cases. Reattach non-strict unexpected passes from
the verbose terminal stream. Check both forms of discovery and compare with
the original isolated and whole-session records. Never rerun a test.
"""

import csv
import hashlib
import io
import json
import os
import re
import subprocess
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from itertools import combinations
from pathlib import Path

SLUG = os.environ["GITHUB_REPOSITORY"]
RESULT = Path(os.environ["RUNNER_TEMP"]) / "mac-summary"
RESULT.mkdir()
FOCUS = "scipy/signal/tests/test_bsplines.py::TestSepfir2d::test_sepfir2d_strided_3[numpy-float]"
EXPECTED_SOURCE = "dff30919fb46a7addcd28214e0f4b690a3530487"
CLI_RUN = 52594453323
CLI_SHA = "bd6fa7a7341108de02a567bc123b4d75a6195169"
AUDIT_RUN = 52594494467
AUDIT_SHA = "bc25f77b0ae0f4df33ef88358a94cee674933395"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(name, data):
    target = RESULT / name
    target.parent.mkdir(exist_ok=True, parents=True)
    if not isinstance(data, bytes):
        data = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode()
    target.write_bytes(data)


def tsv(rows):
    out = io.StringIO()
    csv.writer(out, delimiter="\t", lineterminator="\n").writerows(rows)
    return out.getvalue().encode()


def api(path, *, binary=False):
    endpoint = f"repos/{SLUG}/actions/{path}"
    for attempt in range(4):
        try:
            # Logs can contain Rust compiler colors. Consume them in memory only.
            options = ["--allow-escape-sequences"] if binary and path.endswith("/logs") else []
            data = subprocess.check_output(["gh", "api", *options, endpoint], timeout=180)
            return data if binary else json.loads(data)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def archive(ident, sha, name):
    src = api(f"runs/{ident}")
    assert src["head_branch"] == "capi/verification"
    assert src["head_sha"] == sha and src["run_attempt"] == 1
    assert src["conclusion"] in ("success", "failure")
    meta, = [d for d in api(f"runs/{ident}/artifacts")["artifacts"] if d["name"] == name]
    assert not meta["expired"]
    blob = api("artifacts/"+str(meta["id"])+"/zip", binary=True)
    assert "sha256:"+digest(blob)==meta["digest"]
    print("Read", ident, name, meta["digest"])
    dump(name+"-meta.json",json.dumps(meta,indent=2).encode())
    return zipfile.ZipFile(io.BytesIO(blob))


def incoming(earlier, entry, directory):
    summary=json.loads(earlier.read("pairs/"+directory+"/outcomes.json"))
    assert summary["package"]=="scipy"
    key=summary["table_sha256"]
    data=earlier.read("tests/"+key+".tsv")
    assert digest(data)==key
    pairs={}
    rows=csv.reader(io.StringIO(data.decode()),delimiter="\t")
    assert next(rows)==["Group","NumPy","Port","Test ID","Port ID if different"]
    for group,left,right,ident,port_id in rows:
        assert not port_id and ident not in pairs
        pairs[ident]=(left,right)
    for i,suffix in enumerate(["wheel","port"]):
        values={ident:v[i] for ident,v in pairs.items()}
        assert Counter(values.values())==summary["outcomes"]["reference" if i==0 else "port"]
        yield entry+"-"+suffix,values


def mangle(ident):
    # The recorder labels collection reports with a synthetic suffix.
    # Pytest only uses the module for that report in JUnit.
    main,sep,param=ident.removesuffix("::<collection>").partition("[")
    fields=main.split("::")
    fields[0]=fields[0].removesuffix(".py").replace("/",".")
    fields[-1]+=sep+param
    return ".".join(fields[:-1]),fields[-1]


def read_run(archive, name, by_xml):
    command=json.loads(archive.read(name+"-command.json"))
    assert command[1:6]==["-I","-B","-m","pytest","--rootdir"]
    assert command[7:13]==["-vv","-rfExX","--xfail-tb","--color=no","--tb=short","--junitxml"]
    assert command[13].endswith("/"+name+".xml")
    assert command[6].endswith("/site-packages")
    if name.startswith("pyargs-"):
        assert command[14:]==["--pyargs","scipy"]
    else:
        assert command[14:]==["--confcutdir",command[6],"--import-mode=importlib",command[6]+"/scipy"]
    log=archive.read(name+".log").decode(errors="replace")
    xml=archive.read(name+".xml")
    marks = {}
    for line in log.splitlines():
        if " XPASS" in line and ".py::" in line and not line.startswith(("XFAIL ","XPASS ","FAILED ")):
            m=re.match(r"^(.*?)\s+XPASS(?:\s|$)",line)
            if m:
                raw=m[1].split(" <- ",1)[0]
                part=raw.split("/site-packages/")[-1]
                if part in marks:
                    raise ValueError((name,part,line))
                marks[part]=line
    print("XPASS in terminal",name,len(marks),list(marks)[:2])
    rows={}
    unknown=[]
    root=ET.fromstring(xml)
    for case in root.findall(".//testcase"):
        tag=(case.get("classname",""),case.get("name"))
        ident=by_xml.get(tag)
        if ident is None:
            unknown.append(tag)
            continue
        assert ident not in rows,(ident,name)
        skip=case.find("skipped")
        if skip is not None:
            value="xfailed" if skip.get("type")=="pytest.xfail" else "skipped"
        elif case.find("error") is not None:
            value="error"
        elif case.find("failure") is not None:
            value="failed"
        else:
            value="xpassed" if ident in marks else "passed"
        rows[ident]=value
    verbose={}
    for line in log.splitlines():
        m=re.fullmatch(r"((?:.*?\.py)?::.*?)\s+(PASSED|FAILED|XPASS|XFAIL|SKIPPED|ERROR)(?:\s+.*)?",line.rstrip())
        if not m or m[1].startswith(("XPASS ","XFAIL ","FAILED ","ERROR ")):
            continue
        path,fields=m[1].split("::",1)
        if not path:
            path=fields.rsplit(" <- ",1)[1]
        key=path.split("/site-packages/")[-1]+"::"+fields.split(" <- ",1)[0]
        assert key not in verbose
        verbose[key]={"PASSED":"passed","FAILED":"failed","XPASS":"xpassed","SKIPPED":"skipped","XFAIL":"xfailed","ERROR":"error"}[m[2]]
    gaps=sorted(set(rows)-set(verbose))
    for k in gaps:
        print("Console gap",name,rows[k],k[:230])
        for line in [s for s in log.splitlines() if k.removesuffix("::<collection>") in s][:2]:
            print("Console example",name,line[-288:])
    assert all(k in rows and v==rows[k] for k,v in verbose.items())
    print("XML totals",name,len(rows),len(unknown),Counter(rows.values()),rows.get(FOCUS))
    if unknown:
        print("Unpaired XML",name,unknown[:6])
    assert not unknown and len(rows)==len(by_xml)>90000
    assert all(rows[k]=="xpassed" for k in marks)
    assert not any(v=="error" for v in rows.values())
    counts = Counter(rows.values())
    assert int(archive.read(name+".exit"))==int(counts['failed']>0)
    totals={key:int(n) for n,key in re.findall(r"\b(\d+) (passed|skipped|failed|xpassed|xfailed|errors?)\b",log.splitlines()[-1])}
    assert counts==totals,(counts,totals)
    dump("cli/"+name+"-xpasses.tsv",tsv([[a,b] for a,b in marks.items()]))
    return rows


def check():
    src=archive(AUDIT_RUN,AUDIT_SHA,"compatibility-evidence")
    cli=archive(CLI_RUN,CLI_SHA,"macos-scipy-cli")
    y=subprocess.check_output(["git","show",CLI_SHA+":.github/workflows/scipy-cli.yml"],text=True)
    assert "          ref: "+EXPECTED_SOURCE+"\n" in y
    assert "diagnostic/tools/scipy_cli.py code code/build/reports" in y
    env=cli.read("port.txt")
    assert env==cli.read("left.txt")==cli.read("right.txt")
    assert all(x in env.splitlines() for x in [b"numpy==2.5.3", b"scipy==1.18.1", b"pytest==9.2.0", b"sparse==0.19.3", b"numba==0.68.1"])
    dump("packages.txt",env)
    pairs=dict(incoming(src,"installed","52523428945/macos-latest/scipy"))
    pairs.update(incoming(src,"whole","52551133575/scipy"))
    ids=set(pairs["installed-wheel"])
    assert all(set(r)==ids for r in pairs.values())
    assert pairs["installed-wheel"]==pairs["installed-port"]
    assert {k for k in ids if pairs["whole-wheel"][k]!=pairs["whole-port"][k]}=={FOCUS}
    by_xml={mangle(key):key for key in ids}
    assert len(by_xml)==len(ids)
    files=None
    cap={}
    for mode in ("pyargs","importlib"):
        for name in ("left","port","right"):
            key=mode+"-"+name
            before=cli.read(key+"-before.json")
            assert before==cli.read(key+"-after.json")
            code,d= json.loads(before)
            assert "scipy/signal/tests/test_bsplines.py" in code
            assert files is None or files==code
            files=code
            assert cap.setdefault(name,d)==d
            pairs[key]=read_run(cli,key,by_xml)
    assert cap["left"]==cap["right"]!=cap["port"]
    print("Code",len(files),digest(json.dumps(files,sort_keys=True).encode()),cap)
    if "statuses.tsv" in cli.namelist():
        saved=csv.reader(io.StringIO(cli.read("statuses.tsv").decode()),delimiter="\t")
        labels=next(saved)
        assert labels[0]=="Test ID" and len(labels)==7 and set(labels[1:])==set(list(pairs)[4:])
        statuses={"PASSED":"passed","XPASS":"xpassed","XFAIL":"xfailed","FAILED":"failed","SKIPPED":"skipped"}
        seen=set()
        for ident,*values in saved:
            assert ident not in seen
            seen.add(ident)
            assert [statuses[v] for v in values]==[pairs[c][ident] for c in labels[1:]]
        assert seen==ids
        print("Reporter and XML agree",len(ids),len(labels)-1)
    rows=[["ID",*pairs]]
    changed=[]
    for ident in sorted(ids):
        values=[lookup[ident] for lookup in pairs.values()]
        rows.append([ident,*values])
        if len(set(values))>1:
            changed.append(rows[-1])
    dump("all.tsv",tsv(rows))
    dump("changes.tsv",tsv([rows[0],*changed]))
    totals=[["Left","Right","Changed","Lost","Gained"]]
    pos={"passed","xpassed"}
    for a,b in combinations(pairs,2):
        left,right=pairs[a],pairs[b]
        diff=[(left[k],right[k]) for k in ids if left[k]!=right[k]]
        totals.append([a,b,len(diff),sum(x in pos and y not in pos for x,y in diff),sum(x not in pos and y in pos for x,y in diff)])
    dump("pairs.tsv",tsv(totals))
    print("Cases",len(ids),"changed",len(changed),"of",len(pairs),"columns")
    print("Columns",list(pairs))
    print("Filter",{key:vals[FOCUS] for key,vals in pairs.items()})
    for row in changed[:9]:
        print("Difference",row)
        ident=row[0]
        for name in list(pairs)[4:]:
            if pairs[name][ident] not in ("xfailed","failed"):
                continue
            lines=cli.read(name+".log").decode(errors="replace").splitlines()
            function=ident.split(".py::",1)[-1].replace("::",".")
            headers=[i for i,x in enumerate(lines) if x.startswith("___") and function in x]
            print("Trace headers",name,function,headers[:3])
            for i in headers[:1]:
                where=next((k for k in range(i+1,len(lines)) if lines[k].startswith(("______","======"))),i+120)
                trace=lines[i:where]
                dump("traces/"+name+"-"+str(i)+".txt",("\n".join(trace)+"\n").encode())
                for line in [x for x in trace if x.startswith("E ")][:12]:
                    print("Observed",line[:234])


if __name__=="__main__":
    check()
