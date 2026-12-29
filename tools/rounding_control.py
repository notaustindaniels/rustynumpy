"""Diagnose the previously observed last-bit changes with upstream source builds."""
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
import sysconfig

import random_exports
from verify_results import api, fetch, dump, RESULT, TEMP


def main():
    assert sys.platform == "darwin" and os.uname().machine == "arm64"
    TEMP.mkdir(exist_ok=True)
    RESULT.mkdir(exist_ok=True)
    n = 52445237346
    desc = {"head_sha":"2105f3e73326e16f82e33ae8d1fb7310352655fd", "archives":{}}
    files = api(f"runs/{n}/artifacts")["artifacts"]
    original = {}
    consumer = TEMP / "sample.c"
    consumer.write_text(random_exports.emit())
    with fetch(desc, files, "random-exports-macos-latest") as z:
        assert z.read("random.c") == consumer.read_bytes()
        for side in ("port", "reference"):
            original[side] = z.read(side + ".txt").decode().splitlines()
            assert len(original[side]) == 34952
    archived = desc["archives"]["random-exports-macos-latest"]
    assert archived["digest"] == "sha256:5407ff9284e69efbb5a16220f33d8f3e4d435b8f8cb0739d2cc30c316f40d4c7"
    dump("sources.json", desc)
    os.environ.pop("GH_TOKEN",None)
    for name, data in original.items():
        dump(name + ".txt", ("\n".join(data) + "\n").encode())
    upstream = Path("../upstream/numpy/random/src/distributions")
    sources = sorted(upstream.glob("*.c"))
    assert len(sources) == 5
    lib = Path("build/reference/numpy/_core")
    rows = {}
    for mode in ("on","off","fast"):
        binary = TEMP / (mode + ".so")
        command = ["clang","-arch","arm64","-bundle","-undefined","dynamic_lookup","-fPIC","-DNDEBUG","-O3",
                   "-I"+str(lib / "include"),"-I"+sysconfig.get_path("include"),"-ffp-contract="+mode,
                   consumer,*sources, lib / "lib/libnpymath.a","-o",binary]
        print("Compile", " ".join(map(str,command)))
        subprocess.run(command, check=True)
        raw = subprocess.check_output([sys.executable, "-I", random_exports.__file__, binary], timeout=40)
        dump("compiled-" + mode + ".txt", raw)
        result = raw.decode().splitlines()
        rows[mode] = result
        for label, reference in original.items():
            changed = Counter()
            for a, b in zip(reference, result, strict=True):
                if a != b:
                    assert a.split()[:-1] == b.split()[:-1], (a,b)
                    changed[a.split()[0]] += 1
            print(mode, label, sum(changed.values()), changed)
    total = 0
    peak = {"double":0., "float":0.}
    kinds = Counter()
    for j,(a,b) in enumerate(zip(original["reference"],original["port"], strict=True)):
        if a == b:
            continue
        total += 1
        name, x, y = a.split()[0], a.split()[-1], b.split()[-1]
        assert a.split()[:-1] == b.split()[:-1] and "p" in x and "p" in y
        x,y = float.fromhex(x), float.fromhex(y)
        kind = "float" if name.endswith("_f") and name != "random_noncentral_f" and name != "random_f" else "double"
        peak[kind] = max(peak[kind], abs(x-y)/max(1.,abs(x),abs(y)))
        modes = tuple(key for key, seq in rows.items() if seq[j] == a)
        port = tuple(key for key, seq in rows.items() if seq[j] == b)
        kinds[kind, modes, port] += 1
    print("Rounding profiles", total, peak, kinds)
    dump("analysis.json", {"original_differences":total, "max_scaled":peak,
                           "configurations":[[key,value] for key,value in kinds.items()]})
    assert total == 738


if __name__ == "__main__":
    main()
