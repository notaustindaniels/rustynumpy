"""Build the same C consumer against the wheel and Rust random archives.

Supply an external bitgen_t to exercise the C API independently of Python's
generator implementations. Log every result, the stream position, and
the caller-owned state of buffered integer draws.
"""
from collections import Counter
import ctypes
from pathlib import Path
import re
import subprocess
import sys
import sysconfig
import shlex
import json

ROOT = Path.cwd()
DATA = ROOT / "build/random-extra"


def emit():
    prefix = (ROOT / "tests/capi/libraries.c").read_text().split("int check(void)")[0]
    prefix += r"""
// Two additional archive symbols are declared in NumPy's distribution sources.
extern int64_t random_geometric_inversion(bitgen_t *, double);
extern double logfactorial(int64_t);
#define START(key) { \
    const char *name = #key; \
    uint64_t seed = UINT64_C(51138801494300266); \
    bitgen_t gen = {&seed, next64, next32, uniform, next64}; \
    int count = 0; uint32_t buffer = 0; \
    binomial_t cache = {0};
#define END }
#define STATE (unsigned long long)seed,count,(unsigned)buffer
#define INTEGER(x) do { unsigned long long y_ = (unsigned long long)(x); \
    printf("%s %016llx %d %u %llu\n", name, STATE, y_); } while (0)
#define REAL(x) do { double y_ = (double)(x); \
    printf("%s %016llx %d %u %a\n", name, STATE, y_); } while (0)
enum {n = 2049};
int compare_random(void) {
"""
    lines = [prefix]
    def add(name, body):
        lines.append(f"START({name})\n{body}\nEND")
    ordinary = {
        "standard_uniform":"", "standard_uniform_f":"", "standard_exponential":"",
        "standard_exponential_f":"", "standard_normal":"", "standard_normal_f":"",
        "standard_gamma":"8.2", "standard_gamma_f":".42f", "normal":"-3, 8.6",
        "gamma":"0.125, 1.1", "gamma_f":"3.4f, 0.15f", "exponential":"2.5",
        "uniform":"-3, 9", "beta":"3.12, 4.7", "chisquare":"5", "f":"3, 9",
        "standard_cauchy":"", "pareto":"1.3", "weibull":"3", "power":"1.2",
        "laplace":".7, 1.9", "gumbel":"2, .65", "logistic":".95, 1.35",
        "lognormal":"1.9, 1.15", "rayleigh":"6.3", "standard_t":"17.1",
        "noncentral_chisquare":".21, .33", "noncentral_f":"8.34, 45.2, 11",
        "wald":"1.6, .8", "vonmises":"2.7, .05", "triangular":"-1, .55, 9",
    }
    integers = {
        "positive_int64":"", "positive_int32":"", "positive_int":"", "uint":"",
        "poisson":"18.", "negative_binomial":"3.8, .63", "logseries":".31",
        "geometric":".48", "geometric_search":".39", "geometric_inversion":".07",
        "zipf":"2.25", "hypergeometric":"65, 54, 32", "interval":"37810842592ULL",
        "binomial":".6, 216, &cache", "binomial_btpe":"415, .48, &cache",
        "binomial_inversion":"15, .11, &cache",
    }
    for mode, specs in (("REAL", ordinary), ("INTEGER", integers)):
        for suffix, args in specs.items():
            name = "random_" + suffix
            tail = ", " + args if args else ""
            add(name, f"for (int i=0; i<n; i++) {mode}({name}(&gen{tail}));")
    add("logfactorial", "for (int i=0; i<n; i++) REAL(logfactorial(i));")
    add("random_loggam", "for (int i=0; i<n; i++) REAL(random_loggam(.375 + i*.75));")
    for suffix in ("uniform", "exponential", "exponential_inv", "normal"):
        for ext, real in (("", "double"), ("_f", "float")):
            name = "random_standard_" + suffix + "_fill" + ext
            add(name, f"""{real} result[n] = {{0}};
                {name}(&gen, 0, result);
                {name}(&gen, n, result);
                for (int i=0; i<n; i++) REAL(result[i]);""")
    for suffix in ("uint64", "uint32", "uint16", "uint8", "bool"):
        ty = "npy_bool" if suffix == "bool" else suffix + "_t"
        limits = [("5", "22", "31"), ("2", "0", "0"), ("1", "127", "127")]
        if suffix == "bool":
            limits = [("0","1","1"), ("1","0","0"), ("0","0","0")]
        if suffix == "uint64":
            limits.extend([("17","4294967311ULL","8589934591ULL"), ("1","4294967295ULL","4294967295ULL")])
        for off, rng, mask in limits:
            buffered = suffix != "uint64"
            name = "random_" + ("buffered_" if buffered else "") + "bounded_" + suffix
            tail = ", &count, &buffer" if buffered else ""
            add(name, f"""for (int m=0;m<2;m++) {{
                count=0; buffer=0;
                for (int i=0; i<n; i++) INTEGER({name}(&gen,{off},{rng},{mask},m{tail}));
            }}""")
            name = "random_bounded_" + suffix + "_fill"
            add(name, f"""{ty} result[n] = {{0}};
                for (int m=0; m<2; m++) {{
                    {name}(&gen,{off},{rng},n,m,result);
                    for (int i=0; i<n; i++) INTEGER(result[i]);
                }}""")
    add("random_multinomial", """double weights[] = {.25, .6, .15};
        for (int i=0; i<n; i++) {
            int64_t v[3] = {0};
            random_multinomial(&gen, 102, v, weights, 3, &cache);
            CHECK(v[0]+v[1]+v[2] == 102);
            for (int j=0; j<3; j++) INTEGER(v[j]);
        }""")
    for mode in ("count", "marginals"):
        name = "random_multivariate_hypergeometric_" + mode
        call = f"{name}(&gen, 31, 4, colors, 9, n, result)"
        if mode == "count":
            call = f"CHECK({call} == 0)"
        add(name, f"""int64_t result[n*4] = {{0}}, colors[] = {{6,11,9,5}};
            {call};
            for (int i=0; i<n; i++) {{
                int64_t *v = result + (i * 4);
                CHECK(v[0]+v[1]+v[2]+v[3] == 9);
                for (int j=0; j<4; j++) INTEGER(v[j]);
            }}""")
    return "\n".join(lines) + "\nreturn 0;\n}\n"


def main():
    actual = {}
    DATA.mkdir(exist_ok=True)
    source = DATA / "random.c"
    source.write_text(emit())
    for build in ("reference","port"):
        base = ROOT / "build" / build / "numpy"
        random = base / "random/lib/libnpyrandom.a"
        mathlib = base / "_core/lib/libnpymath.a"
        flags = ["-gU"] if sys.platform == "darwin" else ["-g", "--defined-only"]
        names = subprocess.run(["nm", *flags, random], text=True, capture_output=True).stdout
        exported = set(re.findall(r"(?m)^[0-9a-fA-F]+\s+T\s+_?(random_\w+|logfactorial)$", names))
        assert len(exported) == 70, exported
        binary = DATA.parent / (build + "-random.so")
        subprocess.run([*shlex.split(sysconfig.get_config_var("LDSHARED")), "-O1", "-fPIC",
                        "-I" + str(base / "_core/include"), "-I" + sysconfig.get_path("include"),
                        source, random, mathlib, "-lm", "-o", binary], check=True)
        raw = subprocess.check_output([sys.executable, "-I", __file__, str(binary)], timeout=30)
        (DATA / (build + ".txt")).write_bytes(raw)
        rows = [r.split() for r in raw.decode().splitlines()]
        used = set(row[0] for row in rows)
        assert used == exported, (exported - used, used - exported)
        print(build, len(used), "functions", len(rows), "draws and values")
        actual[build] = rows
    kinds = Counter()
    differences = []
    peak = 0
    for i,(expected, got) in enumerate(zip(actual["reference"],actual["port"],strict=True)):
        assert expected[0] == got[0] and len(expected) == len(got) == 5
        if expected == got:
            continue
        if expected[1:4] != got[1:4]:
            kinds["state", expected[0]] += 1
        if expected[-1] != got[-1]:
            if "p" in expected[-1] and "p" in got[-1]:
                x,y = float.fromhex(expected[-1]),float.fromhex(got[-1])
                peak = max(peak, abs(x-y)/max(1.,abs(x),abs(y)))
                kinds["real", expected[0]] += 1
            else:
                kinds["integer", expected[0]] += 1
        differences.append([i,expected,got])
    (DATA / "differences.json").write_text(json.dumps(differences))
    print("By field", kinds)
    print("Maximum scaled difference", peak)
    print("Total differing rows", len(differences), differences[:3])
    assert not differences


if __name__ == "__main__":
    if len(sys.argv) == 2:
        sys.exit(ctypes.PyDLL(sys.argv[1]).compare_random())
    main()
