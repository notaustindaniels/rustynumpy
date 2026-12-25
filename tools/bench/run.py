"""Compare the speed of the port with that of real NumPy, statement by statement.

    python tools/bench/run.py [--port DIR] [--only TEXT]... [--slower-than 1.5] [--save FILE]

Run it with the interpreter that has NumPy 2.5.3. DIR is the directory made by
`tools/python/assemble.py` (default build/python); it goes to PYTHONPATH of a second process.
Both processes take turns for every statement; the best of several rounds counts.
"""

import argparse
import json
import math
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROUNDS = 5
ROUND_SECONDS = 0.02


def worker():
    """Reads the index of a case per line and answers with seconds per execution."""
    import timeit

    import numpy as np
    from cases import CASES

    timers = {}
    for line in sys.stdin:
        index = int(line)
        try:
            if index not in timers:
                _, setup, statement = CASES[index]
                namespace = {"np": np, "rng": np.random.default_rng(12345)}
                with np.errstate(all="ignore"):
                    exec(setup, namespace)
                    timer = timeit.Timer(statement, globals=namespace)
                    number = 1
                    while (seconds := timer.timeit(number)) < ROUND_SECONDS / 4:
                        number *= 4
                    timers = {index: (timer, max(1, round(number * ROUND_SECONDS / seconds)))}
            timer, number = timers[index]
            with np.errstate(all="ignore"):
                answer = timer.timeit(number) / number
        except Exception as error:
            answer = f"{type(error).__name__}: {error}"
        print(json.dumps(answer), flush=True)


class Side:
    def __init__(self, path):
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", RUSTYNUMPY_NUM_THREADS="1")
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(path or ""), str(HERE)]))
        self.command = [sys.executable, "-W", "ignore", str(HERE / "run.py"), "--worker"]
        self.env = env
        self.start()

    def start(self):
        self.process = subprocess.Popen(self.command, env=self.env, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def time(self, index):
        try:
            print(index, file=self.process.stdin, flush=True)
            line = self.process.stdout.readline()
        except BrokenPipeError:
            line = ""
        if not line:
            self.process.wait()
            code = self.process.returncode
            self.start()
            return f"crashed with exit code {code}"
        return json.loads(line)


def compare(index, sides):
    best = [math.inf, math.inf]
    for _ in range(ROUNDS):
        for k, side in enumerate(sides):
            seconds = side.time(index)
            if isinstance(seconds, str):
                return None, None, f"{'port' if k else 'NumPy'}: {seconds}"
            best[k] = min(best[k], seconds)
    return *best, None


def show(seconds):
    for unit, factor in (("ns", 1e9), ("us", 1e6), ("ms", 1e3)):
        if seconds * factor < 1000:
            return f"{seconds * factor:.3g} {unit}"
    return f"{seconds:.3g} s"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=pathlib.Path, default=HERE.parents[1] / "build" / "python")
    parser.add_argument("--only", action="append", default=[], help="part of a case name")
    parser.add_argument("--slower-than", type=float, default=1.5, help="ratio that counts as slow")
    parser.add_argument("--save", type=pathlib.Path, help="write all results as JSON lines")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker()

    sys.path.insert(0, str(HERE))
    from cases import CASES

    sides = [Side(None), Side(args.port.resolve())]
    rows, broken = [], []
    for index, (name, _, _) in enumerate(CASES):
        if args.only and not any(text in name for text in args.only):
            continue
        ours_and_theirs = compare(index, sides)
        numpy, port, error = ours_and_theirs
        if error:
            broken.append((name, error))
        else:
            rows.append((port / numpy, name, numpy, port))
        if args.save:
            with args.save.open("a", encoding="utf8") as f:
                f.write(json.dumps({"case": name, "numpy": numpy, "port": port, "error": error}) + "\n")

    rows.sort(reverse=True)
    print(f"{'port/NumPy':>10}  {'NumPy':>9}  {'port':>9}  statement")
    for ratio, name, numpy, port in rows:
        print(f"{ratio:10.2f}  {show(numpy):>9}  {show(port):>9}  {name}")
    for name, error in broken:
        print(f"{'failed':>10}  {name}: {error}")
    if rows:
        mean = math.exp(sum(math.log(r[0]) for r in rows) / len(rows))
        slow = sum(r[0] > args.slower_than for r in rows)
        print(f"\n{len(rows)} statements, geometric mean {mean:.2f}, {slow} slower than {args.slower_than}x, {len(broken)} failed")
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
