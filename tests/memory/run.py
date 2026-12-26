#!/usr/bin/env python3
"""Runs programs that could make an extension use memory that is not there any more.

    python tools/dev.py python tests/memory/run.py                 # all of them
    python tools/dev.py python tests/memory/run.py resize ufuncs/  # those with such a name

Each file in ``programs`` runs in a process of its own, and has passed if it prints "ok" at
the end. They change arrays, dtypes and iterators while an operation uses them, or give the
functions something that only pretends to be what they need. The results may be surprising
then, but they must come from memory that belongs to somebody. The programs in the folders
are smaller. The comment at the top of each says what an earlier version did wrong; NumPy
still fails in many of them.

Memory gets another content here as soon as it is released, so that most mistakes lead to a
crash or to a wrong result. An extension that was built with an address sanitizer finds all
of them; set PYTHONMALLOC=malloc for it, and use --memory 0.
"""

import argparse
import os
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROGRAMS = Path(__file__).resolve().parent / "programs"

# Fill what is released: Python, the C library of Linux, that of macOS.
ENVIRONMENT = {
    "PYTHONMALLOC": "malloc_debug",
    "GLIBC_TUNABLES": "glibc.malloc.tcache_count=0:glibc.malloc.perturb=187",
    "MallocScribble": "1",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", metavar="NAME", help="a part of the names of the programs to run")
    parser.add_argument("-j", type=int, default=os.cpu_count(), dest="jobs", help="how many run at the same time")
    parser.add_argument("--seconds", type=float, default=120, help="how long each of them can take")
    parser.add_argument("--memory", type=float, default=6, help="how many GiB each can use at most; 0 is no limit")
    options = parser.parse_args()

    programs = {path.relative_to(PROGRAMS).as_posix(): path for path in sorted(PROGRAMS.rglob("*.py"))}
    if options.names:
        programs = {name: path for name, path in programs.items() if any(part in name for part in options.names)}
    if not programs:
        sys.exit("There is no such program.")
    with ThreadPoolExecutor(options.jobs) as pool:
        problems = list(pool.map(lambda path: run(path, options), programs.values()))
    for name, problem in zip(programs, problems):
        if problem:
            print(f"=== {name}: {problem}\n")
    failed = sum(problem is not None for problem in problems)
    print(f"{len(programs) - failed} programs have passed, {failed} have not.")
    sys.exit(failed > 0)


def run(path, options):
    """What went wrong in a program, or None."""
    # What is set already is meant for this.
    environment = ENVIRONMENT | os.environ
    command = [sys.executable, "-P", "-X", "faulthandler", str(path)]
    if options.memory and sys.platform == "linux":
        command = ["sh", "-c", 'ulimit -v "$0" && exec "$@"', str(int(options.memory * 2**20)), *command]
    try:
        result = subprocess.run(
            command,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            timeout=options.seconds,
        )
    except subprocess.TimeoutExpired:
        return f"not done after {options.seconds:g} seconds"
    output = result.stdout.rstrip()
    if result.returncode == 0 and output.splitlines()[-1:] == ["ok"]:
        return None
    return f"{ending(result.returncode)}\n{output[-3000:]}"


def ending(code):
    if code >= 0:
        return f"exit code {code}"
    try:
        return signal.Signals(-code).name
    except ValueError:
        return f"signal {-code}"


if __name__ == "__main__":
    main()
