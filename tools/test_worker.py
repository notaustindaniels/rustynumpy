"""Runs the tests in one file, and survives whatever they do.

``numpy_tests.py`` starts this script for each test file, with the name of a file
that describes the job. pytest collects the tests as always. Then a child process
runs them, which is a copy of this one (a fork). When it dies, the test that it was
running has crashed, and another child goes on with the next test. Nothing has to be
imported or collected again for that.

There is a limit on the memory that a child uses, and one on the CPU time of each
test. That one means the same on a busy machine as on an idle one, which cannot be
said of a limit on the elapsed time. There is one of those too, but only a generous
one, for tests that wait for something that does not happen.

Windows has no forks. There, the tests run in the process that has collected them, and
``numpy_tests.py`` starts another one for the rest if one of them crashes. The only
limit is that on the elapsed time.

The results go to the standard output as JSON, one value per line: an object with the
names of the tests, and for each test an array ``[name, outcome, seconds, message]``.
An error or a skip that concerns the whole file has an empty name.
"""

import faulthandler
import json
import math
import os
import re
import select
import signal
import sys
import time
import traceback

import pytest

try:
    import resource
except ImportError:  # on Windows
    resource = None

# How many times the CPU time a test may take in elapsed time.
ELAPSED_FACTOR = 10
# How many times the normal CPU time a test may take that is marked as slow.
SLOW_FACTOR = 5
MESSAGE_LENGTH = 500


def main():
    with open(sys.argv[1], encoding="utf-8") as file:
        job = json.load(file)
    results = os.fdopen(os.dup(1), "w", encoding="utf-8")
    # Native code may write to the standard output and error. That goes to a file,
    # which has the reason if it is what aborts the process.
    log = os.open(job["log"], os.O_RDWR | os.O_CREAT | os.O_APPEND)
    os.dup2(log, 1)
    os.dup2(log, 2)
    faulthandler.enable(log)
    if job["package"] != "numpy":
        import numpy_alias

        numpy_alias.install(job["package"])
    # Tests must not find the modules next to this script.
    del sys.path[0]
    pytest.main(job["arguments"], plugins=[Worker(job, results, log)])


def normalise(name, package):
    """Makes the name of a test independent of the name of the package, and of
    memory addresses."""
    name = re.sub(rf"\b{package}\b", "numpy", name)
    return re.sub(r"\b0x[0-9a-f]{6,}\b", "0x...", name)


class Worker:
    """The pytest plugin that does all this."""

    def __init__(self, job, results, log):
        self.package = job["package"]
        self.selection = job["selection"] and set(job["selection"])
        self.seconds = job["seconds"]
        self.memory = job["memory"]
        self.results = results
        self.log = log
        self.names = []
        self.reports = []

    def write(self, value):
        self.results.write(json.dumps(value) + "\n")
        self.results.flush()

    # Collecting ------------------------------------------------------------

    def pytest_collectreport(self, report):
        if not report.passed:
            _, _, name = report.nodeid.partition("::")
            self.write([normalise(name, self.package), "error" if report.failed else "skipped", 0, reason(report)])

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, items):
        occurrences, chosen = {}, []
        for item in items:
            name = normalise(item.nodeid.partition("::")[2], self.package)
            occurrences[name] = occurrences.get(name, 0) + 1
            if occurrences[name] > 1:
                name += f"#{occurrences[name]}"
            if self.is_selected(name):
                self.names.append(name)
                chosen.append(item)
        items[:] = chosen

    def is_selected(self, name):
        """Whether the selection has the test, its function or its class."""
        if self.selection is None:
            return True
        parts = name.partition("[")[0].split("::")
        prefixes = ("::".join(parts[:count]) for count in range(1, len(parts) + 1))
        return name in self.selection or any(prefix in self.selection for prefix in prefixes)

    # Supervising the children ----------------------------------------------

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtestloop(self, session):
        self.write({"tests": self.names})
        # From here on only the children have something to say to the terminal.
        session.config.pluginmanager.unregister(name="terminalreporter")
        if not hasattr(os, "fork"):
            self.run_here(session.items)
            return True
        index = 0
        while index < len(session.items):
            index = self.supervise_child(session.items, index)
        return True

    def supervise_child(self, items, index):
        """Runs tests in a child, starting with number `index`, until it ends.
        Returns the number of the first test that has not run."""
        first = index
        reader, writer = os.pipe()
        child = os.fork()
        if child == 0:
            os.close(reader)
            self.run_and_exit(items[index:], writer)
        os.close(writer)
        signal.signal(signal.SIGTERM, lambda *_: (kill_group(child), os._exit(1)))

        is_running, timed_out, deadline = False, False, math.inf
        pending = b""
        while True:
            if select.select([reader], [], [], 1)[0]:
                data = os.read(reader, 1 << 16)
                if not data:
                    break
                *lines, pending = (pending + data).split(b"\n")
                for line in lines:
                    if line == b"start":
                        is_running = True
                        deadline = time.monotonic() + self.limit(items[index]) * ELAPSED_FACTOR
                    else:
                        self.write([self.names[index], *json.loads(line)])
                        is_running = False
                        index += 1
            elif os.waitid(os.P_PID, child, os.WEXITED | os.WNOHANG | os.WNOWAIT):
                break  # but one of its children still has the pipe
            elif time.monotonic() > deadline:
                if timed_out:
                    kill_group(child)
                # The same as when it has used up its CPU time: it says where it is.
                os.kill(child, signal.SIGXCPU)
                timed_out = True
                deadline = time.monotonic() + 10
        os.close(reader)
        _, status = os.waitpid(child, 0)
        kill_group(child)

        if is_running or index == first:
            status = os.waitstatus_to_exitcode(status)
            outcome = "timeout" if timed_out or status == -signal.SIGXCPU else "crashed"
            if timed_out:
                how = "nothing happened"
            elif status == -signal.SIGKILL:
                how = "Killed, perhaps because the machine had no memory left"
            elif status < 0:
                how = signal.strsignal(-status)
            else:
                how = f"exit status {status}"
            self.write([self.names[index], outcome, 0, f"{how}{self.last_words()}"])
            index += 1
        return index

    def limit(self, item):
        """Returns the CPU time that a test may use, in seconds."""
        return self.seconds * (SLOW_FACTOR if item.get_closest_marker("slow") else 1)

    def last_words(self):
        """Returns what a child wrote that died, and the place where it was."""
        text = os.pread(self.log, 1 << 16, 0).decode(errors="replace")
        written, _, stack = text.partition("Fatal Python error: ")
        if not stack:
            written, _, stack = text.partition("Current thread ")
        frames = re.findall(r'File "(.*?)", line (\d+) in (.*)', stack)
        place = "".join(f" (in {name}, {os.path.basename(file)}:{line})" for file, line, name in frames[:1])
        return (written and f": {abbreviate(written)}") + place

    # In the child ----------------------------------------------------------

    def run_and_exit(self, items, writer):
        try:
            os.setpgid(0, 0)
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            faulthandler.register(signal.SIGXCPU, self.log, chain=True)
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            if sys.platform == "linux":
                # Others do not keep to it.
                resource.setrlimit(resource.RLIMIT_DATA, (self.memory, self.memory))
            self.results = os.fdopen(writer, "w", encoding="utf-8")
            for item, following in zip(items, [*items[1:], None]):
                os.ftruncate(self.log, 0)
                _, most = resource.getrlimit(resource.RLIMIT_CPU)
                seconds = math.ceil(time.process_time()) + self.limit(item)
                resource.setrlimit(resource.RLIMIT_CPU, (seconds, most))
                self.results.write("start\n")
                self.results.flush()
                self.write(self.run(item, following))
        except BaseException:
            traceback.print_exc(file=sys.__stderr__)
            sys.__stderr__.flush()
            os._exit(1)
        os._exit(0)

    # Without children ------------------------------------------------------

    def run_here(self, items):
        for name, item, following in zip(self.names, items, [*items[1:], None]):
            os.ftruncate(self.log, 0)
            # Ends the process, which says where it is before.
            faulthandler.dump_traceback_later(self.limit(item) * ELAPSED_FACTOR, exit=True, file=self.log)
            outcome = self.run(item, following)
            faulthandler.cancel_dump_traceback_later()
            self.write([name, *outcome])

    # In both cases ---------------------------------------------------------

    def run(self, item, following):
        """Runs a test. Returns the outcome, the seconds that it took, and a message."""
        self.reports.clear()
        start = time.perf_counter()
        item.config.hook.pytest_runtest_protocol(item=item, nextitem=following)
        outcome, message = summarise(self.reports)
        return outcome, round(time.perf_counter() - start, 3), message

    def pytest_runtest_logreport(self, report):
        self.reports.append(report)


def summarise(reports):
    """Reduces the reports on the phases of a test to an outcome and a message."""
    for report in reports:
        if report.failed:
            return "failed" if report.when == "call" else "error", reason(report)
    for report in reports:
        if report.skipped:
            if hasattr(report, "wasxfail"):
                return "xfailed", abbreviate(report.wasxfail)
            return "skipped", reason(report)
    if any(hasattr(report, "wasxfail") for report in reports):
        return "xpassed", None
    return "passed", None


def reason(report):
    """Returns why a report is a failure or a skip."""
    details = report.longrepr
    if isinstance(details, tuple):
        return abbreviate(details[2].removeprefix("Skipped: "))
    crash = getattr(details, "reprcrash", None)
    if crash is not None:
        return f"{abbreviate(crash.message)} ({os.path.basename(crash.path)}:{crash.lineno})"
    text = str(details)
    errors = [line[1:] for line in text.splitlines() if line.startswith("E ")]
    return abbreviate(" ".join(errors) or text)


def abbreviate(text):
    # Compiler invocations can fill the whole message before its first
    # diagnostic. Keep the actual linker errors in the per-test outcome.
    if len(text) > MESSAGE_LENGTH:
        errors = re.findall(r"error LNK(?:2001|2019): [^\n\r]+", text)
        if errors:
            text = " ".join(dict.fromkeys(errors)) + " " + text
    text = " ".join(text.split())
    return text if len(text) <= MESSAGE_LENGTH else text[:MESSAGE_LENGTH] + "..."


def kill_group(process):
    """Kills a child and the processes it has started."""
    try:
        os.killpg(process, signal.SIGKILL)
    except ProcessLookupError:
        pass


if __name__ == "__main__":
    main()
