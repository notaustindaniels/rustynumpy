"""pytest plugin: write the outcome of every test to the file $ACCEPTANCE_OUT.

The first line of each error goes to $ACCEPTANCE_OUT.reasons. A test that runs longer than
$ACCEPTANCE_TIMEOUT seconds, also in native code, ends its worker process, which
pytest-xdist reports as a failure of that test and replaces.
"""

import faulthandler
import os

import pytest

# Rank of outcomes when the phases of one test disagree (e.g. passed, then a
# failing teardown).
RANK = {"passed": 0, "xpassed": 1, "xfailed": 2, "skipped": 3, "failed": 4, "error": 5}


TIMEOUT = float(os.environ.get("ACCEPTANCE_TIMEOUT", 0))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item):
    if TIMEOUT:
        faulthandler.dump_traceback_later(TIMEOUT, exit=True)
    yield
    if TIMEOUT:
        faulthandler.cancel_dump_traceback_later()


def pytest_configure(config):
    if not hasattr(config, "workerinput"):  # only the main process with xdist
        config.pluginmanager.register(Recorder(os.environ["ACCEPTANCE_OUT"]), "acceptance")


def reason(report):
    """The error of a failed test in one line: `file:line: Type: message`."""
    crash = getattr(report.longrepr, "reprcrash", None)
    if crash is not None:
        text = f"{os.path.basename(crash.path)}:{crash.lineno}: {crash.message}"
    else:
        # Collection errors and crashed workers only have a text; its last line says most.
        text = (str(report.longrepr).strip().splitlines() or ["?"])[-1]
    return " ".join(text.split())[:300]


class Recorder:
    def __init__(self, path):
        self.path = path
        self.outcomes = {}
        self.reasons = {}

    def record(self, nodeid, outcome, report):
        old = self.outcomes.get(nodeid)
        if old is None or RANK[outcome] > RANK[old]:
            self.outcomes[nodeid] = outcome
            if outcome in ("failed", "error"):
                self.reasons[nodeid] = reason(report)

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            if hasattr(report, "wasxfail"):
                outcome = "xpassed" if report.passed else "xfailed"
            else:
                outcome = report.outcome
        elif report.failed:
            outcome = "error"
        elif report.skipped:
            outcome = "xfailed" if hasattr(report, "wasxfail") else "skipped"
        else:
            return
        self.record(report.nodeid, outcome, report)

    def pytest_collectreport(self, report):
        if report.failed:
            self.record(report.nodeid, "error", report)

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self):
        for path, table in ((self.path, self.outcomes), (self.path + ".reasons", self.reasons)):
            with open(path, "w", encoding="utf8") as f:
                for nodeid, text in sorted(table.items()):
                    f.write(f"{text}\t{nodeid.encode('unicode_escape').decode()}\n")
