"""pytest plugin: write the outcome of every test to the file $ACCEPTANCE_OUT."""

import os

import pytest

# Rank of outcomes when the phases of one test disagree (e.g. passed, then a
# failing teardown).
RANK = {"passed": 0, "xpassed": 1, "xfailed": 2, "skipped": 3, "failed": 4, "error": 5}


def pytest_configure(config):
    if not hasattr(config, "workerinput"):  # only the main process with xdist
        config.pluginmanager.register(Recorder(os.environ["ACCEPTANCE_OUT"]), "acceptance")


class Recorder:
    def __init__(self, path):
        self.path = path
        self.outcomes = {}

    def record(self, nodeid, outcome):
        old = self.outcomes.get(nodeid)
        if old is None or RANK[outcome] > RANK[old]:
            self.outcomes[nodeid] = outcome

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
        self.record(report.nodeid, outcome)

    def pytest_collectreport(self, report):
        if report.failed:
            self.record(report.nodeid, "error")

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self):
        with open(self.path, "w", encoding="utf8") as f:
            for nodeid, outcome in sorted(self.outcomes.items()):
                f.write(f"{outcome}\t{nodeid.encode('unicode_escape').decode()}\n")
