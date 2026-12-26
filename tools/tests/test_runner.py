"""Runs test suites that do everything a broken extension module may do, and checks
what `numpy_tests.py` makes of it."""

import json
import platform
import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parent.parent / "numpy_tests.py"

# A comment says what the outcome of a test is, and what its message contains.
EVERYTHING = '''\
import ctypes, os, signal, subprocess, sys, time, warnings
import numpy, port, pytest

def test_alias():  # passed
    import numpy.inner as inner
    assert numpy is port and inner is port.inner
    assert port.__spec__.name == "port" and inner.__spec__.name == "port.inner"

def test_conftest(from_conftest):  # passed
    assert from_conftest == 5

def test_segfault():  # crashed: Segmentation fault
    ctypes.string_at(0)

class TestClass:
    @pytest.fixture(scope="class")
    @classmethod
    def resource(cls):
        return []

    def test_before(self, resource):  # passed
        resource.append(1)

    def test_abort(self, resource):  # crashed: Aborted: thread panicked (in test_abort,
        os.write(2, b"thread\\npanicked")
        os.abort()

    def test_after(self, resource):  # passed
        assert resource == []

def test_loop():  # timeout: CPU time limit exceeded (in test_loop,
    while True:
        pass

def test_exit():  # crashed: exit status 3
    os._exit(3)

def test_killed():  # crashed: Killed
    os.kill(os.getpid(), signal.SIGKILL)

def test_children_survive():  # crashed: Aborted
    subprocess.Popen(["sleep", "1000"])
    if os.fork() == 0:
        time.sleep(1000)
    os.abort()

def test_memory():  # failed: MemoryError
    bytearray(10**10)

def test_failure():  # failed: AssertionError: a long message
    raise AssertionError("a\\nlong   message")

def test_system_exit():  # failed: SystemExit: 4
    sys.exit(4)

def test_warning():  # failed: UserWarning: x
    warnings.warn("x")

@pytest.fixture
def broken_setup():
    raise ValueError("before")

@pytest.fixture
def broken_teardown():
    yield
    raise ValueError("after")

def test_setup(broken_setup):  # error: ValueError: before
    pass

def test_teardown(broken_teardown):  # error: ValueError: after
    pass

def test_skip():  # skipped: because
    pytest.skip("because")

@pytest.mark.xfail(reason="known")
def test_xfail():  # xfailed: known
    assert False

@pytest.mark.xfail(reason="known")
def test_xpass():  # xpassed
    pass

def test_subtests(subtests):  # failed: assert 1 != 1
    for i in range(3):
        with subtests.test(i=i):
            assert i != 1

def test_output(capfd):  # passed
    os.write(1, b"hello")
    assert capfd.readouterr().out == "hello"

@pytest.mark.parametrize("x", ["<port.sin>", "<numpy.sin>", "at 0x7f1234567890"], ids=str)
def test_names(x):
    pass
'''


def expected_outcomes():
    """Reads the comments in EVERYTHING."""
    prefix, expected = "", {}
    for line in EVERYTHING.splitlines():
        if line.startswith("class "):
            prefix = line[len("class ") : -1] + "::"
        elif line and not line.startswith(" "):
            prefix = ""
        if line.strip().startswith("def test_") and "  # " in line:
            name = line.strip()[len("def ") :].partition("(")[0]
            kind, _, message = line.partition("  # ")[2].partition(": ")
            expected[prefix + name] = kind, message
    # Names do not depend on the name of the package or on addresses.
    names = ("test_names[<numpy.sin>]", "test_names[<numpy.sin>]#2", "test_names[at 0x...]")
    return expected | dict.fromkeys(names, ("passed", ""))


class Suite:
    """A package with tests, and a baseline in which all of them pass."""

    def __init__(self, directory):
        self.directory = directory
        self.outcomes_file = directory / "outcomes.json"
        self.baseline = {}
        self.platform = "another one"
        files = {
            "__init__.py": "from . import _core, inner\n__version__ = '2.5.3'\n",
            "inner.py": "",
            "_core/__init__.py": "from . import _multiarray_umath\n",
            "_core/_multiarray_umath.py": "__cpu_features__ = {'SSE': True}\n",
            "conftest.py": "import pytest\n@pytest.fixture\ndef from_conftest(): return 5\n",
            "tests/__init__.py": "",
            "tests/suite.ini": "[pytest]\nfilterwarnings = error\n",
        }
        for name, content in files.items():
            self.write(name, content)

    def write(self, name, content, tests=()):
        path = self.directory / "port" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        if tests:
            self.baseline[name] = {test: ["passed"] for test in tests}

    def tool(self, command, *arguments):
        """Returns the exit status and the output."""
        baseline = self.directory / "baseline.json"
        about = {"numpy version": "2.5.3", "python version": "3", "platform": self.platform}
        baseline.write_text(json.dumps({"about": about, "files": self.baseline}))
        arguments += "--outcomes", self.outcomes_file, "--baseline", baseline
        if command == "run":
            arguments += "--package", "port", "--directory", self.directory / "port"
            arguments += "--seconds", "1", "--memory", "1"
        process = subprocess.run(
            [sys.executable, TOOL, command, *arguments],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        return process.returncode, process.stdout

    def outcomes(self, name):
        """Returns a pair of the kind and the message for each test in a file."""
        tests = json.loads(self.outcomes_file.read_text())["files"].get(name, {})
        return {test: (kind, message or "") for test, (kind, _, message) in tests.items()}

    def kinds(self, name):
        return {test: kind for test, (kind, _) in self.outcomes(name).items()}


@pytest.fixture
def suite(tmp_path):
    return Suite(tmp_path)


def test_outcomes(suite):
    expected = expected_outcomes()
    suite.write("tests/test_everything.py", EVERYTHING, expected)
    status, output = suite.tool("run")
    assert status == 1
    actual = suite.outcomes("tests/test_everything.py")
    assert list(actual) == list(expected), output
    for name, (kind, message) in expected.items():
        assert actual[name][0] == kind and message in actual[name][1], (name, actual[name])

    status, output = suite.tool("report", "--write", suite.directory / "report.md")
    passed = sum(kind in ("passed", "xpassed") for kind, _ in expected.values())
    assert f"**{passed} of {len(expected)} tests, " in (suite.directory / "report.md").read_text()


@pytest.mark.parametrize(
    "statement, kind, message",
    [
        ("import does_not_exist", "error", "No module named 'does_not_exist'"),
        ("import ctypes; ctypes.string_at(0)", "crashed", "Segmentation fault"),
        ("import pytest; pytest.skip('all', allow_module_level=True)", "skipped", "all"),
    ],
)
def test_file_without_tests(suite, statement, kind, message):
    suite.write("tests/test_a.py", f"{statement}\ndef test(): pass\n", ["test"])
    status, output = suite.tool("run")
    assert status == 1 and "0 % pass" in output
    (actual,) = suite.outcomes("tests/test_a.py").items()
    assert actual[0] == "" and actual[1][0] == kind and message in actual[1][1]


def test_running_again(suite):
    good, bad = "def {}(): pass\n", "def {}(): assert 0\n"
    names = ["test_1", "test_2", "test_3"]
    file, other = "tests/test_a.py", "tests/test_b.py"
    suite.write(file, "".join(map(good.format, names)), names)
    suite.write(other, good.format("test"), ["test"])
    status, output = suite.tool("run")
    assert status == 0 and "4 tests that pass with NumPy, 100 % pass here" in output

    # Only the outcomes of the tests that run are replaced.
    suite.write(file, "".join(map(bad.format, names)), names)
    status, output = suite.tool("run", "test_a::test_1", "-k", "not test_3")
    assert status == 1 and "Passed before and not now: 1\n" in output
    assert suite.kinds(file) == {"test_1": "failed", "test_2": "passed", "test_3": "passed"}
    status, output = suite.tool("run", "tests", "-k", "test_2")
    assert suite.kinds(file) == {"test_1": "failed", "test_2": "failed", "test_3": "passed"}
    assert suite.kinds(other) == {"test": "passed"}

    status, output = suite.tool("compare")
    assert "2 failed: assert 0" in output and "50.00 % pass here" in output
    status, output = suite.tool("compare", "test_a", "--all")
    assert output.count(f"{file}::") == 2

    suite.write(file, "".join(map(good.format, names)), names)
    status, output = suite.tool("run", "--failing")
    assert status == 0 and "[  1/1] tests/test_a.py: 2 passed" in output
    assert set(suite.kinds(file).values()) == {"passed"}

    # If the file cannot be imported any more, that goes for all of its tests.
    suite.write(file, "import does_not_exist\n", names)
    status, output = suite.tool("run", "-k", "test_2", file)
    assert status == 1 and suite.kinds(file) == {"": "error"}
    assert suite.kinds(other) == {"test": "passed"}
    status, output = suite.tool("run", "--fresh", other)
    assert status == 0 and suite.kinds(file) == {}


def test_unknown_tests(suite):
    """With another system, some tests have other names, and some are not skipped any more."""
    file, other = "tests/test_a.py", "tests/test_b.py"
    content = "import pytest\ndef test(): pass\ndef test_skip(): pytest.skip()\n"
    suite.write(file, content, ["test", "test_other"])
    status, output = suite.tool("run")
    assert status == 0 and "50.00 % pass here: 1 passed, 1 missing" in output

    suite.write(file, content + "def test_new(): assert 0\n")
    status, output = suite.tool("run")
    assert status == 1 and "50.00 % pass here: 1 passed, 1 missing" in output
    suite.write(other, "def test(): assert 0\n")
    suite.baseline[other] = {"test": ["skipped"]}
    status, output = suite.tool("run", other)
    assert status == 1
    status, output = suite.tool("compare", "--all")
    assert "failed  tests/test_a.py::test_new\n" in output and "test_skip" not in output
    assert "failed  tests/test_b.py::test\n" in output


@pytest.mark.parametrize(
    "outcome, status",
    [
        ('skip("9.0 GB memory required, but environment variable NPY_AVAILABLE_MEM=4 GB set")', 0),
        ('xfail("MemoryError raised")', 0),
        ('skip("something else")', 1),
        ('xfail("something else")', 1),
        ('fail("MemoryError raised")', 1),
    ],
)
def test_lack_of_memory(suite, outcome, status):
    suite.platform = f"{platform.system()} {platform.machine()}"
    suite.write("tests/test_a.py", f"import pytest\ndef test(): pytest.{outcome}\n", ["test"])
    assert suite.tool("run")[0] == status
