"""Tests what `rewrite.py` takes for a reference to the package, and what not."""

import io
import pickle

import pytest

from rewrite import Renamer

CHANGED = {
    "import": "import numpy, os, numpy.linalg as la; import numpy as np",
    "from import": "from numpy import (\n    linalg,  # numpy.linalg\n    fft)",
    "expression": "x = [numpy.pi, numpy .e, f(numpy), {'a': numpy}]",
    "decorator": "@set_module('numpy.fft')\ndef f(): pass",
    "module name": "sys.modules['numpy'], 'numpy.lib.' + name, 'numpy:sin'",
    "message": """x = 'Use "numpy.sum" instead of `numpy.add`.'""",
    "module in message": '''x = "module 'numpy' has no attribute"''',
    "warning filter": "x = 'ignore::numpy.exceptions.ComplexWarning'",
    "f-string": "f'numpy.{name} and {numpy.x!r} and {f(\"numpy\")}'",
    "option": "[sys.executable, '-mnumpy.testing', '-m', 'numpy']",
    "program": "x = 'import numpy as np; numpy.show(\"numpy\")'",
    "bytes": "x = b'numpy.core.multiarray'",
}
KEPT = {
    "comment": "x = 1  # numpy.ndarray",
    "attribute": "x.numpy, x.numpy.y, self . numpy",
    "keyword": "f(numpy=1, x=2, numpy =3)",
    "name bound by an import": "from hypothesis.extra import numpy as npst",
    "longer names": "numpyish = my_numpy = 'numpystr numpy_x _numpy.x'",
    "prose": "x = 'a numpy array', 'NumPy.x', 'numpy. Next sentence'",
    "address": "x = 'https://numpy.org/doc', 'numpy.org', 'docs.numpy.org/x'",
    "path": "x = 'share/numpy.pc', '/numpy/core', 'numpy-config', 'numpy/x.py'",
    "documentation": '"""Returns a numpy.ndarray.\n\nLike numpy.sum.\n"""',
    "long text": "x = '''numpy.x\nand numpy.y\n'''",
}


@pytest.mark.parametrize("source", CHANGED.values(), ids=CHANGED)
def test_reference(source):
    comment = "# numpy.linalg"
    expected = source.replace("numpy", "port").replace("# port.linalg", comment)
    assert Renamer("port").source(source) == expected


@pytest.mark.parametrize("source", KEPT.values(), ids=KEPT)
def test_not_a_reference(source):
    assert Renamer("port").source(source) == source


def test_examples_in_documentation():
    before = '''\
def f():
    """Makes a numpy.ndarray.

    >>> import numpy as np
    >>> for x in numpy.arange(2):
    ...     print(type(x), np.isscalar('numpy'))
    <class 'numpy.int64'>

    This is not numpy.linalg.
    """
'''
    after = '''\
def f():
    """Makes a numpy.ndarray.

    >>> import port as np
    >>> for x in port.arange(2):
    ...     print(type(x), np.isscalar('numpy'))
    <class 'port.int64'>

    This is not numpy.linalg.
    """
'''
    assert Renamer("port").source(before) == after


def test_unicode_and_continued_lines():
    before = "x = 'é', numpy.e, \\\n    'ü', numpy.pi, \"\"\"ö\n\"\"\", numpy\n"
    assert Renamer("port").source(before) == before.replace("numpy", "port")


def test_keep():
    source = "a = 'numpy.x'\nb = 'numpy.y'\n"
    assert Renamer("port").source(source, keep=["'numpy.y'"]) == "a = 'port.x'\nb = 'numpy.y'\n"
    with pytest.raises(ValueError, match="nothing to keep"):
        Renamer("port").source(source, keep=["'numpy.z'"])


class Reference:
    """Pickled like a function of the module that it is made with."""

    def __init__(self, module):
        self.module = module


class Pickler(pickle._Pickler):
    """Writes the names of modules without looking whether they exist."""

    def save(self, obj, save_persistent_id=True):
        if not isinstance(obj, Reference):
            return super().save(obj, save_persistent_id)
        if self.proto >= 4:
            self.save(obj.module)
            self.save("name")
            self.write(pickle.STACK_GLOBAL)
        else:
            self.write(pickle.GLOBAL + f"{obj.module}\nname\n".encode())


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_pickle(protocol):
    def dump(package, *others):
        file = io.BytesIO()
        reference = Reference(f"{package}.core")
        Pickler(file, protocol).dump([reference, *others] if others else reference)
        return file.getvalue()

    # Long enough for the length of the new name to matter for the framing.
    others = "x" * 1000, "numpy array", Reference("os"), Reference("numpyish")
    data = dump("numpy", *others)
    assert Renamer("a_much_longer_name").pickle(data) == dump("a_much_longer_name", *others)
    assert Renamer("numpy").pickle(data) == data
    # As a constant in a program.
    assert Renamer("port").source(f"loads({dump('numpy')!r})") == f"loads({dump('port')!r})"
