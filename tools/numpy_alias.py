"""Makes ``import numpy`` give the package under test.

NumPy's tests use packages that know NumPy: hypothesis generates arrays and pytest
compares them. Without this, those would mix the arrays of the NumPy that happens
to be installed with the ones of the package under test.

This is a pytest plugin (``-p numpy_alias``). The environment variable
``NUMPY_ALIAS`` has the name of the package.
"""

import importlib
import importlib.abc
import importlib.machinery
import os
import sys


class Alias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Finds the modules of `package` under the name ``numpy``."""

    def __init__(self, package):
        self.package = package

    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] == "numpy":
            return importlib.machinery.ModuleSpec(name, self)
        return None

    def create_module(self, spec):
        module = importlib.import_module(self.package + spec.name.removeprefix("numpy"))
        # The import system is about to replace this, which has to be undone.
        spec.loader_state = module.__spec__
        return module

    def exec_module(self, module):
        module.__spec__ = module.__spec__.loader_state


def install(package):
    if "numpy" in sys.modules:
        raise RuntimeError("numpy has already been imported")
    sys.meta_path.insert(0, Alias(package))
    # pytest.approx discovers ndarray support through sys.modules.get("numpy").
    # Make the alias visible to that check before any tests are collected.
    importlib.import_module("numpy")


if "NUMPY_ALIAS" in os.environ:
    install(os.environ["NUMPY_ALIAS"])
