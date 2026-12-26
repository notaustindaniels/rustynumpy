"""Puts the native modules in their places.

NumPy has nineteen extension modules, from ``_core._multiarray_umath`` to
``random._sfc64``, each in a file of its own. In this package they are submodules
of one shared library, `_rust`. Where NumPy has an extension module, there is a
Python file that calls `load`, which replaces the module being imported by the
native one.
"""

import importlib
import importlib.machinery
import os
import sys

_PACKAGE = __name__.rpartition(".")[0]
_LIBRARY = _PACKAGE + "._rust"

# Stands for this import of the package. The native modules keep references to
# classes of the Python part, so they cannot be used by a second import of it.
_this_import = object()
# Where the first import leaves its mark, for one that comes after a program has
# removed the package from `sys.modules`.
_MARK = f"__{_PACKAGE}_import__"


def library():
    """Returns the extension module that contains the native modules."""
    try:
        return importlib.import_module(_LIBRARY)
    except ModuleNotFoundError as error:
        if error.name != _LIBRARY:
            raise
        raise ImportError(_missing_library(), name=_LIBRARY) from None


def load(name):
    """Replaces the module `name`, which is being imported, by the native one."""
    placeholder = sys.modules[name]
    if vars(sys).setdefault(_MARK, _this_import) is not _this_import:
        raise ImportError("cannot load module more than once per process")
    rust = library()
    try:
        module = getattr(rust, name.rpartition(".")[2])
    except AttributeError as error:
        raise ImportError(
            f"{rust.__file__} does not provide {name}: {error}", name=name
        ) from error
    module.__spec__ = placeholder.__spec__
    module.__loader__ = placeholder.__loader__
    module.__package__ = placeholder.__package__
    module.__file__ = rust.__file__
    sys.modules[name] = module


def _missing_library():
    directory = os.path.dirname(os.path.abspath(__file__))
    suffixes = importlib.machinery.EXTENSION_SUFFIXES
    message = (
        f"{_PACKAGE} has no compiled core: there is no _rust{suffixes[0]} in "
        f"{directory}. In a source checkout, build it with "
        "'python tools/dev.py build'."
    )
    others = [file for file in os.listdir(directory) if file.startswith("_rust.")]
    if others:
        message += f" This version of Python cannot use {', '.join(sorted(others))}."
    return message
