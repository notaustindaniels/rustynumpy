"""Reads the pickles in files that NumPy has written.

A ``.npy`` file with an object array contains a pickle, and a pickle refers to
classes and functions by the name of their module, which here is not ``numpy``.
"""

import pickle

_PACKAGE = __name__.partition(".")[0]


class _Unpickler(pickle.Unpickler):
    """Looks up in this package what a pickle takes from NumPy."""

    def find_class(self, module, name):
        package, dot, submodule = module.partition(".")
        if package == "numpy":
            module = _PACKAGE + dot + submodule
        return super().find_class(module, name)


def load(file, **options):
    """Does what `pickle.load` does."""
    return _Unpickler(file, **options).load()
