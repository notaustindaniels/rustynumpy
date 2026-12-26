"""Load all modules from the library and print what they export, as JSON.

    python load_all.py LIBRARY LINK_DIRECTORY [REVERSED]

Every module is loaded through a link of its own, without the Python files of NumPy.
"""

import ast
import importlib.util
import json
import pathlib
import sys
import sysconfig
import types

TOOLS = pathlib.Path(__file__).resolve().parents[3] / "tools/python"
PACKAGE = pathlib.Path(__file__).resolve().parents[3] / "build/python/numpy"


def stand_ins():
    """What the compiled modules import when they start."""
    for name in ("numpy", "numpy._core", "numpy.linalg", "numpy.fft", "numpy.random", "numpy.lib",
                 "numpy.lib.array_utils"):
        module = sys.modules[name] = types.ModuleType(name)
        module.__path__ = []
    # The first line of the docstring of a ufunc comes from this function.
    formatter = "_ufunc_doc_signature_formatter"
    module = sys.modules["numpy._core._internal"] = types.ModuleType("numpy._core._internal")
    source = ast.parse((PACKAGE / "_core/_internal.py").read_text(encoding="utf8"))
    source.body = [f for f in source.body if getattr(f, "name", None) == formatter]
    exec(compile(source, "_internal.py", "exec"), vars(module))
    sys.modules["numpy.lib.array_utils"].normalize_axis_index = lambda axis, ndim, msg_prefix=None: axis


def is_placeholder(value):
    if type(value).__name__ == "builtin_function_or_method":
        return isinstance(value.__self__, str) and value.__self__.endswith(value.__name__)
    if type(value).__name__ == "ufunc":
        try:
            value.reduce()
        except NotImplementedError:
            return True
        except (TypeError, ValueError, RuntimeError):
            return False
    cls = value if isinstance(value, type) else type(value)
    return "_not_ported" in vars(cls)


def main():
    library, links, *rest = sys.argv[1:]
    spec = importlib.util.spec_from_file_location("exports", TOOLS / "exports.py")
    exports = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exports)

    stand_ins()
    names = list(json.loads((TOOLS / "exports.json").read_text(encoding="utf8")))
    # Bases first: the modules of `numpy.random` import each other.
    first = ["numpy._core._multiarray_umath", "numpy.random.bit_generator", "numpy.random._mt19937",
             "numpy.random._pcg64"]
    others = [n for n in names if n not in first]
    order = first + (others[::-1] if rest else others)
    from conftest import load

    result = {}
    for name in order:
        link = pathlib.Path(links, name + sysconfig.get_config_var("EXT_SUFFIX"))
        link.symlink_to(library)
        module = sys.modules[name] = load(name, link)
        assert module.__file__ == str(link)
        assert module.__name__ == module.__spec__.name == name
        described = exports.describe_module(module)
        described["whole_doc"] = module.__doc__
        described["placeholders"] = [k for k, v in vars(module).items()
                                     if k not in exports.IMPORT_ATTRIBUTES and is_placeholder(v)]
        result[name] = described
    assert "numpy.exceptions" not in sys.modules, "loading the modules ran Python files of NumPy"
    print(json.dumps(result))


if __name__ == "__main__":
    main()
