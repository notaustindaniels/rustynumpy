import platform
import sys
from enum import Enum
from rustynumpy._core._multiarray_umath import (
    __cpu_features__,
    __cpu_baseline__,
    __cpu_dispatch__,
)
from rustynumpy._native import library

__all__ = ["show_config"]
# Says which layout CONFIG has.
_built_with_meson = True


class DisplayModes(Enum):
    stdout = "stdout"
    dicts = "dicts"


def _cleanup(d):
    """
    Removes empty values in a `dict` recursively
    This ensures we remove values that Meson could not provide to CONFIG
    """
    if isinstance(d, dict):
        return {k: _cleanup(v) for k, v in d.items() if v and _cleanup(v)}
    else:
        return d


# What the extension module knows about its build: "rustc" (its version),
# "profile", "target" and "host" (target triples), all optional.
_build = getattr(library(), "__build_info__", {})


def _machine(triple):
    """
    Describes a target triple of Rust in the terms of CONFIG
    """
    cpu, _, system = triple.partition("-")
    return {"cpu": cpu, "system": system}


CONFIG = _cleanup(
    {
        "Compilers": {
            "rust": {
                "name": "rustc",
                "version": _build.get("rustc"),
                "profile": _build.get("profile"),
            },
        },
        "Machine Information": {
            "host": {
                "cpu": platform.machine(),
                "family": platform.machine(),
                "endian": sys.byteorder,
                "system": platform.system().lower(),
            },
            "target": _machine(_build.get("target", "")),
            "build": _machine(_build.get("host", "")),
        },
        "Build Dependencies": {
            "blas": {
                "name": "rustynumpy",
                "found": True,
                "version": "0.1.0",
            },
            "lapack": {
                "name": "rustynumpy",
                "found": True,
                "version": "0.1.0",
            },
        },
        "Python Information": {
            "path": sys.executable,
            "version": platform.python_version(),
        },
        "SIMD Extensions": {
            "baseline": __cpu_baseline__,
            "found": [
                feature for feature in __cpu_dispatch__ if __cpu_features__[feature]
            ],
            "not found": [
                feature for feature in __cpu_dispatch__ if not __cpu_features__[feature]
            ],
        },
    }
)


def _check_pyyaml():
    import yaml

    return yaml


def show(mode=DisplayModes.stdout.value):
    """
    Show libraries and system information on which NumPy was built
    and is being used

    Parameters
    ----------
    mode : {`'stdout'`, `'dicts'`}, optional.
        Indicates how to display the config information.
        `'stdout'` prints to console, `'dicts'` returns a dictionary
        of the configuration.

    Returns
    -------
    out : {`dict`, `None`}
        If mode is `'dicts'`, a dict is returned, else None

    See Also
    --------
    get_include : Returns the directory containing NumPy C
                  header files.

    Notes
    -----
    1. The `'stdout'` mode will give more readable
       output if ``pyyaml`` is installed

    """
    if mode == DisplayModes.stdout.value:
        try:  # Non-standard library, check import
            yaml = _check_pyyaml()

            print(yaml.dump(CONFIG))
        except ModuleNotFoundError:
            import warnings
            import json

            warnings.warn("Install `pyyaml` for better output", stacklevel=1)
            print(json.dumps(CONFIG, indent=2))
    elif mode == DisplayModes.dicts.value:
        return CONFIG
    else:
        raise AttributeError(
            f"Invalid `mode`, use one of: {', '.join([e.value for e in DisplayModes])}"
        )


def show_config(mode=DisplayModes.stdout.value):
    return show(mode)


show_config.__doc__ = show.__doc__
show_config.__module__ = "rustynumpy"
