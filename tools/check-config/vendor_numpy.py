#!/usr/bin/env python3
"""Generates the Python part of rustynumpy from NumPy's source distribution.

    python tools/vendor_numpy.py            # download NumPy and generate
    python tools/vendor_numpy.py --check    # is the package what this generates?
    python tools/vendor_numpy.py --diff     # show the changes other than renaming

NumPy's own Python files are used unchanged but for two things: `rewrite.py`
renames the package, and `CHANGES` below lists every other change with its reason.
The files of the extension modules become placeholders that load the Rust
implementation (see python/rustynumpy/_native.py).
"""

import argparse
import difflib
import hashlib
import os
import re
import signal
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import tomllib
import urllib.request
from pathlib import Path
from typing import NamedTuple

from rewrite import Renamer

NUMPY_VERSION = "2.5.3"
SDIST = f"numpy-{NUMPY_VERSION}.tar.gz"
SDIST_URL = f"https://files.pythonhosted.org/packages/source/n/numpy/{SDIST}"
SDIST_SHA256 = "df2d5874ff183595a4ba404edd04f6bd9b5505c1d7708573f6a6c17489a67563"

ROOT = Path(__file__).resolve().parent.parent
DOWNLOADS = ROOT / "third_party"
PACKAGE = "rustynumpy"
PACKAGE_DIRECTORY = ROOT / "python" / PACKAGE

# Files that were written for this project and that this script leaves alone.
OWN_FILES = {
    "_native.py": "loads the extension modules, which are all in the shared library `_rust`",
    "lib/_pickle_compat.py": "lets `load` read object arrays that NumPy has saved",
}

# The extension modules of NumPy. Each becomes a placeholder for a submodule of
# `_rust` that has the last part of the name.
NATIVE_MODULES = (
    "_core/_multiarray_umath",
    "_core/_multiarray_tests",
    "_core/_umath_tests",
    "_core/_rational_tests",
    "_core/_struct_ufunc_tests",
    "_core/_operand_flag_tests",
    "_core/_simd",
    "linalg/_umath_linalg",
    "linalg/lapack_lite",
    "fft/_pocketfft_umath",
    "random/_generator",
    "random/mtrand",
    "random/bit_generator",
    "random/_common",
    "random/_bounded_integers",
    "random/_mt19937",
    "random/_pcg64",
    "random/_philox",
    "random/_sfc64",
)

PLACEHOLDER = '''\
"""Placeholder for the extension module of this name, see `_native`."""

from {package}._native import load

load(__name__)
'''

# What is left out of NumPy, and why. A name ending in a slash is a directory.
EXCLUDED = {
    "_core/cversions.py": "computes the version of the C API",
    "_pyinstaller/": "a PyInstaller hook that collects NumPy's extension modules",
    "_build_utils/": "part of NumPy's build",
    "_core/code_generators/": "part of NumPy's build, generates C only",
    "_core/src/": "the C and C++ implementation, replaced by Rust",
    "linalg/lapack_lite/": "part of NumPy's build, translates LAPACK to C",
}

# The licences of NumPy and of the libraries inside it whose algorithms the Rust
# code follows, or whose data or text it contains.
LICENSES = {
    "NumPy.txt": "LICENSE.txt",
    "MaskedArray.txt": "numpy/ma/LICENSE",
    "Highway.txt": "numpy/_core/src/highway/LICENSE",
    "LAPACK.txt": "numpy/linalg/lapack_lite/LICENSE.txt",
    "SVML.txt": "numpy/_core/src/umath/svml/LICENSE",
    "dragon4.txt": "numpy/_core/src/multiarray/dragon4_LICENSE.txt",
    "libdivide.txt": "numpy/_core/include/numpy/libdivide/LICENSE.txt",
    "pocketfft.md": "numpy/fft/pocketfft/LICENSE.md",
    "random.md": "numpy/random/LICENSE.md",
    "random-distributions.md": "numpy/random/src/distributions/LICENSE.md",
    "random-mt19937.md": "numpy/random/src/mt19937/LICENSE.md",
    "random-pcg64.md": "numpy/random/src/pcg64/LICENSE.md",
    "random-philox.md": "numpy/random/src/philox/LICENSE.md",
    "random-sfc64.md": "numpy/random/src/sfc64/LICENSE.md",
    "random-splitmix64.md": "numpy/random/src/splitmix64/LICENSE.md",
    "x86-simd-sort.md": "numpy/_core/src/npysort/x86-simd-sort/LICENSE.md",
}

# Notices that are only in the comments of source files which the Rust code follows:
# the file, and a part of the first and of the last line of the notice.
NOTICES = [
    ("_core/src/npymath/npy_math_complex.c.src", "taken from the msun library", "SUCH DAMAGE."),
    ("_core/src/npymath/npy_math_internal.h.src", "taken from msun library", "is preserved."),
    ("_core/src/multiarray/datetime.c", "Adapted from neri_schneider.hpp", "doi:"),
    ("_core/src/umath/string_fastsearch.h", "taken from CPython", "taken from CPython"),
]


class Change(NamedTuple):
    """A change to NumPy's files other than renaming, and the reason for it.

    `edits` lists pairs of an old and a new text for each file. The old text occurs
    exactly once in the file as NumPy distributes it; a line ``[...]`` in it stands
    for everything up to the next occurrence of what follows the line.
    """

    why: str
    edits: dict[str, list[tuple[str, str]]]


CHANGES = [
    Change(
        "`__version__` is the version of NumPy that this package behaves like. Its own "
        "version is `__rustynumpy_version__`.",
        {
            "version.py": [
                (
                    "__version__ = version\n",
                    "__version__ = version\n"
                    "# That was the version of NumPy that this behaves like, and this is its own.\n"
                    '__rustynumpy_version__ = "@PORT_VERSION@"\n',
                )
            ],
            "version.pyi": [
                (
                    "__version__: Final[LiteralString] = ...\n",
                    "__version__: Final[LiteralString] = ...\n"
                    "__rustynumpy_version__: Final[LiteralString] = ...\n",
                )
            ],
            "__init__.py": [
                (
                    "from .version import __version__\n",
                    "from .version import __rustynumpy_version__, __version__\n",
                )
            ],
            "__init__.pyi": [
                (
                    "__version__: Final[LiteralString] = ...\n",
                    "__version__: Final[LiteralString] = ...\n"
                    "__rustynumpy_version__: Final[LiteralString] = ...\n",
                )
            ],
        },
    ),
    Change(
        "`help(rustynumpy)` says what the package is.",
        {
            "__init__.py": [
                (
                    '"""\nNumPy\n=====\n\n',
                    '"""\nNumPy\n=====\n\n'
                    "This is rustynumpy: NumPy with its compiled core written in Rust instead of\n"
                    "C. The rest of this text, like all the documentation, is NumPy's.\n\n",
                )
            ]
        },
    ),
    Change(
        "The PyInstaller hook is left out, see below.",
        {
            "__init__.py": [
                ("\n    # Tell PyInstaller where to find hook-numpy.py\n[...]\n\n\n", "\n"),
            ],
        },
    ),
    Change(
        "`show_config` describes the build of the extension module. NumPy's build fills in "
        "a template instead.",
        {
            "__config__.py": [
                (
                    "# This file is generated by numpy's build process\n"
                    "# It contains system_info results at the time of building this package.\n"
                    "from enum import Enum\n",
                    "import platform\nimport sys\nfrom enum import Enum\n",
                ),
                (")\n\n__all__", ")\nfrom numpy._native import library\n\n__all__"),
                (
                    "_built_with_meson = True\n",
                    "# Says which layout CONFIG has.\n_built_with_meson = True\n",
                ),
                (
                    'CONFIG = _cleanup(\n[...]\n        "SIMD Extensions": {\n',
                    textwrap.dedent('''\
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
                                        "version": "@PORT_VERSION@",
                                    },
                                    "lapack": {
                                        "name": "rustynumpy",
                                        "found": True,
                                        "version": "@PORT_VERSION@",
                                    },
                                },
                                "Python Information": {
                                    "path": sys.executable,
                                    "version": platform.python_version(),
                                },
                                "SIMD Extensions": {
                        '''),
                ),
            ],
            "__config__.pyi": [
                (
                    '        "name": str,\n        "linker": str,\n[...]\n    },\n)\n_MachineInformationDict',
                    '        "name": str,\n'
                    '        "version": NotRequired[str],\n'
                    '        "profile": NotRequired[str],\n'
                    "    },\n)\n"
                    "_CompilerConfigDict = TypedDict(\n"
                    '    "_CompilerConfigDict",\n'
                    '    {"rust": _CompilerConfigDictValue},\n'
                    ")\n_MachineInformationDict",
                ),
                (
                    '        "build": _MachineInformationDictValue,\n'
                    '        "cross-compiled": NotRequired[L[True]],\n',
                    '        "target": NotRequired[_MachineInformationDictValue],\n'
                    '        "build": NotRequired[_MachineInformationDictValue],\n',
                ),
                (
                    '    family: str\n    endian: L["little", "big"]\n',
                    '    family: NotRequired[str]\n    endian: NotRequired[L["little", "big"]]\n',
                ),
                (
                    '        "include directory": str,\n[...]\n    },\n)\n\nclass _BuildDependenciesDict',
                    "    },\n)\n\nclass _BuildDependenciesDict",
                ),
            ],
        },
    ),
    Change(
        "NumPy gives advice about its installation when its extension modules cannot be "
        "imported. Here `_native` says what is wrong.",
        {
            "_core/__init__.py": [
                (
                    "except ImportError as exc:\n    import sys\n"
                    "[...]\n"
                    "    raise ImportError(msg) from exc\n",
                    "",
                )
            ]
        },
    ),
    Change(
        "`load` can read the object arrays in files written by NumPy, which refer to the package `numpy`.",
        {
            "lib/_format_impl.py": [
                (
                    "from numpy._utils import set_module\n",
                    "from numpy._utils import set_module\nfrom numpy.lib import _pickle_compat\n",
                ),
                (
                    "            array = pickle.load(fp, **pickle_kwargs)\n",
                    "            array = _pickle_compat.load(fp, **pickle_kwargs)\n",
                ),
            ],
            "lib/_npyio_impl.py": [
                ("from . import format\n", "from . import _pickle_compat, format\n"),
                (
                    "                return pickle.load(fid, **pickle_kwargs)\n",
                    "                return _pickle_compat.load(fid, **pickle_kwargs)\n",
                ),
            ],
        },
    ),
    Change(
        "The tests are not part of the package, and `test` says so.",
        {
            "_pytesttester.py": [
                (
                    "        # setup the pytest arguments\n",
                    "        if tests is None and not os.path.isdir(\n"
                    '                os.path.join(module_path, "tests")):\n'
                    "            raise RuntimeError(\n"
                    '                f"the tests of {self.module_name} are not installed. A source "\n'
                    '                "checkout of rustynumpy creates them with "\n'
                    "                \"'python tools/numpy_tests.py prepare'\")\n\n"
                    "        # setup the pytest arguments\n",
                )
            ]
        },
    ),
]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_source_option(parser)
    parser.add_argument("--package", default=PACKAGE, help="the name to give the package")
    parser.add_argument("--output", type=Path, help="where to write it (default: python/PACKAGE)")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="change nothing, fail if anything would change")
    action.add_argument("--diff", action="store_true", help="show the changes other than renaming")
    action.add_argument("--audit", action="store_true", help="show what was decided about every string")
    options = parser.parse_args()
    if options.diff or options.audit:
        # One may want to see only the beginning.
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    source = find_source(options.source)
    output = options.output or ROOT / "python" / options.package

    if options.diff:
        sys.stdout.writelines(changes_as_diff(source))
        return
    renamer = Renamer(options.package)
    files = {output / name: content for name, content in generate(source, renamer).items()}
    if options.audit:
        print_audit(renamer)
        return
    if output == PACKAGE_DIRECTORY:
        for name, original in LICENSES.items():
            files[ROOT / "LICENSES" / name] = (source / original).read_bytes()
        files[ROOT / "LICENSES" / "notices.txt"] = collect_notices(source).encode()
    else:
        for name in OWN_FILES:
            files[output / name] = (PACKAGE_DIRECTORY / name).read_bytes()

    changed = [path for path, content in files.items() if not path.exists() or path.read_bytes() != content]
    unknown = [path for path in written_files(output) if path not in files]
    if output == PACKAGE_DIRECTORY:
        unknown = [path for path in unknown if path.relative_to(output).as_posix() not in OWN_FILES]
    for path in unknown:
        print(f"{shown(path)}: not generated by this script, delete it if it is a leftover")
    if options.check:
        for path in changed:
            print(f"{shown(path)}: differs from what tools/vendor_numpy.py generates")
        sys.exit(1 if changed or unknown else 0)
    for path in changed:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(files[path])
    print(f"{shown(output)}: {len(files)} files, {len(changed)} changed")


# The source of NumPy ---------------------------------------------------------


def add_source_option(parser):
    parser.add_argument(
        "--source",
        type=Path,
        metavar="DIR",
        help=f"an unpacked {SDIST} (default: download it into third_party/)",
    )


def find_source(directory=None):
    """Returns the directory of NumPy's source, which is downloaded if none is given."""
    if directory is None:
        directory = DOWNLOADS / SDIST.removesuffix(".tar.gz")
        if not directory.exists():
            unpack(download(), directory)
    version = (directory / "numpy" / "version.py").read_text(encoding="utf-8")
    if f'version = "{NUMPY_VERSION}"' not in version:
        sys.exit(f"{directory} does not contain NumPy {NUMPY_VERSION}")
    return directory


def download():
    """Returns the path of the source distribution, whose checksum is verified."""
    archive = DOWNLOADS / SDIST
    if archive.exists():
        content = archive.read_bytes()
    else:
        print(f"downloading {SDIST_URL}")
        with urllib.request.urlopen(SDIST_URL) as response:
            content = response.read()
    if hashlib.sha256(content).hexdigest() != SDIST_SHA256:
        sys.exit(f"{shown(archive)} does not have the checksum {SDIST_SHA256}")
    if not archive.exists():
        archive.parent.mkdir(exist_ok=True)
        archive.write_bytes(content)
    return archive


def unpack(archive, directory):
    # Under another name first, so that an interrupted run leaves no half of it.
    partial = directory.with_name(directory.name + ".partial")
    with tarfile.open(archive) as content:
        content.extractall(partial, filter="data")
    os.rename(partial / directory.name, directory)
    partial.rmdir()


# Generating the package ------------------------------------------------------


def config_header(template):
    """Use the extension's target, even when a wheel is cross-compiled."""
    # The project supports 64-bit interpreters. numpyconfig.h handles the
    # two architectures of an Apple universal build independently.
    values = {
        "SHORT": 2,
        "INT": 4,
        "FLOAT": 4,
        "COMPLEX_FLOAT": 8,
        "DOUBLE": 8,
        "COMPLEX_DOUBLE": 16,
        "PY_INTPTR_T": 8,
        "INTP": 8,
        "UINTP": 8,
        "PY_LONG_LONG": 8,
        "LONGLONG": 8,
    }
    defines = {"NPY_SIZEOF_" + key: f"#define NPY_SIZEOF_{key} {value}" for key, value in values.items()}
    for key, windows, unix in (
        ("NPY_SIZEOF_LONG", 4, 8),
        ("NPY_SIZEOF_WCHAR_T", 2, 4),
        # The MSVC CRT's off_t is 32-bit. NumPy's npy_off_t is a
        # separate 64-bit type used by npy_fseek and npy_ftell.
        ("NPY_SIZEOF_OFF_T", 4, 8),
        ("NPY_VISIBILITY_HIDDEN", "", '__attribute__((visibility("hidden")))'),
    ):
        defines[key] = f"#ifdef _WIN32\n#define {key} {windows}\n#else\n#define {key} {unix}\n#endif".replace(
            " \n", "\n"
        )
    for key, factor in [("LONGDOUBLE", 1), ("COMPLEX_LONGDOUBLE", 2)]:
        name = "NPY_SIZEOF_" + key
        defines[name] = (
            "#if !defined(_WIN32) && (defined(__x86_64__) || "
            "(defined(__aarch64__) && defined(__linux__)))\n"
            f"#define {name} {16 * factor}\n#else\n#define {name} {8 * factor}\n#endif"
        )
    defines.update(
        {
            "NPY_HAVE_ENDIAN_H": "#ifdef __linux__\n#define NPY_HAVE_ENDIAN_H 1\n#endif",
            "NPY_NO_SMP": "#define NPY_NO_SMP 0",
            "NPY_ABI_VERSION": "#define NPY_ABI_VERSION 0x02000000",
            "NPY_API_VERSION": "#define NPY_API_VERSION 0x00000016",
        }
    )
    return re.sub(r"^#mesondefine (\w+)$", lambda m: defines[m[1]], template, flags=re.MULTILINE)


def development_files(source, package):
    """Ship the same installed headers and Cython declarations as NumPy.

    Use the original versioned API definitions and generators. Generated
    table initializers are for building NumPy itself. The Rust extension
    sets up both tables in capi.rs, so install just the headers.
    """
    core = source / "numpy" / "_core"
    include = core / "include" / "numpy"
    root = "_core/include/numpy/"
    files = {root + path.name: path.read_bytes() for path in sorted(include.glob("*.h"))}
    files[root + "_numpyconfig.h"] = config_header(read(include / "_numpyconfig.h.in")).encode()
    # random/_common.pxd declares C functions from this relative path.
    files["_core/include/include/aligned_malloc.h"] = (
        core.parent / "random/include/aligned_malloc.h"
    ).read_bytes()
    for subdirectory in ("random", "libdivide"):
        for path in sorted((include / subdirectory).iterdir()):
            if path.suffix in {".h", ".txt"}:
                files[root + "random/" + path.name] = path.read_bytes()
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp).resolve()
        generated = work / "__umath_generated.c"
        for tool, args in (
            ("generate_umath", ["-o", generated]),
            ("generate_numpy_api", ["-o", work, "--ignore", generated]),
            ("generate_ufunc_api", ["-o", work]),
        ):
            subprocess.run(
                [sys.executable, "-B", "-m", "code_generators." + tool, *args], cwd=core, check=True
            )
        # NumPy's generators write native newlines. Read the three
        # generated files as text so Windows produces the same bytes.
        for name in ("__multiarray_api.h", "__ufunc_api.h"):
            contents = (work / name).read_text(encoding="utf-8").replace('"numpy.', f'"{package}.')
            files[root + name] = contents.encode()
        bounded = work / "_bounded_integers.pxd"
        subprocess.run(
            [
                sys.executable,
                "-B",
                core.parent / "_build_utils/tempita.py",
                core.parent / "random/_bounded_integers.pxd.in",
                "-o",
                bounded,
            ],
            check=True,
        )
        for path in [
            *sorted(core.parent.glob("*.pxd")),
            *sorted((core.parent / "random").glob("*.pxd")),
            bounded,
        ]:
            # Cython uses the module name for imports and external classes.
            # The public #include paths are always numpy/*.h.
            source_text = path.read_text(encoding="utf-8") if path == bounded else read(path)
            text = re.sub(r"(?m)(\b(?:c?import|from|ctypedef class) )numpy\b", rf"\g<1>{package}", source_text)
            name = path.name if path.parent == core.parent else "random/" + path.name
            files[name] = text.encode()
    examples = core.parent / "random/_examples/cython"
    for path in sorted(examples.iterdir()):
        if path.suffix == ".pyx" or path.name == "meson.build":
            text = re.sub(r"\bnumpy\b", package, read(path))
            files["random/_examples/cython/" + path.name] = text.encode()
    files["_core/lib/pkgconfig/numpy.pc"] = (
        "prefix=${pcfiledir}/../..\nincludedir=${prefix}/include\n\n"
        f"Name: {package}\nDescription: NumPy C headers supplied by rustynumpy\nVersion: {NUMPY_VERSION}\n"
        "Cflags: -I${includedir}\n"
    ).encode()
    for name in ("src/fortranobject.c", "src/fortranobject.h", "_backends/meson.build.template"):
        path = core.parent / "f2py" / name
        contents = read(path)
        if name.endswith(".template"):
            contents = re.sub(r"\bnumpy\b", package, contents)
        files["f2py/" + name] = contents.encode()
    return files


def generate(source, renamer):
    """Returns the content of each file of the package by its name."""
    files = {}
    for name, path in upstream_files(source):
        if path.suffix == ".typed":
            files[name] = path.read_bytes()
            continue
        text = renamer.source(apply_changes(CHANGES, name, read(path)), name)
        check_syntax(text, name)
        files[name] = text.encode()
    for name in NATIVE_MODULES:
        files[f"{name}.py"] = PLACEHOLDER.format(package=renamer.package).encode()
    files.update(development_files(source, renamer.package))
    files["VENDORED.md"] = describe_origin(renamer.package).encode()
    return files


def upstream_files(source):
    """Yields the name in the package and the path of each file to take over."""
    directory = source / "numpy"
    yield "__config__.py", directory / "__config__.py.in"
    for path in sorted(directory.rglob("*")):
        name = path.relative_to(directory).as_posix()
        if path.suffix in (".py", ".pyi", ".typed") and not is_excluded(name) and not is_test(name):
            yield name, path


def is_excluded(name):
    return name in EXCLUDED or any(name.startswith(entry) for entry in EXCLUDED if entry.endswith("/"))


def is_test(name):
    return name == "conftest.py" or "tests" in name.split("/")[:-1]


def read(path):
    with open(path, encoding="utf-8", newline="") as file:
        return file.read()


def apply_changes(changes, name, text):
    """Makes the changes to the file called `name`, whose content is `text`."""
    for change in changes:
        for old, new in change.edits.get(name, ()):
            first, gap, last = old.partition("[...]\n")
            start = text.find(first)
            if start < 0 or text.find(first, start + 1) >= 0:
                sys.exit(f"{name}: this should occur exactly once, for the change {change.why!r}:\n{first}")
            end = start + len(first)
            if gap:
                end = text.index(last, end) + len(last)
            text = text[:start] + new.replace("@PORT_VERSION@", port_version()) + text[end:]
    return text


def port_version():
    """Returns the version of this project, which Cargo.toml defines."""
    with open(ROOT / "Cargo.toml", "rb") as file:
        return tomllib.load(file)["workspace"]["package"]["version"]


def collect_notices(source):
    """Returns the text of LICENSES/notices.txt."""
    parts = [
        "Some of NumPy's source files contain code from elsewhere, about which they say the\n"
        "following. The licence of CPython is in CPython.txt.\n"
    ]
    for name, first, last in NOTICES:
        lines = read(source / "numpy" / name).splitlines()
        start = next(index for index, line in enumerate(lines) if first in line)
        end = next(index for index in range(start, len(lines)) if last in lines[index])
        notice = [re.sub(r"^ ?/?\* ?| \*/$", "", line) for line in lines[start : end + 1]]
        parts.append("\n".join([f"numpy/{name}", "-" * len(f"numpy/{name}"), "", *notice, ""]))
    return "\n\n".join(parts)


def check_syntax(text, name):
    compile(text, name, "exec", dont_inherit=True)


def written_files(output):
    """Lists the files in `output` that this script may have written."""
    for path in sorted(output.rglob("*")):
        name = path.relative_to(output).as_posix()
        if path.suffix in (
            ".py",
            ".pyi",
            ".typed",
            ".md",
            ".pxd",
            ".h",
            ".c",
            ".pc",
            ".template",
            ".pyx",
            ".build",
        ) and not is_test(name):
            yield path


def shown(path):
    return path.relative_to(ROOT) if path.is_relative_to(ROOT) else path


# Describing it ---------------------------------------------------------------


def changes_as_diff(source):
    for name, path in upstream_files(source):
        before = read(path)
        after = apply_changes(CHANGES, name, before)
        yield from difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            f"a/numpy/{path.relative_to(source / 'numpy').as_posix()}",
            f"b/{PACKAGE}/{name}",
        )


def print_audit(renamer):
    for name, line, before, after in renamer.audit:
        verdict = "kept   " if after is None else "renamed"
        for old, new in zip(before.split("\n"), (after or before).split("\n")):
            if old != new or (after is None and "numpy" in old):
                print(f"{verdict} {name}:{line}: {new.strip()}")


def describe_origin(package):
    """Returns the text of VENDORED.md."""
    changes = [f"- {change.why} ({', '.join(f'`{name}`' for name in change.edits)})" for change in CHANGES]
    excluded = [f"- `{name}`: {why}" for name, why in EXCLUDED.items() if why]
    own = [f"- `{name}` {why}" for name, why in OWN_FILES.items()]
    return f"""\
# Where these files come from

NumPy consists of a core in C and a much larger part in Python. rustynumpy
replaces the core and uses the Python part as it is: this directory contains the
Python files of [NumPy {NUMPY_VERSION}]({SDIST_URL}) under the name `{package}`.
It also contains public headers, Cython declarations and the f2py template
and glue for building third-party modules. The NumPy generators produce
the two public API headers. The Rust extension supplies the tables that
those headers access. The configuration header follows the target ABI
selected by the compiler. Include paths retain the `numpy/` prefix.

They are generated, so do not edit them. To change something, change the list
`CHANGES` in `tools/vendor_numpy.py` and run

    python tools/vendor_numpy.py

It downloads the source distribution (SHA-256 `{SDIST_SHA256}`)
into `third_party/`, unless `--source` names a directory that has it. With
`--check` it only tells whether the files are up to date, and with `--diff` it
shows every change other than the renaming. NumPy's tests are created separately,
by `python tools/numpy_tests.py prepare`.

NumPy is distributed under the BSD 3-Clause licence, which is in
`LICENSES/NumPy.txt`. The other files there are the licences of the software that
NumPy includes.

## Renaming

`tools/rewrite.py` changes references to the package: module names in `import`
statements, the name `numpy` in expressions, strings that are module paths or
contain qualified names such as `numpy.ndarray`, and the examples in docstrings.
Comments, the prose of docstrings, URLs and environment variables such as
`NPY_PROMOTION_STATE` are left as they are.

## Other changes

{chr(10).join(changes)}

## Placeholders

Where NumPy has an extension module, there is a file that puts the submodule of
that name of `{package}._rust` in its place:
{", ".join(f"`{name}`" for name in NATIVE_MODULES)}.

## Left out

{chr(10).join(excluded)}

## Files that are not from NumPy

{chr(10).join(own)}
"""


if __name__ == "__main__":
    main()
