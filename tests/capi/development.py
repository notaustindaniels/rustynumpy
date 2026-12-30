"""Build external C, Cython and Fortran consumers on a Unix host.

Run as python tests/capi/development.py DIR where DIR is the build containing
numpy/. A matching CPython wheel of NumPy 2.5.3 must be installed.
"""

import ctypes
import os
import re
import shlex
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(*args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def compile_module(source, include, binary, *libraries):
    run(
        *shlex.split(sysconfig.get_config_var("LDSHARED")),
        "-O1",
        "-fPIC",
        "-I" + str(include),
        "-I" + sysconfig.get_path("include"),
        source,
        *libraries,
        "-lm",
        "-o",
        binary,
    )


def symbols(archive):
    # Only the external names of the public library, excluding the Rust runtime.
    args = ("-gU",) if sys.platform == "darwin" else ("-g", "--defined-only")
    output = subprocess.run(
        ["nm", *args, archive], capture_output=True, text=True, check=False
    )
    # Some system nm versions complain about members that contain no symbols.
    names = set(
        re.findall(
            r"(?m)^[0-9a-fA-F]+\s+T\s+_?((?:random_|npy_)\w+|logfactorial)$",
            output.stdout,
        )
    )
    if not names:
        raise ValueError(f"Could not read {archive}\n{output.stderr[:500]}")
    return names


def libraries(root, folder):
    archives = [root / "random/lib/libnpyrandom.a", root / "_core/lib/libnpymath.a"]
    probe = folder / "libraries.so"
    compile_module(HERE / "libraries.c", root / "_core/include", probe, *archives)
    # Load each library in a fresh process so that symbols cannot interpose.
    samples = subprocess.check_output([sys.executable, __file__, "--samples", probe])
    return [symbols(path) for path in archives], samples


def cython(directory, folder, env, name="random_consumer"):
    source = folder / f"{name}.c"
    run(
        sys.executable,
        "-m",
        "cython",
        "-3",
        "-I",
        directory,
        "-o",
        source,
        HERE / f"{name}.pyx",
        env=env,
    )
    compile_module(source, directory / "numpy/_core/include", folder / f"{name}.so")


def fortran(folder, env):
    source = folder / "scale.f90"
    source.write_text(
        """subroutine scale(x, y, n)
            implicit none
            integer, intent(in) :: n
            real(8), intent(in) :: x(n)
            real(8), intent(out) :: y(n)
            y = 2*x + 1
        end subroutine scale
        """
    )
    run(
        "f2py",
        "-c",
        "-m",
        "probe_fortran",
        source,
        "--backend",
        "meson",
        cwd=folder,
        env=env,
    )
    run(
        sys.executable,
        "-c",
        "import numpy as np, probe_fortran as f; "
        "assert hasattr(np, '__rustynumpy_version__'); "
        "y = f.scale(np.arange(7, dtype='d')[::-2]); "
        "assert type(y) is np.ndarray and y.tolist() == [13., 9., 5., 1.]",
        cwd=folder,
        env=env,
    )


def main(port):
    import numpy as np

    assert np.__version__ == "2.5.3" and not hasattr(np, "__rustynumpy_version__")
    reference = Path(np.__file__).resolve().parents[1]
    port = port.resolve()
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        env = dict(os.environ)
        env["PATH"] = os.pathsep.join(
            [str(port / ".dev-bin"), str(Path(sys.executable).parent), env["PATH"]]
        )
        env["PYTHONPATH"] = str(port)
        include = subprocess.check_output(
            [sys.executable, "-c", "import numpy as np;print(np.get_include())"],
            env=env,
            text=True,
        ).strip()
        assert Path(include).resolve() == port / "numpy/_core/include"
        flags = subprocess.check_output(
            ["numpy-config", "--cflags"], env=env, text=True
        )
        assert flags.strip() == "-I" + include
        results = []
        for name, parent in (("reference", reference), ("port", port)):
            folder = work / name
            folder.mkdir()
            results.append(libraries(parent / "numpy", folder))
            cython(parent, folder, {**env, "PYTHONPATH": str(parent)})
            # Check the wheel ABI with one binary, and our .pxd files too.
            for package in (reference, port):
                module_path = os.pathsep.join(map(str, (folder, package)))
                run(
                    sys.executable,
                    HERE / "random_check.py",
                    env={**env, "PYTHONPATH": module_path},
                )
        (old, reference_samples), (new, port_samples) = results
        for left, right in zip(old, new, strict=True):
            assert left == right, (left - right, right - left)
        assert port_samples == reference_samples
        print("Matched library symbols and seeded draws", list(map(len, new)))
        # _common.pxd needs include/aligned_malloc.h. It is provided in
        # our include directory, but absent from upstream binary wheels.
        # Use our build of this consumer on both runtime implementations.
        cython(port, work, env, "random_calls")
        samples = []
        for package in (reference, port):
            module_path = os.pathsep.join(map(str, (work, package)))
            samples.append(
                subprocess.check_output(
                    [sys.executable, HERE / "capsules.py"],
                    env={**env, "PYTHONPATH": module_path},
                )
            )
        assert samples[0] == samples[1], "Cython exports or seeded draws differ"
        print("Cython random signatures and distribution calls matched")
        fortran(work, env)
        print("Fortran array input and output passed")


if __name__ == "__main__":
    if sys.argv[1] == "--samples":
        sys.exit(ctypes.PyDLL(sys.argv[2]).check())
    main(Path(sys.argv[1]))
