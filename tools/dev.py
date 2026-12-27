#!/usr/bin/env python3
"""Builds the extension module, and runs Python with the package in this checkout.

    python tools/dev.py build                      # compile it, quickly
    python tools/dev.py build --profile release    # compile a fast one
    python tools/dev.py python -c "import rustynumpy as np; print(np.arange(3))"
    python tools/dev.py pytest python/rustynumpy/_core/tests/test_dtype.py -x

The environment variable RUSTYNUMPY_PYTHON has the interpreter to build for and to
run. The default is the one that runs this script. For ``pytest`` it needs the
packages pytest and hypothesis. That command is for looking at single tests;
`numpy_tests.py` runs the whole suite.
"""

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE_DIRECTORY = ROOT / "python" / "rustynumpy"


def main():
    # Everything after these two is for the program to run.
    if sys.argv[1:2] == ["python"]:
        run_python(sys.argv[2:])
    if sys.argv[1:2] == ["pytest"]:
        run_pytest(sys.argv[2:])

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True, metavar="COMMAND")
    commands.add_parser("python", help="run the interpreter with the package on its path")
    commands.add_parser("pytest", help="run pytest as NumPy's tests need it")
    command = commands.add_parser("build", help="compile the extension module and put it in the package")
    command.add_argument("--profile", default="quick", help="the Cargo profile (default: quick)")
    command.add_argument("--target-dir", type=Path, help="where Cargo puts its files")
    command.add_argument("--features", help="Cargo features, separated by commas")
    command.add_argument(
        "--package-dir",
        type=Path,
        default=PACKAGE_DIRECTORY,
        help="the package to put it in (default: python/rustynumpy)",
    )
    options = parser.parse_args()
    build(options.profile, options.target_dir, options.features, options.package_dir)


def interpreter():
    """Returns the path of the interpreter to work with."""
    chosen = os.environ.get("RUSTYNUMPY_PYTHON")
    if chosen:
        return shutil.which(chosen) or sys.exit(f"RUSTYNUMPY_PYTHON: there is no {chosen}")
    return sys.executable


def build(profile, target_directory, features, package_directory):
    command = ["cargo", "build", "--package", "rustynumpy-python", "--profile", profile]
    command += ["--message-format", "json-render-diagnostics"]
    if target_directory:
        command += ["--target-dir", target_directory]
    features = "static-libs," + features if features else "static-libs"
    command += ["--features", features]
    python = interpreter()
    environment = {**os.environ, "PYO3_PYTHON": python}
    cargo = subprocess.run(command, cwd=ROOT, env=environment, stdout=subprocess.PIPE, text=True)
    if cargo.returncode != 0:
        sys.exit(cargo.returncode)
    messages = [json.loads(row) for row in cargo.stdout.splitlines()]
    library = next(
        Path(file)
        for message in messages
        if message["reason"] == "compiler-artifact" and message["target"]["name"] == "_rust"
        for file in message["filenames"]
        if file.endswith((".so", ".dylib", ".dll"))
    )
    generated = next(
        Path(message["out_dir"])
        for message in messages
        if message["reason"] == "build-script-executed" and "rustynumpy-python" in message["package_id"]
    )
    for name, subpackage in [("npymath", "_core"), ("npyrandom", "random")]:
        filename = f"{name}.lib" if os.name == "nt" else f"lib{name}.a"
        local = package_directory / subpackage / "lib" / filename
        local.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(generated / filename, local.with_suffix(".new"))
        os.replace(local.with_suffix(".new"), local)
    query = "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"
    suffix = subprocess.check_output([python, "-c", query], text=True).strip()
    destination = package_directory / f"_rust{suffix}"
    # Under a new inode: the old one may be in use.
    temporary = destination.with_suffix(".new")
    shutil.copyfile(library, temporary)
    os.replace(temporary, destination)
    if (package_directory / "_configtool.py").is_file():
        install_tools(package_directory, python)
    print(f"{destination} ({destination.stat().st_size / 1e6:.1f} MB, profile {profile})")


def install_tools(directory, python):
    """Install metadata and scripts locally, without touching site-packages.

    Activation for a source build is PYTHONPATH=DIR PATH=DIR/.dev-bin:$PATH
    where DIR is the parent of the package. In that environment the ordinary
    names numpy-config and f2py must locate *this build*. The wheel under the
    rustynumpy name installs only its own namespaced commands.
    """
    from vendor_numpy import NUMPY_VERSION, port_version

    package = directory.name
    if package not in ("numpy", "rustynumpy"):
        raise ValueError(f"unsupported development installation name: {package}")
    version = NUMPY_VERSION if package == "numpy" else port_version()
    info = directory.parent / f"{package}-{version}.dist-info"
    info.mkdir(exist_ok=True)
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {package}\nVersion: {version}\n", encoding="utf-8"
    )
    commands = {"numpy-config": f"{package}._configtool", "f2py": f"{package}.f2py.f2py2e"}
    if package == "rustynumpy":
        commands.update({"rustynumpy-config": commands["numpy-config"], "rustynumpy-f2py": commands["f2py"]})
    (info / "entry_points.txt").write_text(
        f"[pkg_config]\n{package} = {package}._core.lib.pkgconfig\n"
        f"[array_api]\n{package} = {package}\n[console_scripts]\n"
        + "".join(f"{name} = {module}:main\n" for name, module in commands.items()),
        encoding="utf-8",
    )
    install_commands(directory.parent / ".dev-bin", commands, python)


def install_commands(bin_dir, commands, python):
    """Make console entry points available on a private PATH."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        from pip._vendor.distlib.scripts import ScriptMaker

        maker = ScriptMaker(None, str(bin_dir))
        maker.executable = python
        maker.clobber = True
        maker.variants = {""}
        for name, module in commands.items():
            maker.make(f"{name} = {module}:main")
    else:
        for name, module in commands.items():
            script = bin_dir / name
            command = f"from {module} import main; main()"
            script.write_text(
                f'#!/bin/sh\nexec {shlex.quote(python)} -c {shlex.quote(command)} "$@"\n', encoding="utf-8"
            )
            script.chmod(0o755)


def run_python(arguments):
    run([interpreter(), *arguments], [ROOT / "python"])


def run_pytest(arguments):
    configuration = PACKAGE_DIRECTORY / "tests" / "suite.ini"
    if not configuration.exists():
        sys.exit("create the tests with 'python tools/numpy_tests.py prepare' first")
    options = ["-c", configuration, "--rootdir", ROOT / "python", "-p", "numpy_alias"]
    # Else pytest does not look for conftest.py above the configuration.
    options += ["--confcutdir", PACKAGE_DIRECTORY]
    os.environ["NUMPY_ALIAS"] = PACKAGE_DIRECTORY.name
    run([interpreter(), "-m", "pytest", *options, *arguments], [ROOT / "python", ROOT / "tools"])


def run(command, path):
    """Replaces this process by `command`, which finds the modules in `path`."""
    path = [*map(str, path), *filter(None, [os.environ.get("PYTHONPATH")])]
    os.environ["PYTHONPATH"] = os.pathsep.join(path)
    command = list(map(str, command))
    if os.name == "nt":
        # `execv` would not wait there.
        sys.exit(subprocess.call(command))
    os.execv(command[0], command)


if __name__ == "__main__":
    main()
