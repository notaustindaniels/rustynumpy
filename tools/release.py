"""Check the release version and inspect the archives before they leave the build jobs."""

import argparse
import ast
import json
import re
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
# An explicit list keeps an accidental new workspace member out of a release.
# The first upload of each name must follow its dependencies.
CRATES = (
    "rnp-datetime",
    "rnp-math",
    "rnp-random",
    "rnp-text",
    "rnp-fft",
    "rnp-format",
    "rnp-linalg",
    "rnp-sort",
    "rustynumpy-core",
    "rustynumpy",
)
EXTENSION = "rustynumpy-python"
ABIS = ("cp312", "cp313", "cp314")
PLATFORMS = ("manylinux_2_28_x86_64", "manylinux_2_28_aarch64", "macosx_11_0_arm64", "win_amd64")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metadata(root=ROOT):
    workspace = tomllib.loads((root / "Cargo.toml").read_text())["workspace"]
    version = workspace["package"]["version"]
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    require(
        project["name"] == "rustynumpy" and "version" in project["dynamic"],
        "PyPI name or version source changed",
    )
    require(re.fullmatch(r"[0-9]+[.][0-9]+[.][0-9]+", version), "Expected a stable X.Y.Z version")
    version_file = root / "python/rustynumpy/version.py"
    values = [
        ast.literal_eval(stmt.value)
        for stmt in ast.parse(version_file.read_text()).body
        if isinstance(stmt, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "__rustynumpy_version__" for t in stmt.targets)
    ]
    require(values == [version], "Regenerate the vendored package with tools/vendor_numpy.py")
    members = {}
    for manifest in (root / "crates").glob("*/Cargo.toml"):
        crate = tomllib.loads(manifest.read_text())
        name = crate["package"]["name"]
        require(name == manifest.parent.name, f"Unexpected crate directory for {name}")
        require(
            crate["package"]["version"] == {"workspace": True},
            f"{name} must inherit the workspace version",
        )
        require(
            crate["package"].get("publish", True) is (name != EXTENSION),
            f"Check publish setting for {name}",
        )
        members[name] = crate
    require(
        set(members) == set(CRATES) | {EXTENSION},
        "Review the list of crates and their publication order",
    )
    dependencies = workspace["dependencies"]
    for i, name in enumerate((*CRATES, EXTENSION)):
        for dep, spec in members[name].get("dependencies", {}).items():
            if dep in members:
                require(dep in CRATES[:i], f"{dep} must precede {name}")
                require(
                    spec.get("workspace") is True, f"{name} must use workspace dependency {dep}"
                )
                require(
                    dependencies[dep]["version"] == f"={version}", f"Update the {dep} version pin"
                )
    return version


def check_ref(ref, version):
    require(ref == f"refs/tags/v{version}", f"Publication requires the tag v{version}, got {ref!r}")


def check_pypi(version):
    """Refuse to overwrite or silently mix a previous upload with this run."""
    url = f"https://pypi.org/pypi/rustynumpy/{version}/json"
    try:
        with urlopen(url, timeout=30) as response:
            json.load(response)
    except HTTPError as error:
        if error.code == 404:
            return
        raise
    raise ValueError(
        f"PyPI already has rustynumpy {version}. Review existing files before retrying."
    )


def check_files(directory, expected):
    actual = {p.name for p in directory.iterdir()}
    require(
        actual == expected,
        f"{directory}: missing {sorted(expected - actual)}, extra {sorted(actual - expected)}",
    )


def licenses():
    return [ROOT / "LICENSE", *sorted((ROOT / "LICENSES").glob("*"))]


def check_notices(read):
    for notice in licenses():
        name = notice.relative_to(ROOT).as_posix()
        require(read(name) == notice.read_bytes(), f"Missing or changed notice {name}")


def check_metadata(raw, version):
    msg = BytesParser().parsebytes(raw)
    require(
        msg["Name"] == "rustynumpy" and msg["Version"] == version,
        "Wrong Python distribution name or version",
    )
    require(msg["Requires-Python"] == ">=3.12", "Check supported Python versions")
    require(msg["License-Expression"], "Missing license expression")
    require(not msg.get_all("Requires-Dist"), "Review new runtime dependencies")


def check_python(directory, version):
    stem = f"rustynumpy-{version}"
    wheels = {f"{stem}-{abi}-{abi}-{platform}.whl" for abi in ABIS for platform in PLATFORMS}
    check_files(directory, wheels | {stem + ".tar.gz"})
    with tarfile.open(directory / (stem + ".tar.gz")) as archive:

        def read(name):
            return archive.extractfile(f"{stem}/{name}").read()

        check_metadata(read("PKG-INFO"), version)
        check_notices(read)
        for name in (
            "Cargo.toml",
            "Cargo.lock",
            "pyproject.toml",
            "docs/PYPI.md",
            "python/rustynumpy/py.typed",
        ):
            read(name)
        for name in (*CRATES[:-1], EXTENSION):
            read(f"crates/{name}/Cargo.toml")
            read(f"crates/{name}/src/lib.rs")
        require(
            not any(n.endswith((".so", ".pyd", ".dylib", ".pyc")) for n in archive.getnames()),
            "Binary in sdist",
        )
    for name in sorted(wheels):
        with zipfile.ZipFile(directory / name) as wheel:
            require(wheel.testzip() is None, f"Invalid zip file {name}")
            info = f"{stem}.dist-info/"
            check_metadata(wheel.read(info + "METADATA"), version)
            check_notices(lambda path, prefix=info: wheel.read(prefix + "licenses/" + path))
            files = wheel.namelist()
            require(len(files) == len(set(files)), f"Duplicate paths in {name}")
            require(
                b"rustynumpy=rustynumpy" in wheel.read(info + "entry_points.txt"),
                "Missing array API entry point",
            )
            wheel.read("rustynumpy/py.typed")
            wheel.read("rustynumpy/__init__.py")
            modules = [
                n
                for n in files
                if n.startswith("rustynumpy/_rust.") and n.endswith((".so", ".pyd"))
            ]
            require(len(modules) == 1, f"Expected one native module in {name}")
            require(
                all(n.startswith(("rustynumpy/", info)) for n in files),
                f"Unexpected top-level package in {name}",
            )
            require(
                not any("/tests/" in n or n.endswith(".pyc") for n in files),
                f"Build residue in {name}",
            )
            tag = name.removeprefix(stem + "-").removesuffix(".whl")
            require(
                f"Tag: {tag}" in wheel.read(info + "WHEEL").decode().splitlines(),
                f"Inconsistent tags in {name}",
            )
    print(f"Verified {len(wheels)} wheels and the source distribution for {version}")


def check_crates(directory, version):
    names = {f"{name}-{version}.crate" for name in CRATES}
    check_files(directory, names)
    for i, name in enumerate(CRATES):
        stem = f"{name}-{version}"
        with tarfile.open(directory / (stem + ".crate")) as archive:

            def read(path, prefix=stem):
                return archive.extractfile(f"{prefix}/{path}").read()

            manifest = tomllib.loads(read("Cargo.toml").decode())
            pkg = manifest["package"]
            require(
                pkg["name"] == name and pkg["version"] == version,
                f"Wrong crate metadata for {name}",
            )
            require(
                pkg["license"] and pkg["repository"] and read(pkg["readme"]),
                f"Incomplete metadata for {name}",
            )
            check_notices(read)
            for dep, spec in manifest.get("dependencies", {}).items():
                require("path" not in spec, f"Local dependency {dep} in {name}")
                if dep in CRATES:
                    require(
                        dep in CRATES[:i] and spec["version"] == f"={version}",
                        f"Check {dep} dependency in {name}",
                    )
    print(f"Verified {len(CRATES)} crates for {version}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publishing-ref", help="Full Git ref for an explicitly requested upload")
    parser.add_argument(
        "--check-pypi", action="store_true", help="Check for an existing release of this version"
    )
    parser.add_argument("--python-dist", type=Path)
    parser.add_argument("--crates", type=Path)
    args = parser.parse_args()
    version = metadata()
    if args.publishing_ref is not None:
        check_ref(args.publishing_ref, version)
    if args.check_pypi:
        check_pypi(version)
    if args.python_dist:
        check_python(args.python_dist, version)
    if args.crates:
        check_crates(args.crates, version)
    print(version)


if __name__ == "__main__":
    main()
