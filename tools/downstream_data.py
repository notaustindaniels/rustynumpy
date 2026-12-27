"""Install upstream test data omitted from wheels in a disposable environment.

Only add missing data files. An existing file with different bytes is an
error. No source or compiled module is taken from the archives.
"""

import argparse
import hashlib
import importlib.metadata
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath

PANDAS = "c00460c6f8607524c07f0b506fb232256e1dded2"  # v3.1.2
MATPLOTLIB = "cec596316640f2b394b8f0daa0ea61a8eae82d017b620b9f202befb972a59ea4"


def put(site, relative, content):
    parts = PurePosixPath(relative).parts
    if (
        not parts
        or parts[0] not in {"pandas", "matplotlib", "mpl_toolkits"}
        or "tests" not in parts
        or ".." in parts
        or "\\" in relative
    ):
        raise ValueError(f"Unexpected test data path {relative}")
    destination = site.joinpath(*parts)
    if not destination.resolve().is_relative_to(site) or destination.suffix in {
        ".py",
        ".pyc",
        ".pyx",
        ".so",
        ".pyd",
        ".pth",
    }:
        raise ValueError(f"Unexpected test data path {relative}")
    destination.parent.mkdir(exist_ok=True, parents=True)
    if destination.exists():
        if destination.read_bytes() != content:
            raise ValueError(f"Conflicting data in {destination}")
        return
    with destination.open("xb") as output:
        output.write(content)


def matplotlib_data(site, cache):
    name = "matplotlib-3.11.2.tar.gz"
    archive = cache / name
    if not archive.exists():
        url = "https://files.pythonhosted.org/packages/source/m/matplotlib/" + name
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != MATPLOTLIB:
            raise ValueError(f"Incorrect archive from {url}")
        archive.write_bytes(data)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != MATPLOTLIB:
        raise ValueError(f"Check the SHA-256 of {archive}")
    count = 0
    with tarfile.open(archive) as source:
        for member in source:
            if not member.isfile():
                continue
            if "/tests/baseline_images/" not in member.name and not (
                "/tests/data/" in member.name and member.name.endswith((".pfb", ".ttf"))
            ):
                continue
            path = PurePosixPath(member.name).relative_to("matplotlib-3.11.2/lib")
            put(site, str(path), source.extractfile(member).read())
            count += 1
    return count


def pandas_data(site, cache):
    # The pandas sdist and the GitHub archive omit test fixtures. Read
    # the release commit's blobs without checking out the source tree.
    repo = cache / "test-data"
    if not repo.exists():
        subprocess.run(["git", "init", "-q", "--bare", repo], check=True)
    git = ["git", "-C", str(repo)]
    if subprocess.run(
        [*git, "cat-file", "-e", PANDAS], stderr=subprocess.DEVNULL, check=False
    ).returncode:
        subprocess.run(
            [
                *git,
                "fetch",
                "--quiet",
                "--no-tags",
                "--depth=1",
                "https://github.com/pandas-dev/pandas.git",
                PANDAS,
            ],
            check=True,
        )
    files = subprocess.check_output(
        [*git, "ls-tree", "-r", "-z", PANDAS, "pandas/tests"]
    )
    count = 0
    with subprocess.Popen(
        [*git, "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as reader:
        for line in files.split(b"\0"):
            if b"/data/" not in line:
                continue
            entry, name = line.split(b"\t", 1)
            mode, kind, oid = entry.split()
            if not mode.startswith(b"100") or kind != b"blob":
                raise ValueError(f"Unexpected entry {entry}")
            reader.stdin.write(oid + b"\n")
            reader.stdin.flush()
            actual, kind, size = reader.stdout.readline().split()
            if actual != oid or kind != b"blob":
                raise ValueError(f"Invalid object for {name!r}")
            content = reader.stdout.read(int(size))
            if reader.stdout.read(1) != b"\n":
                raise ValueError(f"Truncated object for {name!r}")
            put(site, name.decode(), content)
            count += 1
        reader.stdin.close()
    if reader.returncode:
        raise RuntimeError("Failed to read pandas fixtures")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, help="keep downloaded data for another run"
    )
    args = parser.parse_args()
    if sys.prefix == sys.base_prefix:
        parser.error("Run this tool inside the test virtual environment")
    with tempfile.TemporaryDirectory() as temp:
        cache = args.cache or Path(temp)
        cache.mkdir(parents=True, exist_ok=True)
        for package, version, install in (
            ("matplotlib", "3.11.2", matplotlib_data),
            ("pandas", "3.1.2", pandas_data),
        ):
            dist = importlib.metadata.distribution(package)
            site = Path(dist.locate_file("")).resolve()
            if dist.version != version or not site.is_relative_to(
                Path(sys.prefix).resolve()
            ):
                parser.error(
                    f"Install {package}=={version} in this virtual environment first"
                )
            count = install(site, cache)
            if not count:
                raise SystemExit(f"No data files for {package}")
            print(f"{package} {version} has {count} matching test data files")


if __name__ == "__main__":
    main()
