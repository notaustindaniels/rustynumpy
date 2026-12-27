"""Workspace and package contents checks."""

import shutil

import check_packages
import pytest


def test_real_workspace():
    assert check_packages.metadata()
    assert check_packages.CRATES[-2:] == ("rustynumpy-core", "rustynumpy")


@pytest.fixture
def manifests(tmp_path):
    for filename in ["Cargo.toml", "pyproject.toml", "python/rustynumpy/version.py"]:
        file = check_packages.ROOT / filename
        (tmp_path / filename).parent.mkdir(exist_ok=True, parents=True)
        shutil.copy(file, tmp_path / filename)
    for file in (check_packages.ROOT / "crates").glob("*/Cargo.toml"):
        dest = tmp_path / file.relative_to(check_packages.ROOT)
        dest.parent.mkdir(parents=True)
        shutil.copy(file, dest)
    return tmp_path


def test_private_extension_cannot_be_published(manifests):
    path = manifests / "crates/rustynumpy-python/Cargo.toml"
    path.write_text(path.read_text().replace("publish = false", "publish = true"))
    with pytest.raises(ValueError, match="publish setting"):
        check_packages.metadata(manifests)


def test_wrong_internal_pin(manifests):
    path = manifests / "Cargo.toml"
    path.write_text(path.read_text().replace('version = "=', 'version = "^', 1))
    with pytest.raises(ValueError, match="version pin"):
        check_packages.metadata(manifests)


def test_version_drift(manifests):
    (manifests / "python/rustynumpy/version.py").write_text(
        '__rustynumpy_version__ = "9.9.9"'
    )
    with pytest.raises(ValueError, match="Regenerate"):
        check_packages.metadata(manifests)


def test_dependency_order(monkeypatch):
    monkeypatch.setattr(
        check_packages, "CRATES", tuple(reversed(check_packages.CRATES))
    )
    with pytest.raises(ValueError, match="must precede"):
        check_packages.metadata()


def test_wheel_set(tmp_path):
    for platform in check_packages.PLATFORMS:
        for abi in check_packages.ABIS:
            (tmp_path / f"rustynumpy-0.1.0-{abi}-{abi}-{platform}.whl").touch()
    (tmp_path / "rustynumpy-0.1.0.tar.gz").touch()
    bad = tmp_path / "rustynumpy-0.1.0-cp313-cp313-linux_x86_64.whl"
    (tmp_path / "rustynumpy-0.1.0-cp313-cp313-manylinux_2_28_x86_64.whl").rename(bad)
    with pytest.raises(ValueError, match="missing.*manylinux.*extra.*linux_x86_64"):
        check_packages.check_python(tmp_path, "0.1.0")
