"""Release checks must fail before a registry can be modified."""

import hashlib
import shutil
import subprocess
from urllib.error import HTTPError

import publish_crates
import pytest
import release


def test_real_workspace():
    version = release.metadata()
    release.check_ref(f"refs/tags/v{version}", version)
    assert release.CRATES[-2:] == ("rustynumpy-core", "rustynumpy")


@pytest.mark.parametrize(
    "ref", ["refs/heads/main", "refs/heads/v0.1.0", "refs/tags/v1.0.0", "refs/tags/0.1.0", ""]
)
def test_only_matching_tag(ref):
    with pytest.raises(ValueError, match="requires the tag"):
        release.check_ref(ref, "0.1.0")


@pytest.fixture
def manifests(tmp_path):
    for filename in ["Cargo.toml", "pyproject.toml", "python/rustynumpy/version.py"]:
        file = release.ROOT / filename
        (tmp_path / filename).parent.mkdir(exist_ok=True, parents=True)
        shutil.copy(file, tmp_path / filename)
    for file in (release.ROOT / "crates").glob("*/Cargo.toml"):
        dest = tmp_path / file.relative_to(release.ROOT)
        dest.parent.mkdir(parents=True)
        shutil.copy(file, dest)
    return tmp_path


def test_private_extension_cannot_be_published(manifests):
    path = manifests / "crates/rustynumpy-python/Cargo.toml"
    path.write_text(path.read_text().replace("publish = false", "publish = true"))
    with pytest.raises(ValueError, match="publish setting"):
        release.metadata(manifests)


def test_wrong_internal_pin(manifests):
    path = manifests / "Cargo.toml"
    path.write_text(path.read_text().replace('version = "=', 'version = "^', 1))
    with pytest.raises(ValueError, match="version pin"):
        release.metadata(manifests)


def test_version_drift(manifests):
    (manifests / "python/rustynumpy/version.py").write_text('__rustynumpy_version__ = "9.9.9"')
    with pytest.raises(ValueError, match="Regenerate"):
        release.metadata(manifests)


def test_dependency_order(monkeypatch):
    monkeypatch.setattr(release, "CRATES", tuple(reversed(release.CRATES)))
    with pytest.raises(ValueError, match="must precede"):
        release.metadata()


def test_wheel_set(tmp_path):
    for platform in release.PLATFORMS:
        for abi in release.ABIS:
            (tmp_path / f"rustynumpy-0.1.0-{abi}-{abi}-{platform}.whl").touch()
    (tmp_path / "rustynumpy-0.1.0.tar.gz").touch()
    bad = tmp_path / "rustynumpy-0.1.0-cp313-cp313-linux_x86_64.whl"
    (tmp_path / "rustynumpy-0.1.0-cp313-cp313-manylinux_2_28_x86_64.whl").rename(bad)
    with pytest.raises(ValueError, match="missing.*manylinux.*extra.*linux_x86_64"):
        release.check_python(tmp_path, "0.1.0")


def test_new_or_existing_crate(tmp_path):
    file = tmp_path / "archive"
    file.write_bytes(b"expected")
    args = ("example", "1.2.0", file)
    assert publish_crates.pending(*args, None, first=True)
    with pytest.raises(ValueError, match="not registered"):
        publish_crates.pending(*args, None, first=False)
    info = {"crate": {"name": "example"}, "versions": []}
    assert publish_crates.pending(*args, info, first=False)
    with pytest.raises(ValueError, match="ownership"):
        publish_crates.pending(*args, info, first=True)
    info["versions"].append(
        {"num": "1.2.0", "checksum": hashlib.sha256(b"expected").hexdigest(), "yanked": False}
    )
    assert not publish_crates.pending(*args, info, first=True)
    file.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Conflicting"):
        publish_crates.pending(*args, info, first=True)
    file.write_bytes(b"expected")
    info["versions"][0]["yanked"] = True
    with pytest.raises(ValueError, match="Conflicting"):
        publish_crates.pending(*args, info, first=False)


def test_approval():
    env = {
        "GITHUB_REPOSITORY": publish_crates.REPOSITORY,
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_REF": "refs/tags/v0.1.0",
        "DESTINATION": "crates-io-first",
        "CARGO_REGISTRY_TOKEN": "test",
    }
    publish_crates.authorize("0.1.0", True, env)
    for key in env:
        with pytest.raises(ValueError):
            publish_crates.authorize("0.1.0", True, {**env, key: ""})
    with pytest.raises(ValueError):
        publish_crates.authorize("0.1.0", False, env)


def test_first_upload_is_paced_and_stops_on_error(monkeypatch):
    events = []
    monkeypatch.setattr(publish_crates.time, "sleep", events.append)
    monkeypatch.setattr(
        publish_crates.subprocess, "run", lambda cmd, **kwargs: events.append(cmd[-1])
    )
    names = list(release.CRATES)
    publish_crates.upload(names, first=True)
    assert events[:5] == names[:5]
    assert events[5::2] == [610] * (len(names) - 5)
    assert events[6::2] == names[5:]
    events.clear()
    publish_crates.upload(names[-2:], first=True)
    assert events == [610, names[-2], 610, names[-1]]
    events.clear()

    def fail(cmd, **kwargs):
        events.append(cmd[-1])
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(publish_crates.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        publish_crates.upload(names, first=False)
    assert events == [names[0]]


def test_registry_errors_are_not_free_names(monkeypatch):
    def fail(*args, **kwargs):
        raise HTTPError("test", 429, "Too Many Requests", {}, None)

    monkeypatch.setattr(publish_crates, "urlopen", fail)
    monkeypatch.setattr(release, "urlopen", fail)
    with pytest.raises(HTTPError):
        publish_crates.registered("example")
    with pytest.raises(HTTPError):
        release.check_pypi("0.1.0")
