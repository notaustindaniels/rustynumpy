# Releasing rustynumpy

One workspace version identifies both the PyPI distribution and the Rust
crates. The first release is **0.1.0**. The Python attribute
`__rustynumpy_version__` reports this version. `__version__` reports the NumPy
compatibility target, currently 2.5.3.

## Build without publishing

Push a branch under `release-prep/` or select **Release → Run workflow → build**
in [Actions](https://github.com/notaustindaniels/rustynumpy/actions). The manual
menu becomes available once [release.yml](../.github/workflows/release.yml) is on
the default branch. Branch pushes can only build. Pushing a tag by itself
does not publish anything.

The workflow builds the Python source distribution once. All 12 wheels come
from that archive. Each runner installs its wheel and runs
[the installation checks](../tools/check_install.py) with Python's isolated
mode. The tests exercise arrays, FFTs, random sampling and linear algebra.
On Linux x86-64 with CPython 3.13 the workflow then installs NumPy 2.5.3 and
runs the [recorded comparisons](../tests/differential/cases) against the
installed wheel. This is the reference platform for these cases. See
[platform differences](DEVIATIONS.md#numbers) when testing on Arm64.

| Standard CPython | Platform | Wheel platform tag |
| --- | --- | --- |
| 3.12, 3.13, 3.14 | Linux x86-64 | `manylinux_2_28_x86_64` |
| 3.12, 3.13, 3.14 | Linux Arm64 | `manylinux_2_28_aarch64` |
| 3.12, 3.13, 3.14 | Apple Silicon | `macosx_11_0_arm64` |
| 3.12, 3.13, 3.14 | Windows x86-64 | `win_amd64` |

Cargo checks all features, tests the public crate's examples in its API
documentation, then performs a workspace publication dry run. The
`rustynumpy-python` crate stays private. The other ten crates have exact
version pins between them. The final job checks the file list, metadata,
notices and tags, and runs Twine in strict mode.

Download the **rustynumpy-0.1.0** artifact. It contains `python/`, `crates/`
and `SHA256SUMS`. Verify it from the unpacked directory with
`sha256sum --check SHA256SUMS` or `shasum -a 256 -c SHA256SUMS` on macOS.
The individual intermediate artifacts are for troubleshooting.

### Local checks

Use a clean checkout, CPython 3.13 and the Rust toolchain pinned in
`release.yml`. In a virtual environment on macOS or Linux, the following
commands check a local source install and the Rust packages without uploading.

```sh
python -m pip install maturin==1.17.1 twine==7.0.0 pytest
python -m pytest -q tools/tests/test_release.py
python tools/release.py --check-pypi
maturin sdist --out dist
python -m twine check --strict dist/*.tar.gz
python -m pip install --no-deps --no-cache-dir dist/*.tar.gz
python -I tools/check_install.py "$(python tools/release.py)"
cargo publish --locked --dry-run --workspace --exclude rustynumpy-python --registry crates-io
```

To inspect a complete artifact, use `python tools/release.py --python-dist
PATH/python --crates PATH/crates` from the checkout. Run
`python tools/publish_crates.py PATH/crates --first` to check the first
publication order against the live registry without writing to it.

## Before the first publication

1. Review the changes and the build-only artifact. Merge the approved commit
   to `main` and verify CI there. Only after deciding to release, create and
   push an annotated tag `v0.1.0` at that reviewed commit. Restrict who can
   create or move release tags. The workflow checks the exact tag against
   Cargo and requires its commit to be on the history of `main`.
2. In the repository's [environment settings](https://github.com/notaustindaniels/rustynumpy/settings/environments),
   create environments named `pypi` and `crates-io`. For each, select deployment
   **tags** matching `v*` and add a required reviewer. Choose a reviewer who can
   approve the run under your self-review settings. See
   [GitHub's environment guide](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments).
3. Set up the registry accounts as described below. Keep tokens out of source
   files, terminal history, chat and build logs. Build jobs have no publisher
   credentials.
4. In **Release → Run workflow**, select the tag and one destination per run.
   Review the checked artifact and hashes from that run before approving the
   environment. Each dispatch builds its own candidate from the selected tag.
   The publish jobs run only for explicit manual dispatches in
   `notaustindaniels/rustynumpy`.

### PyPI

Use PyPI's [pending trusted publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
for the first upload. Configure the following fields under
[account publishing](https://pypi.org/manage/account/publishing/).

| Field | Value |
| --- | --- |
| PyPI project | `rustynumpy` |
| Owner | `notaustindaniels` |
| Repository | `rustynumpy` |
| Workflow filename | `release.yml` |
| Environment | `pypi` |

Select **pypi**. The upload job receives a short-lived identity through
[Trusted Publishing](https://docs.pypi.org/trusted-publishers/using-a-publisher/).
It downloads the verified artifact, checks its hashes, and uploads only the
contents of `python/`. No PyPI token belongs in GitHub secrets.

A pending publisher does not reserve the project name. If PyPI already has
the version or an upload stops partway through, compare the registry's
SHA-256 digests to the approved run. Reconcile missing files with that exact
artifact and an authorized maintainer. Do not overwrite an existing file or
assume a fresh build has identical contents.

### crates.io

The [first upload of a crate](https://doc.rust-lang.org/cargo/reference/publishing.html)
requires a verified email address and an API token. Create a short-lived
token that can publish **new** crates, restricted to the intended names
where supported. Store it as `CRATES_IO_INITIAL_TOKEN` only in the
`crates-io` environment. Allow enough time for the first upload.

Select **crates-io-first**. The workflow rebuilds the crate archives for a
byte comparison before authentication. The publisher checks all ten
names and versions before the first write. It then registers the eight
`rnp-*` crates in dependency order, followed by `rustynumpy-core` and
`rustynumpy`. It stops at the first error.

[New crate rate limits](https://crates.io/docs/rate-limits) allow a burst of
five, then one new name every ten minutes. The first run waits 610 seconds
between the remaining uploads, so budget at least 51 minutes after approval.
If interrupted, check the registry and its retry time, then rerun the same
tag. The first-upload mode skips only matching, non-yanked versions. It
paces every remaining upload on a resumed run. A name conflict, a checksum
mismatch or a yanked version needs human review.

Once all ten names exist, revoke the token and remove the environment secret.
Configure [crates.io Trusted Publishing](https://crates.io/docs/trusted-publishing)
on **each** crate for the same owner, repository and `release.yml`, with
environment `crates-io`. Select **crates-io** for later releases. This mode
requests a temporary token and refuses to create new names.

## After publication

Install the exact release in a fresh environment and run
`python -I tools/check_install.py 0.1.0`. In a fresh Rust project add
`rustynumpy = "=0.1.0"` and run the [Rust example](../crates/rustynumpy/README.md).
Check that all platform files are visible on PyPI and the public crate
has built on docs.rs.

For the next release, update the workspace version and all exact internal pins
in `Cargo.toml`, refresh `Cargo.lock`, and regenerate the vendored files with
`tools/vendor_numpy.py`. Review the Python compatibility target, the Rust
and Python toolchain pins, [PyPI description](PYPI.md), supported wheel
matrix, and release notes together.
