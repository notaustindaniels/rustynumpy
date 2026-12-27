"""Plan a crates.io release. Only a manually dispatched release job can upload."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from release import CRATES, ROOT, check_crates, check_ref, metadata, require

REPOSITORY = "notaustindaniels/rustynumpy"


def registered(name):
    request = Request(
        f"https://crates.io/api/v1/crates/{name}",
        headers={"User-Agent": f"rustynumpy release (https://github.com/{REPOSITORY})"},
    )
    try:
        with urlopen(request, timeout=30) as response:
            return json.load(response)
    except HTTPError as error:
        if error.code != 404:
            raise
        return None


def pending(name, version, archive, info, first):
    """Never skip a name collision or a release with different contents."""
    if info is None:
        require(first, f"{name} is not registered. First releases require an API token.")
        return True
    require(info["crate"]["name"] == name, f"Name collision for {name}")
    for published in info["versions"]:
        if published["num"] != version:
            continue
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        require(
            not published["yanked"] and published["checksum"] == digest,
            f"Conflicting version: {name} {version}",
        )
        return False
    require(not first, f"{name} already belongs to a crates.io project. Check ownership.")
    return True


def plan(directory, version, first):
    result = []
    for i, name in enumerate(CRATES):
        if i:
            time.sleep(1.1)
        archive = directory / f"{name}-{version}.crate"
        if pending(name, version, archive, registered(name), first):
            result.append(name)
        else:
            print(f"{name} {version} already matches the archive")
    return result


def authorize(version, first, env):
    require(env.get("GITHUB_REPOSITORY") == REPOSITORY, "Unexpected release repository")
    require(env.get("GITHUB_EVENT_NAME") == "workflow_dispatch", "Manual dispatch required")
    require(
        env.get("DESTINATION") == ("crates-io-first" if first else "crates-io"),
        "Wrong release mode",
    )
    check_ref(env.get("GITHUB_REF"), version)
    require(env.get("CARGO_REGISTRY_TOKEN"), "Missing crates.io credential")


def upload(names, first):
    # New names have a burst allowance of five, then one every ten minutes.
    # On a resumed run we cannot assume that the allowance has refilled.
    burst = 5 if len(names) == len(CRATES) else 0
    for i, name in enumerate(names):
        if first and i >= burst:
            print(f"Waiting for the next new-crate allowance before {name}", flush=True)
            time.sleep(610)
        # The build job already verified the packages. Do not run build scripts with the token.
        subprocess.run(
            ["cargo", "publish", "--locked", "--registry", "crates-io", "--no-verify", "-p", name],
            cwd=ROOT,
            check=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory with the checked .crate files")
    parser.add_argument("--first", action="store_true", help="First publication of new names")
    parser.add_argument(
        "--publish", action="store_true", help="Upload in the protected release job"
    )
    args = parser.parse_args()
    version = metadata()
    if args.publish:
        authorize(version, args.first, os.environ)
    check_crates(args.directory, version)
    names = plan(args.directory, version, args.first)
    print("Pending in dependency order:", ", ".join(names) or "none", flush=True)
    if args.publish:
        upload(names, args.first)


if __name__ == "__main__":
    main()
