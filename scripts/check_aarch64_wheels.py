#!/usr/bin/env python3
"""
Check that every package in requirements.txt (and its transitive dependencies)
ships a prebuilt wheel for aarch64 Linux (DGX Spark) + a given CPython version.

How it works (no pip resolver, nothing is installed or downloaded):
  1. Walk the dependency tree starting from requirements.txt, using the versions
     installed in the CURRENT environment (falls back to the latest PyPI release
     and its declared requirements for packages that aren't installed). Environment markers are evaluated as
     if on aarch64 Linux.
  2. For each (package, version) ask PyPI's JSON API whether a wheel exists with
     an aarch64 (or platform-independent) tag compatible with the target Python.

    python scripts/check_aarch64_wheels.py [--python 3.12] [--requirements requirements.txt]

Exit code 0 = every package has an aarch64-compatible wheel; 1 = something doesn't.

Notes
- torch / torchvision / nvidia-* / triton are skipped: on the Spark they come from
  the NGC PyTorch container (CUDA build), not PyPI.
- "sdist only" means no wheel: pip would build from source on the Spark, which needs
  compilers in the Dockerfile and may be slow or fail. "no wheel for this Python"
  means wheels exist, but not for the target interpreter.
- The default Python (3.12) should match `python --version` inside the Dockerfile
  base image. The check uses versions from THIS machine; the Spark may resolve newer ones.
"""
import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename

SKIP_PREFIXES = ("torch", "nvidia-", "triton")
AARCH64_ENV = {"platform_machine": "aarch64", "sys_platform": "linux",
               "platform_system": "Linux", "os_name": "posix",
               "platform_python_implementation": "CPython",
               "implementation_name": "cpython"}


def skipped(name):
    return name.startswith(SKIP_PREFIXES)


def read_requirements(path):
    reqs = []
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line and not line.startswith("-"):
            reqs.append(Requirement(line))
    return reqs


_pypi_cache = {}


def pypi_info(name):
    if name not in _pypi_cache:
        _pypi_cache[name] = json.load(urllib.request.urlopen(
            f"https://pypi.org/pypi/{name}/json", timeout=30))["info"]
    return _pypi_cache[name]


def walk(roots, pyver):
    """Return {canonical_name: version}. Uses locally installed versions; for
    packages that aren't installed, uses the latest PyPI release and its declared
    requirements."""
    env = dict(AARCH64_ENV, python_version=pyver, python_full_version=pyver + ".0")
    found, stack = {}, list(roots)
    local_missing = walk.missing = set()
    while stack:
        req = stack.pop()
        name = canonicalize_name(req.name)
        if name in found or skipped(name):
            continue
        try:
            dist = metadata.distribution(req.name)
            version, requires = dist.version, dist.requires or []
        except metadata.PackageNotFoundError:
            try:
                info = pypi_info(name)
            except urllib.error.URLError:
                found[name] = None
                continue
            version, requires = info["version"], info.get("requires_dist") or []
            local_missing.add(name)
        found[name] = version
        for dep in requires:
            d = Requirement(dep)
            if d.marker is not None and not d.marker.evaluate({**env, "extra": ""}):
                continue
            stack.append(d)
    return found


def tag_ok(filename, pyver):
    """Is this wheel usable on aarch64 Linux with CPython `pyver`?"""
    minor = int(pyver.split(".")[1])
    try:
        _, _, _, tags = parse_wheel_filename(filename)
    except Exception:
        return False
    for t in tags:
        plat_ok = t.platform == "any" or t.platform.endswith("aarch64")
        if not plat_ok:
            continue
        py, abi = t.interpreter, t.abi
        if py in (f"cp{pyver.replace('.', '')}", f"py{pyver.replace('.', '')}", "py3", "py2.py3"):
            return True
        m = re.fullmatch(r"cp3(\d+)", py)            # abi3 wheels work on newer Pythons
        if abi == "abi3" and m and int(m.group(1)) <= minor:
            return True
    return False


def check(item, pyver):
    name, version = item
    url = f"https://pypi.org/pypi/{name}/{version}/json" if version else f"https://pypi.org/pypi/{name}/json"
    try:
        data = json.load(urllib.request.urlopen(url, timeout=30))
    except urllib.error.URLError as e:
        return name, version, "error", f"PyPI lookup failed: {e}"
    version = version or data["info"]["version"]
    files = data["urls"]
    wheels = [f["filename"] for f in files if f["packagetype"] == "bdist_wheel"]
    good = [w for w in wheels if tag_ok(w, pyver)]
    if good:
        return name, version, "ok", good[0]
    if not wheels:
        return name, version, "sdist", "no wheels published (source build needed)"
    return name, version, "nowheel", "wheels exist, but none for aarch64 + this Python"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", default="3.12", help="target CPython version")
    ap.add_argument("--requirements", default="requirements.txt")
    args = ap.parse_args()

    if not Path(args.requirements).exists():
        sys.exit(f"{args.requirements} not found")

    pkgs = walk(read_requirements(args.requirements), args.python)
    print(f"Checking {len(pkgs)} packages for aarch64 / CPython {args.python}...")
    if walk.missing:
        print(f"  (not installed locally -> latest PyPI release used: {', '.join(sorted(walk.missing))})")

    with ThreadPoolExecutor(max_workers=12) as ex:
        results = list(ex.map(lambda it: check(it, args.python), sorted(pkgs.items())))

    bad = [r for r in results if r[2] != "ok"]
    for name, ver, status, detail in results:
        icon = "✅" if status == "ok" else "❌"
        print(f"  {icon} {name:<28} {ver:<14} {detail}")

    if bad:
        print(f"\n❌ {len(bad)} package(s) without a usable aarch64 wheel. Options: pin a version "
              "that ships one, get it from the NGC container, or add build tools to the Dockerfile.")
        sys.exit(1)
    print(f"\n✅ All {len(results)} packages have aarch64-compatible wheels "
          "(torch family excluded: provided by the NGC container).")


if __name__ == "__main__":
    main()
