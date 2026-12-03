"""The plugin's cache: downloaded model packages and compiled models.

Packages are stored by their sha256 and checked against it after download.
Compiled models are stored by a key, the hash of everything that determines
the compiled file (package hash, versions, device, compile options); the
worker collects those inputs. Each entry is written to a temporary file and
renamed into place under a lock, so parallel workers download or compile
once and never read a partial file.

Pure Python apart from filelock, which is imported where it is used (the
worker environment lists it), so the logic can be tested on the host.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path

CACHE_DIR_ENV = "ATOMFORGE_NEQUIP_CACHE_DIR"
_CHUNK = 1 << 20


def cache_dir() -> Path:
    """``$ATOMFORGE_NEQUIP_CACHE_DIR``, or ``~/.atomforge/cache/nequip``."""
    configured = os.environ.get(CACHE_DIR_ENV)
    if configured:
        return Path(configured).expanduser().absolute()
    return Path.home() / ".atomforge" / "cache" / "nequip"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def compile_key(inputs: Mapping[str, object]) -> str:
    """The cache key of a compiled model: the sha256 of its inputs as
    canonical JSON."""
    canonical = json.dumps(dict(inputs), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def package_path(sha256: str) -> Path:
    return cache_dir() / "packages" / f"{sha256}.nequip.zip"


def compiled_path(key: str) -> Path:
    # nequip-compile requires the .nequip.pt2 extension for AOTInductor.
    return cache_dir() / "compiled" / f"{key}.nequip.pt2"


def _lock(path: Path):
    from filelock import FileLock

    path.parent.mkdir(parents=True, exist_ok=True)
    return FileLock(str(path) + ".lock")


def _temporary(path: Path) -> Path:
    # Same directory, so the rename is atomic; same suffixes, which
    # nequip-compile checks.
    return path.with_name(f".tmp-{os.getpid()}-{path.name}")


def fetch_package(url: str, sha256: str) -> Path:
    """The package at ``url``, downloaded once into the cache and checked
    against ``sha256``. A mismatch is an error and leaves nothing behind."""
    target = package_path(sha256)
    if target.exists():
        return target
    with _lock(target):
        if target.exists():
            return target
        temporary = _temporary(target)
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "atomforge-nequip"}
            )
            with (
                urllib.request.urlopen(request, timeout=600) as response,
                temporary.open("wb") as handle,
            ):
                shutil.copyfileobj(response, handle, _CHUNK)
            actual = file_sha256(temporary)
            if actual != sha256:
                raise ValueError(
                    f"the package downloaded from {url} has sha256 {actual}, "
                    f"not the pinned {sha256}"
                )
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return target


def _url_record(url: str) -> Path:
    return cache_dir() / "urls" / f"{hashlib.sha256(url.encode()).hexdigest()}.json"


def fetch_unpinned(url: str) -> tuple[Path, str]:
    """The package at ``url`` and its sha256, for the ``latest`` profile,
    which takes whatever file the URL serves. Downloaded once per URL (the
    Zenodo files nequip.net resolves to are versioned), stored by its hash
    like a pinned package, with a record of which hash the URL gave."""
    record = _url_record(url)
    if record.exists():
        sha256 = json.loads(record.read_text())["sha256"]
        if package_path(sha256).exists():
            return package_path(sha256), sha256
    with _lock(record):
        if record.exists():
            sha256 = json.loads(record.read_text())["sha256"]
            if package_path(sha256).exists():
                return package_path(sha256), sha256
        download = record.with_name(f".tmp-{os.getpid()}-download.nequip.zip")
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "atomforge-nequip"}
            )
            with (
                urllib.request.urlopen(request, timeout=600) as response,
                download.open("wb") as handle,
            ):
                shutil.copyfileobj(response, handle, _CHUNK)
            sha256 = file_sha256(download)
            target = package_path(sha256)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(download, target)
            temporary = _temporary(record)
            temporary.write_text(json.dumps({"url": url, "sha256": sha256}))
            os.replace(temporary, record)
        finally:
            download.unlink(missing_ok=True)
    return package_path(sha256), sha256


def ensure_compiled(
    inputs: Mapping[str, object], compile_to: Callable[[Path], None]
) -> Path:
    """The compiled model for ``inputs``, compiled by ``compile_to(path)`` on
    a cache miss. The inputs are written next to it, for inspection."""
    key = compile_key(inputs)
    target = compiled_path(key)
    if target.exists():
        return target
    with _lock(target):
        if target.exists():
            return target
        temporary = _temporary(target)
        try:
            compile_to(temporary)
            if not temporary.exists():
                raise RuntimeError(f"compiling wrote no file at {temporary}")
            target.with_suffix(".json").write_text(
                json.dumps(dict(inputs), indent=1, sort_keys=True)
            )
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return target
