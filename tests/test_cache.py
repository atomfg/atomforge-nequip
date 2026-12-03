"""Host-side tests of the cache: keys, compile-once, concurrency, and the
check of downloaded packages. No model package or torch involved."""

import hashlib
import multiprocessing
from pathlib import Path

import pytest

from atomforge_nequip import cache

INPUTS = {
    "package_sha256": "a" * 64,
    "nequip": "0.19.2",
    "nequip-allegro": "0.8.3",
    "torch": "2.15.0",
    "python": "3.14",
    "system": "Linux",
    "machine": "x86_64",
    "cpu_capability": "AVX512",
    "device": "cuda",
    "cuda_capability": "9.0",
    "cuda": "12.8",
    "mode": "aotinductor",
    "target": "ase",
    "modifiers": [],
}


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv(cache.CACHE_DIR_ENV, str(tmp_path / "cache"))
    return tmp_path / "cache"


def test_cache_dir_follows_the_environment_variable(isolated_cache):
    assert cache.cache_dir() == isolated_cache


def test_cache_dir_default(monkeypatch):
    monkeypatch.delenv(cache.CACHE_DIR_ENV)
    assert cache.cache_dir() == Path.home() / ".atomforge" / "cache" / "nequip"


def test_key_is_deterministic_and_order_free():
    reordered = dict(reversed(list(INPUTS.items())))
    assert cache.compile_key(INPUTS) == cache.compile_key(reordered)


@pytest.mark.parametrize("name", sorted(INPUTS))
def test_key_changes_with_every_input(name):
    changed = {**INPUTS, name: "something else"}
    assert cache.compile_key(changed) != cache.compile_key(INPUTS)


def _write(path: Path, calls: list) -> None:
    calls.append(path)
    path.write_bytes(b"compiled")


def test_compiles_once():
    calls = []
    first = cache.ensure_compiled(INPUTS, lambda path: _write(path, calls))
    second = cache.ensure_compiled(INPUTS, lambda path: _write(path, calls))
    assert first == second
    assert first.read_bytes() == b"compiled"
    assert first.name.endswith(".nequip.pt2")
    assert len(calls) == 1
    # Compiled to a temporary name with the same suffix, then renamed.
    assert calls[0] != first and calls[0].name.endswith(".nequip.pt2")
    assert not calls[0].exists()


def test_inputs_are_recorded_next_to_the_compiled_model():
    import json

    compiled = cache.ensure_compiled(INPUTS, lambda path: _write(path, []))
    recorded = json.loads(compiled.with_suffix(".json").read_text())
    assert recorded == INPUTS


def test_failed_compile_leaves_nothing():
    def fail(path: Path) -> None:
        path.write_bytes(b"partial")
        raise RuntimeError("compiler error")

    with pytest.raises(RuntimeError, match="compiler error"):
        cache.ensure_compiled(INPUTS, fail)
    compiled_dir = cache.compiled_path(cache.compile_key(INPUTS)).parent
    assert [p for p in compiled_dir.iterdir() if not p.name.endswith(".lock")] == []


def _compile_in_process(cache_root: str, counter: str, barrier) -> None:
    import os
    import time

    os.environ[cache.CACHE_DIR_ENV] = cache_root
    barrier.wait()

    def slow(path: Path) -> None:
        with open(counter, "a") as handle:
            handle.write("x")
        time.sleep(0.5)
        path.write_bytes(b"compiled")

    cache.ensure_compiled(INPUTS, slow)


def test_parallel_workers_on_a_cold_cache_compile_once(isolated_cache, tmp_path):
    counter = tmp_path / "counter"
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(3)
    processes = [
        context.Process(
            target=_compile_in_process,
            args=(str(isolated_cache), str(counter), barrier),
        )
        for _ in range(3)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=60)
        assert process.exitcode == 0
    assert counter.read_text() == "x"


def _package(tmp_path: Path, content: bytes) -> tuple[str, str]:
    source = tmp_path / "source.nequip.zip"
    source.write_bytes(content)
    return source.as_uri(), hashlib.sha256(content).hexdigest()


def test_package_is_fetched_once_and_checked(tmp_path):
    url, sha256 = _package(tmp_path, b"package")
    path = cache.fetch_package(url, sha256)
    assert path == cache.package_path(sha256)
    assert path.read_bytes() == b"package"
    Path(url.removeprefix("file://")).unlink()
    assert cache.fetch_package(url, sha256) == path  # from the cache


def test_package_with_another_hash_is_rejected(tmp_path):
    url, _ = _package(tmp_path, b"package")
    pinned = "0" * 64
    with pytest.raises(ValueError, match="not the pinned"):
        cache.fetch_package(url, pinned)
    assert not cache.package_path(pinned).exists()


def test_unpinned_package_is_stored_by_its_hash_and_fetched_once(tmp_path):
    source = tmp_path / "served.nequip.zip"
    source.write_bytes(b"a package")
    url = source.as_uri()
    path, sha256 = cache.fetch_unpinned(url)
    assert sha256 == hashlib.sha256(b"a package").hexdigest()
    assert path == cache.package_path(sha256)
    assert path.read_bytes() == b"a package"
    # Fetched once per URL: a changed file behind the same URL is not
    # downloaded again.
    source.write_bytes(b"changed")
    assert cache.fetch_unpinned(url) == (path, sha256)


def test_unpinned_failed_download_leaves_nothing(tmp_path, isolated_cache):
    with pytest.raises(OSError):
        cache.fetch_unpinned((tmp_path / "missing.nequip.zip").as_uri())
    leftovers = [p for p in isolated_cache.rglob("*") if p.is_file()]
    assert all(p.suffix == ".lock" for p in leftovers)
