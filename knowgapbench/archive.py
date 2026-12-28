"""Resume, authenticate and unpack the byte-exact reference library."""

from __future__ import annotations

from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sys
import tarfile
from tempfile import NamedTemporaryFile
import time

import requests

from .data import file_hash, reference_path, verified

VERSION = "v1.0.0"
HF_BASE = "https://huggingface.co/datasets/kouzi789/KnowGapBench/resolve/main"
REFERENCE_SOURCES = {
    "hf": f"{HF_BASE}/references",
    "github": f"https://github.com/KOUZIabc/KnowGapBench/releases/download/{VERSION}",
}
MANIFEST = Path(__file__).with_name(f"knowgapbench-references-{VERSION}.manifest.json")
BLOCK = 1024 * 1024


def _progress(message):
    print(message, file=sys.stderr, flush=True)


def _transfer(url, partial, size, timeout):
    offset = partial.stat().st_size if partial.exists() else 0
    if offset >= size:
        offset = 0
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with requests.get(url, stream=True, timeout=timeout, headers=headers) as response:
        response.raise_for_status()
        if response.status_code == 200:
            # A server without range support sent the full file.
            offset = 0
        elif (response.status_code != 206 or
              response.headers.get("Content-Range") != f"bytes {offset}-{size - 1}/{size}"):
            raise ValueError("Unexpected byte range in release response")
        name = partial.name.removesuffix(".partial")
        _progress(f"{name}  {offset:,} / {size:,} bytes")
        last = offset
        with partial.open("ab" if offset else "wb") as dest:
            for block in response.iter_content(BLOCK):
                offset += len(block)
                if offset > size:
                    raise ValueError(f"{name} exceeds its declared size")
                dest.write(block)
                if offset == size or offset - last >= 64 * BLOCK:
                    _progress(f"{name}  {100 * offset / size:5.1f}%  {offset:,} / {size:,} bytes")
                    last = offset
        if offset != size:
            raise requests.ConnectionError(f"Incomplete transfer of {name}")


def fetch_part(part, directory, timeout, base_url):
    name, size, digest = part["name"], part["bytes"], part["sha256"]
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("Invalid release filename")
    path = directory / name
    partial = directory / (name + ".partial")
    if path.is_symlink() or partial.is_symlink():
        raise ValueError(f"Unexpected symlink in download cache for {name}")
    if path.is_file() and path.stat().st_size == size and file_hash(path) == digest:
        _progress(f"{name}  verified in cache")
        return path
    for attempt in range(3):
        try:
            if not partial.exists() or partial.stat().st_size != size:
                _transfer(f"{base_url}/{name}", partial, size, timeout)
            if file_hash(partial) != digest:
                partial.unlink()
                raise ValueError(f"SHA-256 mismatch for {name}. Rerun to download this part again.")
            partial.replace(path)
            return path
        except requests.RequestException as exc:
            if attempt == 2 or (exc.response is not None and exc.response.status_code == 404):
                raise
            _progress(f"Retrying {name} after a transfer error")
            time.sleep(2 ** attempt)
    raise RuntimeError("Download failed")


class _Parts:
    """Sequential file interface for tarfile, including reads spanning part boundaries."""

    def __init__(self, streams):
        self.streams = iter(streams)
        self.current = next(self.streams, None)
        self.digest = sha256()
        self.size = 0

    def read(self, size):
        blocks = []
        while size > 0 and self.current is not None:
            block = self.current.read(size)
            if not block:
                self.current = next(self.streams, None)
                continue
            self.digest.update(block)
            self.size += len(block)
            blocks.append(block)
            size -= len(block)
        return b"".join(blocks)


def _install(source, path, ref):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as dest:
        temporary = Path(dest.name)
        try:
            digest = sha256()
            for block in iter(lambda: source.read(BLOCK), b""):
                digest.update(block)
                dest.write(block)
            if dest.tell() != ref["bytes"] or digest.hexdigest() != ref["sha256"]:
                raise ValueError(f"Image SHA-256 mismatch for {path.name}")
            dest.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def unpack(parts, manifest, catalog, needed):
    """Write only indexed regular files. Never use a tar member as a filesystem path."""
    remaining = set(catalog)
    with ExitStack() as stack:
        data = _Parts([stack.enter_context(part.open("rb")) for part in parts])
        with tarfile.open(fileobj=data, mode="r|", bufsize=BLOCK) as archive:
            for member in archive:
                key = member.name
                if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or key not in remaining:
                    raise ValueError(f"Unexpected or duplicate archive member {key!r}")
                remaining.remove(key)
                ref = catalog[key]
                if member.size != ref["bytes"]:
                    raise ValueError(f"Incorrect image size for {key}")
                if key in needed:
                    with archive.extractfile(member) as source:
                        _install(source, needed[key], ref)
                count = len(catalog) - len(remaining)
                if count % 250 == 0 or not remaining:
                    _progress(f"Checked {count:,} / {len(catalog):,} archive entries")
        # tarfile may stop at the first zero block, before the final record padding.
        while data.read(BLOCK):
            pass
        if data.size != manifest["bytes"] or data.digest.hexdigest() != manifest["sha256"]:
            raise ValueError("Reassembled archive SHA-256 mismatch")
    if remaining:
        raise ValueError(f"Archive is missing {len(remaining)} indexed images")


def pull(benchmarks, targets, directory, timeout, keep_parts=False, source="hf"):
    """Verify existing files and fill only missing or damaged entries from the release."""
    catalog = {}
    for data in benchmarks:
        for ref in data.references.values():
            key = reference_path(Path(data.name), ref).as_posix()
            if key in catalog and catalog[key]["bytes"] != ref["bytes"]:
                raise ValueError(f"Conflicting byte counts for {key}")
            catalog[key] = ref
    needed = {key: path for key, path in targets.items() if not verified(path, catalog[key])}
    if not needed:
        return 0
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest["version"] != VERSION or sum(p["bytes"] for p in manifest["parts"]) != manifest["bytes"]:
        raise ValueError("Invalid release manifest")
    directory.mkdir(parents=True, exist_ok=True)
    parts = [fetch_part(part, directory, timeout, REFERENCE_SOURCES[source]) for part in manifest["parts"]]
    unpack(parts, manifest, catalog, needed)
    if not keep_parts:
        for part in parts:
            part.unlink()
    return len(needed)
