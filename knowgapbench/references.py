"""Restore the audited bytes of publicly sourced references."""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

from PIL import Image, ImageOps
import requests

from .data import eligible, reference_path, verified


def _matches(data: bytes, ref: dict) -> bool:
    return len(data) == ref["bytes"] and sha256(data).hexdigest() == ref["sha256"]


def restore(data: bytes, ref: dict) -> bytes:
    """Try the original bytes and the RGB PNG encodings used for the audited images."""
    if _matches(data, ref):
        return data
    if ref["format"] == "PNG":
        with Image.open(BytesIO(data)) as source:
            size = (ref["width"], ref["height"])
            resampling = getattr(Image, "Resampling", Image)
            for optimized in (False, True):
                if optimized:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                elif source.mode in ("RGBA", "LA") or "transparency" in source.info:
                    canvas = Image.new("RGBA", source.size, "white")
                    canvas.alpha_composite(source.convert("RGBA"))
                    image = canvas.convert("RGB")
                else:
                    image = source.convert("RGB")
                if image.size != size:
                    if min(image.size) >= min(size):
                        continue
                    filt = resampling.LANCZOS if optimized else resampling.NEAREST
                    image = image.resize(size, filt)
                buffer = BytesIO()
                image.save(buffer, format="PNG", optimize=optimized)
                candidate = buffer.getvalue()
                if _matches(candidate, ref):
                    return candidate
    raise ValueError("SHA-256 mismatch after reference normalization")


def download(ref: dict, directory: Path, timeout: float,
             verify_only: bool = False, mirror_base: str | None = None) -> str:
    """Avoid publishing partial files, including when a source changes."""
    if not eligible(ref):
        raise ValueError("Reference does not pass the audit")
    path = reference_path(directory, ref)
    if verified(path, ref):
        return "verified"
    if verify_only:
        raise ValueError("Missing file or checksum mismatch")
    url = f"{mirror_base.rstrip('/')}/{path.name}" if mirror_base else ref["source_url"]
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username:
        raise ValueError("Expected a public HTTP or HTTPS URL")
    with requests.get(url, timeout=timeout) as response:
        response.raise_for_status()
        content = restore(response.content, ref)
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, suffix=".partial", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return "downloaded"
