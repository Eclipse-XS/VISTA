"""Resumable, retry-safe HTTP archive downloader with atomic `.part` promotion."""

from __future__ import annotations

import json
import re
import ssl
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from vista.logging import get_logger
from vista.storage.base import md5_file, sha256_file

log = get_logger(__name__)
_CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")
_XZ_MAGIC = b"\xfd7zXZ\x00"


@dataclass(frozen=True)
class DownloadResult:
    local_path: Path
    size_bytes: int
    sha256: str
    md5: str
    resumed_from_bytes: int
    skipped_existing: bool


def download_resumable(
    url: str,
    dest_path: Path,
    *,
    expected_size_bytes: int | None = None,
    expected_etag: str | None = None,
    range_size_bytes: int | None = None,
    max_retries: int = 5,
    chunk_size: int = 1024 * 1024,
    timeout_s: float = 60.0,
) -> DownloadResult:
    """Download a file incrementally with HTTP Range resumption and bounded backoff.

    Never promotes an incomplete file to `dest_path`: writes strictly to
    `<dest_path>.part` and atomically renames only after verifying complete transfer.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    part_metadata = part_path.with_suffix(".part.json")

    def check_archive(path: Path) -> None:
        if dest_path.suffix == ".xz":
            with path.open("rb") as stream:
                if stream.read(len(_XZ_MAGIC)) != _XZ_MAGIC:
                    raise ValueError(f"Invalid XZ signature for {dest_path.name}")

    # Skip if final archive already exists and matches expected size (when known)
    if dest_path.is_file():
        actual = dest_path.stat().st_size
        if expected_size_bytes is None or actual == expected_size_bytes:
            check_archive(dest_path)
            log.info("download_skipped_existing", path=str(dest_path), size_bytes=actual)
            return DownloadResult(
                local_path=dest_path,
                size_bytes=actual,
                sha256=sha256_file(dest_path),
                md5=md5_file(dest_path),
                resumed_from_bytes=0,
                skipped_existing=True,
            )

    last_exc: Exception | None = None
    tls = ssl.create_default_context()
    if expected_etag:
        expected_identity = {"url": url, "etag": expected_etag, "size_bytes": expected_size_bytes}
        try:
            saved_identity = json.loads(part_metadata.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            saved_identity = None
        if saved_identity != expected_identity:
            part_path.unlink(missing_ok=True)
            part_metadata.write_text(json.dumps(expected_identity), encoding="utf-8")
    if part_path.is_file() and expected_size_bytes is not None and part_path.stat().st_size == expected_size_bytes:
        check_archive(part_path)
        part_path.replace(dest_path)
        part_metadata.unlink(missing_ok=True)
        return DownloadResult(
            dest_path, expected_size_bytes, sha256_file(dest_path), md5_file(dest_path),
            expected_size_bytes, False,
        )

    resumed_from = part_path.stat().st_size if part_path.is_file() else 0
    attempt = 0
    while attempt < max_retries:
        attempt += 1
        existing_part_size = part_path.stat().st_size if part_path.is_file() else 0
        headers = {"User-Agent": "VISTA-DE/0.1", "Accept-Encoding": "identity"}
        mode = "wb"
        range_end = None
        if range_size_bytes and expected_size_bytes is not None:
            range_end = min(existing_part_size + range_size_bytes, expected_size_bytes) - 1
        if existing_part_size > 0 or range_end is not None:
            end = "" if range_end is None or range_end < existing_part_size else str(range_end)
            headers["Range"] = f"bytes={existing_part_size}-{end}"
            if expected_etag and not expected_etag.startswith("W/"):
                headers["If-Range"] = expected_etag
            mode = "ab"

        try:
            with httpx.Client(follow_redirects=True, timeout=timeout_s, verify=tls) as client:
                with client.stream("GET", url, headers=headers) as resp:
                    if resp.status_code == 416 and existing_part_size:
                        part_path.unlink(missing_ok=True)
                        resumed_from = 0
                        continue

                    resp.raise_for_status()
                    if expected_etag and resp.headers.get("etag") != expected_etag:
                        raise IOError(f"Source ETag changed for {dest_path.name}")
                    if resp.headers.get("content-encoding", "identity") != "identity":
                        raise IOError(f"Unexpected HTTP content encoding for {dest_path.name}")
                    if resp.status_code == 206:
                        match = _CONTENT_RANGE.fullmatch(resp.headers.get("content-range", ""))
                        if match is None:
                            raise IOError("Missing or malformed Content-Range in resumed response")
                        first, last, size = map(int, match.groups())
                        expected_end = size - 1 if range_end is None else range_end
                        if first != existing_part_size or last != expected_end or not first <= last < size:
                            raise IOError("Partial response does not cover the requested byte range")
                        response_end = last + 1
                    elif resp.status_code == 200:
                        mode = "wb"
                        existing_part_size = 0
                        resumed_from = 0
                        length = resp.headers.get("content-length", "")
                        size = int(length) if length.isdecimal() else expected_size_bytes
                        response_end = size
                    else:
                        raise IOError(f"Unexpected download status: HTTP {resp.status_code}")
                    if expected_size_bytes is not None and size != expected_size_bytes:
                        raise IOError(f"Source size changed: expected {expected_size_bytes}, got {size}")

                    written = existing_part_size
                    with part_path.open(mode) as fh:
                        for chunk in resp.iter_raw(chunk_size=chunk_size):
                            written += len(chunk)
                            if response_end is not None and written > response_end:
                                raise IOError(f"Response would exceed its expected endpoint {response_end}")
                            fh.write(chunk)

                    if response_end is not None and written != response_end:
                        raise IOError(
                            f"Incomplete transfer: wrote {written} bytes, expected {response_end}"
                        )

            if size is not None and written < size:
                attempt = 0
                continue

            try:
                check_archive(part_path)
            except ValueError:
                part_path.unlink()
                raise
            part_path.replace(dest_path)
            part_metadata.unlink(missing_ok=True)
            size = dest_path.stat().st_size
            log.info(
                "download_completed",
                path=str(dest_path),
                size_bytes=size,
                resumed_from_bytes=resumed_from,
            )
            return DownloadResult(
                local_path=dest_path,
                size_bytes=size,
                sha256=sha256_file(dest_path),
                md5=md5_file(dest_path),
                resumed_from_bytes=resumed_from,
                skipped_existing=False,
            )
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            backoff = min(2**attempt, 30)
            log.warning(
                "download_retry",
                url=url,
                attempt=attempt,
                backoff_s=backoff,
                error=str(exc),
            )
            if attempt < max_retries:
                time.sleep(backoff)

    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts: {last_exc}") from last_exc
