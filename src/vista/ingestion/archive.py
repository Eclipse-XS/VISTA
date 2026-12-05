"""Stream authorized category archives without materializing all XYZ TIFFs."""

from __future__ import annotations

import hashlib
import lzma
import tarfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from vista.metadata.models import Sample
from vista.storage.base import sha256_file
from vista.storage.budget import LocalCacheBudgetManager
from vista.storage.recovery import (
    MAX_ARCHIVE_MEMBERS,
    MAX_MEMBER_BYTES,
    ArchiveSecurityError,
    safe_extract_tar_member,
    validate_archive_member_path,
)

SPLITS = ("train", "validation", "test")
MODALITY_EXTENSIONS = {"rgb": {".png"}, "xyz": {".tif", ".tiff"}, "gt": {".png"}}


def _relative_member(name: str, category: str) -> str | None:
    parts = PurePosixPath(name).parts
    if parts and parts[0] == category:
        parts = parts[1:]
    elif len(parts) > 1 and parts[:2] in (
        ("mvtec_3d_anomaly_detection", category),
        ("mvtec_3d_ad", category),
    ):
        parts = parts[2:]
    if parts == ("class_ids.json",):
        return parts[0]
    if len(parts) != 4 or parts[0] not in SPLITS or parts[2] not in MODALITY_EXTENSIONS:
        return None
    if PurePosixPath(parts[3]).suffix.lower() not in MODALITY_EXTENSIONS[parts[2]]:
        return None
    return PurePosixPath(*parts).as_posix()


@contextmanager
def _archive_stream(archive: Path, *, verify_tail: bool = False) -> Iterator[tarfile.TarFile]:
    # LZMAFile checks XZ integrity and detects truncated streams when drained past the tar end.
    with lzma.open(archive, "rb") as compressed:
        with tarfile.open(fileobj=compressed, mode="r|", bufsize=256 * 1024) as tar:
            yield tar
        if verify_tail:
            while compressed.read(1024 * 1024):
                pass


def _sample_members(tar: tarfile.TarFile, category: str) -> Iterator[tuple[str, tarfile.TarInfo]]:
    seen: set[str] = set()
    for number, member in enumerate(tar, 1):
        if number > MAX_ARCHIVE_MEMBERS:
            raise ArchiveSecurityError(f"Archive exceeds {MAX_ARCHIVE_MEMBERS} members")
        if member.isdir() and member.name in (".", "./"):
            continue
        name = validate_archive_member_path(member.name)
        if member.isdir():
            continue
        if not member.isfile() or getattr(member, "sparse", None) is not None:
            raise ArchiveSecurityError(f"Unsafe tar member type for {member.name!r}")
        if not 0 <= member.size <= MAX_MEMBER_BYTES:
            raise ArchiveSecurityError(f"Unsafe tar member size for {member.name!r}: {member.size}")
        relative = _relative_member(name, category)
        if relative is None:
            continue
        if relative in seen:
            raise ArchiveSecurityError(f"Duplicate tar member {relative!r}")
        seen.add(relative)
        yield relative, member


def _member_digest(stream: BinaryIO) -> str:
    return hashlib.file_digest(stream, "sha256").hexdigest()


def stage_archive(
    archive: Path, category: str, root: Path, budget: LocalCacheBudgetManager
) -> dict[str, tuple[int, str]]:
    """Hash every sample member and stage only RGB, masks, and class metadata."""
    files: dict[str, tuple[int, str]] = {}
    with _archive_stream(archive, verify_tail=True) as tar:
        for rel, member in _sample_members(tar, category):
            if "/xyz/" in rel:
                content = tar.extractfile(member)
                if content is None:
                    raise ArchiveSecurityError(f"Unreadable member {member.name!r}")
                with content:
                    digest = _member_digest(content)
            else:
                target = root / rel
                with budget.reserve_space(
                    member.size, label=f"stage:{category}:{rel}", protected_paths={root, archive}
                ):
                    safe_extract_tar_member(tar, member, root, rel)
                    digest = sha256_file(target)
            files[rel] = (member.size, digest)
    return files


def samples_with_xyz(
    samples: Iterable[Sample],
    root: Path,
    archive: Path | None,
    budget: LocalCacheBudgetManager | None,
) -> Iterator[Sample]:
    """Yield samples with their XYZ path materialized until the next iteration."""
    if archive is None:
        yield from samples
        return
    if budget is None:
        raise ValueError("Streamed XYZ processing requires a disk budget")
    pending = {}
    for sample in samples:
        if sample.xyz_relpath:
            pending[sample.xyz_relpath] = sample
        else:
            yield sample
    if not pending:
        return
    category = next(iter(pending.values())).category_name
    with _archive_stream(archive) as tar:
        for rel, member in _sample_members(tar, category):
            sample = pending.pop(rel, None)
            if sample is None:
                continue
            target = root / rel
            with budget.reserve_space(
                member.size, label=f"xyz:{category}:{rel}", protected_paths={root, archive}
            ) as reservation:
                safe_extract_tar_member(tar, member, root, rel)
                reservation.reconcile(member.size)
                try:
                    if sample.xyz_size_bytes != member.size or sample.xyz_sha256 != sha256_file(
                        target
                    ):
                        raise ArchiveSecurityError(
                            f"Archive member changed since indexing: {rel!r}"
                        )
                    yield sample
                finally:
                    target.unlink(missing_ok=True)
            if not pending:
                break
    if pending:
        raise ArchiveSecurityError(f"Archive is missing {len(pending)} indexed XYZ members")
