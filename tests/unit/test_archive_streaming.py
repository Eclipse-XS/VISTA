from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import httpx
import pytest

from vista.ingestion.archive import stage_archive
from vista.ingestion.catalog import OFFICIAL_CATEGORIES
from vista.ingestion.downloader import download_resumable
from vista.ingestion.ingestor import _indexed_samples
from vista.storage import LocalCacheBudgetManager
from vista.storage.recovery import ArchiveSecurityError


def _add(tar, name, data):
    entry = tarfile.TarInfo(name)
    entry.size = len(data)
    tar.addfile(entry, io.BytesIO(data))


def test_all_official_categories_index_heterogeneous_members(tmp_path: Path) -> None:
    budget = LocalCacheBudgetManager(
        state_dir=tmp_path / "data",
        managed_roots=(tmp_path / "data",),
        max_cache_bytes=1024**2,
        min_free_disk_bytes=0,
    )
    for index, name in enumerate(OFFICIAL_CATEGORIES):
        archive = tmp_path / f"{name}.tar.xz"
        root = tmp_path / "data" / name
        prefix = (f"{name}/", "", f"mvtec_3d_anomaly_detection/{name}/")[index % 3]
        with tarfile.open(archive, "w:xz") as tar:
            for split, defect in (
                ("train", "good"),
                ("validation", "good"),
                ("test", f"defect_{index}"),
            ):
                _add(tar, f"{prefix}{split}/{defect}/xyz/000.tiff", bytes([index]) * (137 + index))
                _add(tar, f"{prefix}{split}/{defect}/rgb/000.png", bytes([index]) * (42 - index))
                if split == "test":
                    _add(tar, f"{prefix}{split}/{defect}/gt/000.png", bytes([index + 1]))
        inventory = stage_archive(archive, name, root, budget)
        samples = _indexed_samples(inventory, root, name)
        assert [s.sample_key for s in samples] == [
            f"{name}:train:good:000",
            f"{name}:validation:good:000",
            f"{name}:test:defect_{index}:000",
        ]
        assert samples[0].rgb_path.is_file()
        assert not samples[0].xyz_path.exists()
        assert samples[-1].gt_path.is_file()
        assert inventory["train/good/xyz/000.tiff"][0] == 137 + index
    assert budget.active_reserved_bytes() == 0


def test_archive_stream_rejects_links(tmp_path: Path) -> None:
    archive = tmp_path / "bagel.tar.xz"
    with tarfile.open(archive, "w:xz") as tar:
        link = tarfile.TarInfo("bagel/train/good/xyz/link.tiff")
        link.type = tarfile.SYMTYPE
        link.linkname = "../outside"
        tar.addfile(link)
    budget = LocalCacheBudgetManager(
        state_dir=tmp_path / "cache",
        managed_roots=(tmp_path,),
        max_cache_bytes=1024**2,
        min_free_disk_bytes=0,
    )
    with pytest.raises(ArchiveSecurityError, match="Unsafe tar member type"):
        stage_archive(archive, "bagel", tmp_path / "root", budget)


@pytest.mark.parametrize("offset", (0, 8))
def test_range_download_resumes_and_requires_exact_offsets(tmp_path: Path, monkeypatch, offset: int) -> None:
    archive_bytes = b"\xfd7zXZ\x00the remaining archive bytes"
    target = tmp_path / "bagel.tar.xz"
    part = target.with_suffix(".xz.part")
    part.write_bytes(archive_bytes[:offset])
    part.with_suffix(".part.json").write_text(
        json.dumps(
            {
                "url": "https://example.invalid/bagel.tar.xz",
                "etag": '"version"',
                "size_bytes": len(archive_bytes),
            }
        ),
        encoding="utf-8",
    )
    client = httpx.Client
    ranges = []

    def respond(request):
        first, last = map(int, request.headers["Range"].removeprefix("bytes=").split("-"))
        ranges.append((first, last))
        assert request.headers["If-Range"] == '"version"'
        return httpx.Response(
            206,
            headers={
                "ETag": '"version"',
                "Content-Range": f"bytes {first}-{last}/{len(archive_bytes)}",
            },
            stream=httpx.ByteStream(archive_bytes[first : last + 1]),
        )

    monkeypatch.setattr(
        httpx, "Client", lambda **kwargs: client(transport=httpx.MockTransport(respond), **kwargs)
    )
    result = download_resumable(
        "https://example.invalid/bagel.tar.xz",
        target,
        expected_size_bytes=len(archive_bytes),
        expected_etag='"version"',
        range_size_bytes=8,
    )
    assert result.resumed_from_bytes == offset
    assert target.read_bytes() == archive_bytes
    assert ranges[0] == (offset, offset + 7) and ranges[-1][-1] == len(archive_bytes) - 1
