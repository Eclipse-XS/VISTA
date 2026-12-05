"""Unit tests for deterministic Bronze-to-Silver geometric transformations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vista.config import PreprocessingConfig
from vista.preprocessing.transforms import save_deterministic_npz, xyz_to_depth_and_normals
from vista.storage.base import sha256_file


def test_plane_depth_and_normals_accuracy_and_determinism(tmp_path: Path) -> None:
    h, w = 32, 32
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xyz = np.stack([xx * 0.002, yy * 0.002, np.full((h, w), 0.75, dtype=np.float32)], axis=-1)
    # Introduce a zero hole in the corner
    xyz[0:4, 0:4, :] = 0.0

    cfg = PreprocessingConfig(version="silver_v1", compute_normals=True)
    out = xyz_to_depth_and_normals(xyz, cfg)

    assert out.depth.shape == (h, w)
    assert out.valid_mask.shape == (h, w)
    assert out.normals is not None and out.normals.shape == (h, w, 3)
    assert np.isnan(out.depth[0, 0])
    assert out.depth[16, 16] == pytest.approx(0.75, abs=1e-6)
    assert out.normal_reliable is True
    # Interior normal on z=const plane should point toward camera (0, 0, -1)
    np.testing.assert_allclose(out.normals[16, 16], np.array([0.0, 0.0, -1.0]), atol=1e-5)

    # Byte-for-byte deterministic .npz reproducibility
    p1 = tmp_path / "run1.npz"
    p2 = tmp_path / "run2.npz"
    arrays = {"depth": out.depth, "valid_mask": out.valid_mask, "normals": out.normals}
    save_deterministic_npz(p1, arrays)
    save_deterministic_npz(p2, arrays)
    assert sha256_file(p1) == sha256_file(p2)


@pytest.mark.parametrize("surface", ["slope", "curve", "discontinuity", "hole", "empty", "thin", "degenerate"])
def test_surface_geometry_against_analytic_controls(surface: str) -> None:
    grid = np.arange(-3, 4, dtype=np.float32) * 0.002
    x, y = np.meshgrid(grid, grid)
    z = np.full_like(x, 0.75)
    if surface == "slope":
        z += 0.25 * x - 0.5 * y
    elif surface == "curve":
        z += 5 * x**2 + 10 * y**2
    elif surface == "discontinuity":
        z[:, 4:] += 0.15
    elif surface == "degenerate":
        y = x.copy()

    xyz = np.stack([x, y, z], axis=-1)
    if surface == "hole":
        xyz[3, 2] = np.nan
    elif surface == "empty":
        xyz.fill(0)
        xyz[0, 0, 0] = np.inf
    elif surface == "thin":
        xyz[:, :3] = 0
        xyz[:, 4:] = 0

    result = xyz_to_depth_and_normals(xyz, PreprocessingConfig(compute_normals=True))
    assert result.normals is not None
    if surface in {"slope", "curve"}:
        j, i = 4, 4
        a, b = (0.25, -0.5) if surface == "slope" else (10 * grid[i], 20 * grid[j])
        toward_camera = np.array([a, b, -1])
        np.testing.assert_allclose(result.normals[j, i], toward_camera / np.linalg.norm(toward_camera), atol=2e-5)
        assert result.depth[j, i] == z[j, i]
    else:
        assert np.isnan(result.normals[3, 3]).all()
        assert bool(result.valid_mask[3, 3]) == (surface != "empty")
        if surface == "hole":
            assert np.isnan(result.depth[3, 2])
            np.testing.assert_allclose(result.normals[3, 4], [0, 0, -1])
        if surface in {"empty", "thin", "degenerate"}:
            assert np.isnan(result.normals).all()
