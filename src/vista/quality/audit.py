"""Numerical audit oracles for persisted quality and normalization values."""

from __future__ import annotations

import math
import statistics

import numpy as np

from vista.quality.normalization import ML_NORMALIZED_FEATURE_MAP


def verify_normalization_values(train, metrics, features, params, threshold: float) -> None:
    """Independently check frozen fits and scores, including optional missing values."""
    for raw, normalized in ML_NORMALIZED_FEATURE_MAP:
        observed = params[raw]
        values = [row[raw] for row in train if row[raw] is not None]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"{raw}: nonfinite training feature")
        center = statistics.median(values) if values else 0.0
        q25, _, q75 = statistics.quantiles(values, n=4, method="inclusive") if len(values) > 1 else [center] * 3
        expected = {
            "fit_n": len(values), "median": center,
            "mad": statistics.median(abs(value - center) for value in values) if values else 0.0,
            "mean": statistics.mean(values) if values else 0.0,
            "std": statistics.pstdev(values) if values else 0.0,
            "q25": q25, "q75": q75, "iqr": q75 - q25,
        }
        if any(not math.isclose(value, observed[name], rel_tol=1e-10, abs_tol=1e-12) for name, value in expected.items()):
            raise ValueError(f"{raw}: frozen parameters disagree with independent statistics")
        for row in features:
            value = getattr(metrics[row.sample_pk], raw)
            score = None
            if value is not None and observed["fit_n"] >= 2:
                if observed["mad"] > 1e-12:
                    score = (value - observed["median"]) * (0.67448975 / observed["mad"])
                elif observed["std"] > 1e-12:
                    score = (value - observed["mean"]) / observed["std"]
                else:
                    score = 0.0
            stored = getattr(row, normalized)
            if (score is None) != (stored is None) or (
                score is not None and stored is not None
                and not math.isclose(score, stored, rel_tol=1e-10, abs_tol=1e-10)
            ):
                raise ValueError(f"{row.sample_pk}: {normalized} numeric mismatch")
    for row in features:
        for modality, fields in (
            ("rgb", ("norm_fg_rgb_laplacian_var", "norm_fg_rgb_brightness")),
            ("geometry", ("norm_fg_missing_3d_ratio", "norm_fg_z_std")),
        ):
            expected = any(abs(getattr(row, field) or 0.0) > threshold for field in fields)
            if getattr(row, f"train_ref_{modality}_outlier_flag") != expected:
                raise ValueError(f"{row.sample_pk}: {modality} outlier flag mismatch")


def verify_sample_numerics(cfg, train, expected) -> dict[str, float]:
    xyz = train.xyz
    if xyz is None or xyz.dtype != np.float32 or train.rgb.dtype != np.uint8 or train.rgb.shape != xyz.shape:
        raise ValueError("Raw RGB and organized float32 XYZ do not share a valid image grid")
    x, y, z = (xyz[:, :, channel].astype(np.float64) for channel in range(3))
    bound = cfg.validation.max_abs_coordinate
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    mask &= (abs(z) > cfg.preprocessing.zero_depth_epsilon) & (abs(x) <= bound) & (abs(y) <= bound) & (abs(z) <= bound)
    np.testing.assert_array_equal(train.valid_mask, mask)
    np.testing.assert_array_equal(train.depth, np.where(mask, z, np.nan))
    if train.normals is not None:
        normal_z = train.normals[..., 2]
        if (normal_z[np.isfinite(normal_z)] > 1e-6).any():
            raise ValueError("A finite normal points away from the camera")
        if np.isfinite(train.normals[[0, -1], :, :]).any() or np.isfinite(train.normals[:, [0, -1], :]).any():
            raise ValueError("Expected invalid normals at image boundaries")
    r, g, b = (train.rgb[:, :, channel].astype(np.float64) for channel in range(3))
    brightness = 0.2126 * r + 0.7152 * g + 0.0722 * b
    reconstructed = {
        "rgb_brightness_mean": float(brightness.mean()),
        "rgb_brightness_std": float(brightness.std()),
        "rgb_contrast_rms": float(brightness.std() / 255),
        "valid_point_ratio": float(mask.mean()),
        "missing_point_ratio": float((~mask).mean()),
        "z_mean": float(z[mask].mean()),
        "z_std": float(z[mask].std()),
    }
    for name, value in reconstructed.items():
        stored = getattr(expected, name)
        if stored is None or not math.isclose(value, stored, abs_tol=1e-9, rel_tol=1e-9):
            raise ValueError(f"{train.sample_key}: {name} raw numeric mismatch")
    return reconstructed
