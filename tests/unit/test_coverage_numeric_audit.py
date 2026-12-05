"""Independent numeric checks must reject plausible values with correct metadata."""

from types import SimpleNamespace

import numpy as np
import pytest

from vista.config import PreprocessingConfig, ValidationConfig
from vista.quality.audit import verify_normalization_values, verify_sample_numerics
from vista.quality.normalization import ML_NORMALIZED_FEATURE_MAP


def test_deep_normalization_rejects_same_provenance_with_wrong_value() -> None:
    train = [{raw: value for raw, _ in ML_NORMALIZED_FEATURE_MAP} for value in (2.0, 4.0)]
    params = {
        raw: dict(median=3.0, mad=1.0, mean=3.0, std=1.0, q25=2.5, q75=3.5, iqr=1.0, fit_n=2)
        for raw, _ in ML_NORMALIZED_FEATURE_MAP
    }
    metrics = {1: SimpleNamespace(**train[0])}
    outputs = SimpleNamespace(
        sample_pk=1,
        **{name: -0.67448975 for _, name in ML_NORMALIZED_FEATURE_MAP},
        train_ref_rgb_outlier_flag=False,
        train_ref_geometry_outlier_flag=False,
    )
    verify_normalization_values(train, metrics, [outputs], params, 3.5)
    outputs.norm_fg_rgb_brightness = -0.65
    with pytest.raises(ValueError, match="norm_fg_rgb_brightness numeric mismatch"):
        verify_normalization_values(train, metrics, [outputs], params, 3.5)


def test_raw_quality_audit_rejects_same_shape_and_key_with_wrong_value() -> None:
    xyz = np.array([[[0, 0, 1], [0, 0, 0]]], dtype=np.float32)
    sample = SimpleNamespace(
        sample_key="analytic-plane",
        rgb=np.array([[[10, 20, 30], [10, 20, 30]]], dtype=np.uint8),
        xyz=xyz,
        depth=np.array([[1, np.nan]], dtype=np.float32),
        valid_mask=np.array([[1, 0]], dtype=np.uint8),
        normals=None,
    )
    cfg = SimpleNamespace(validation=ValidationConfig(), preprocessing=PreprocessingConfig())
    expected = SimpleNamespace(
        rgb_brightness_mean=18.596, rgb_brightness_std=0.0, rgb_contrast_rms=0.0,
        valid_point_ratio=0.5, missing_point_ratio=0.5, z_mean=1.0, z_std=0.0,
    )
    verify_sample_numerics(cfg, sample, expected)
    expected.valid_point_ratio = 0.51
    with pytest.raises(ValueError, match="valid_point_ratio raw numeric mismatch"):
        verify_sample_numerics(cfg, sample, expected)
