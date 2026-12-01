"""Explicit Bronze/Silver/Gold data contracts and PyTorch-ready dataset loader."""

from vista.contracts.dataset import ML_FEATURE_COLUMNS, MultimodalSample, VistaMultimodalDataset
from vista.contracts.schemas import (
    CONTRACT_VERSION,
    GOLD_SCHEMAS,
    XYZ_CONTRACT_VERSION,
    CorruptedCacheError,
    DataContractViolationError,
    OrganizedXYZMetadata,
    RemoteArtifactUnavailableError,
    SnapshotVerificationResult,
    validate_organized_xyz_contract,
    validate_parquet_file_contract,
    validate_silver_geometry_consistency,
    validate_silver_npz_contract,
    verify_snapshot_directory,
)

__all__ = [
    "CONTRACT_VERSION",
    "GOLD_SCHEMAS",
    "ML_FEATURE_COLUMNS",
    "XYZ_CONTRACT_VERSION",
    "CorruptedCacheError",
    "DataContractViolationError",
    "MultimodalSample",
    "OrganizedXYZMetadata",
    "RemoteArtifactUnavailableError",
    "SnapshotVerificationResult",
    "VistaMultimodalDataset",
    "validate_organized_xyz_contract",
    "validate_parquet_file_contract",
    "validate_silver_geometry_consistency",
    "validate_silver_npz_contract",
    "verify_snapshot_directory",
]
