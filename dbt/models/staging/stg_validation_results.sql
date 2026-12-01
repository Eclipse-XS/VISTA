WITH schema_stub AS (
    SELECT
        CAST(NULL AS VARCHAR) AS validation_config_hash
    WHERE FALSE
),
src AS (
    SELECT * FROM read_parquet('{{ env_var("VISTA_GOLD_DIR") }}/validation_results.parquet')
    UNION ALL BY NAME
    SELECT * FROM schema_stub
)
SELECT
    validation_id,
    sample_pk,
    run_id,
    validation_version,
    validation_config_hash,
    status AS validation_status,
    rgb_present,
    xyz_present,
    gt_present,
    rgb_decoded,
    xyz_decoded,
    gt_decoded,
    rgb_height,
    rgb_width,
    rgb_channels,
    rgb_dtype,
    xyz_height,
    xyz_width,
    xyz_channels,
    xyz_dtype,
    gt_height,
    gt_width,
    gt_unique_values_json,
    spatial_aligned,
    nan_3d_count,
    inf_3d_count,
    zero_3d_count,
    valid_3d_ratio,
    out_of_bounds_3d_count,
    is_exact_duplicate,
    duplicate_of_sample_key,
    is_cross_split_leak,
    leak_target_splits,
    is_near_duplicate,
    rgb_dhash,
    issues_json,
    quarantine_reason,
    CAST(validated_at AS TIMESTAMPTZ) AS validated_at
FROM src
