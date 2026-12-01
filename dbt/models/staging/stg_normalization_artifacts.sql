WITH schema_stub AS (
    SELECT
        CAST(NULL AS VARCHAR) AS quality_extractor_version,
        CAST(NULL AS VARCHAR) AS quality_config_hash,
        CAST(NULL AS VARCHAR) AS fg_method_version
    WHERE FALSE
),
src AS (
    SELECT * FROM read_parquet('{{ env_var("VISTA_GOLD_DIR") }}/normalization_artifacts.parquet')
    UNION ALL BY NAME
    SELECT * FROM schema_stub
)
SELECT
    norm_artifact_id,
    artifact_key,
    dataset_version,
    category_name,
    preprocessing_version,
    config_hash,
    quality_extractor_version,
    quality_config_hash,
    fg_method_version,
    norm_version,
    train_manifest_hash,
    train_sample_count,
    eligible_statuses_json,
    feature_names_json,
    params_json,
    params_sha256,
    run_id,
    CAST(fitted_at AS TIMESTAMPTZ) AS fitted_at
FROM src
