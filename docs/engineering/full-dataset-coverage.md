# MVTec 3D-AD full dataset verification

Use the official MVTec 3D-AD 1.0.0 per-category archives under CC BY-NC-SA 4.0. The publisher provides separate defect-free train and validation splits. VISTA preserves those partitions and keeps the labeled test partition for evaluation. Cite Bergmann, Sattlegger and Steger, VISAPP 2022, DOI `10.5220/0010865000003124`. [MVTec downloads](https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad/downloads)

## Bounded category processing

Run against the backed-up, migrated PostgreSQL database and the configured durable workspace. On Windows, the system certificate store must trust the publisher's HTTPS connection. The client verifies TLS.

```powershell
python -m vista backup-db
python -m vista init-db
python -m vista check-storage
python scripts/check_mvtec_coverage.py --output-dir data/warehouse/coverage/baseline
```

The checker exits with status 1 while any required gate is incomplete. The JSON records observed counts, archive sizes, SHA-256 digests, remote checks and individual blockers.

Process the categories with incomplete operational checkpoints in sequence. For example, the following invocation consumes one category and records the stage outcomes in PostgreSQL.

```powershell
python -m vista run-category tire --bounded --defer-gold --skip-analytics --cleanup-cache
```

Bounded mode hashes the archive's source members in streaming order and stages RGB, evaluation masks and class information. Validation and quality consume one streamed XYZ TIFF at a time. Silver retains the existing bundle and split-shard layout while staging a single shard and one bundle at a time. Disk reservations cover writes to the VISTA cache, Bronze and Silver working areas. Verified Bronze and Silver objects remain in durable storage when processing fails. Cross-process category locking serializes bounded category runs on the same workspace.

Downloads are resumed from a partial file bound to the source ETag and expected size when the publisher supports ranges. Known durable archive objects are reused before attempting a new download. Retrying a category verifies existing immutable objects and keeps the same sample and lineage keys. Keep the same bounded mode when resuming a category because tar member order follows the source archive in that mode.

Each successful bounded category run writes foreground diagnostics into `data/warehouse/foreground/`. It preserves the configured quality strategy and records the comparison between foreground heuristics for selected examples. Their agreement describes the comparison between heuristics. It does not estimate accuracy against foreground ground truth.

## Publish and validate the complete snapshot

Check the current coverage through normalization before publishing. Legacy Silver manifests without MD5 need SHA-256 readback from a verified historical snapshot through `--cold-recovery`. The publication guard checks the ten category identities, exact validation coverage, shard registry, normalization and eligible partitions in the same PostgreSQL snapshot used for export.

```powershell
python scripts/check_mvtec_coverage.py --output-dir data/warehouse/coverage/prepublish --prepublish --cold-recovery
python -m vista publish-gold --require-complete-mvtec
```

Use the resulting snapshot ID for dbt, all analytical SQL and EDA. The command records its manifest digest, source revisions, telemetry cutoff and generation timestamp. Keep the generated report and the DuckDB inventory for the final reconciliation.

```powershell
$snapshotId = (Get-Content data/gold/mvtec_3d_ad/LATEST_SNAPSHOT.json -Raw | ConvertFrom-Json).snapshot_id
$snapshotDir = "data/gold/mvtec_3d_ad/snapshots/$snapshotId"
python -m vista verify-snapshot $snapshotDir
python -m vista analytics --snapshot-id $snapshotId --snapshot-telemetry --output-dir "data/warehouse/coverage/analytics/$snapshotId"
python scripts/check_mvtec_coverage.py --output-dir data/warehouse/coverage/final --snapshot-dir $snapshotDir --cold-recovery --duckdb-path "data/warehouse/snapshots/$snapshotId/vista_analytics.duckdb" --analytical-manifest "data/warehouse/coverage/analytics/$snapshotId/reports/analytical_run_manifest.json"
```

The recovery check uses a fresh directory for each category. It compares train samples with and without optional XYZ, loads validation and held-out evaluation samples, restores an anomalous test mask when available, and hashes the restored Silver shards. A full pass additionally requires the application's automated regression suites and successful CI for the delivery commit.

## Independent numerical audit

The fast audit checks metadata, contracts, row inventories and checksum identity. Add `--deep` to independently recalculate frozen normalizer statistics and all associated normalized values, then restore one representative raw training sample per category and recalculate its RGB and XYZ statistics directly. Use repeated `--deep-category` flags for a bounded sample of categories. The report keeps remote recovery gates unverified for categories outside that sample unless `--cold-recovery` was also specified.

Publisher HTTPS checks establish the listed archive and its reported size. The archive registry records the SHA-256 calculated from the ingested bytes. The publisher listing does not provide a reference SHA-256.
