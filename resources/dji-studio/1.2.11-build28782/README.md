# DJI Studio 1.2.11 build 28782 algorithm data

Current target, selected by the user on 2026-09-06. This immutable snapshot contains
159 data files from the installed application's `case_00`, `ml_fis/Resources/model`
and `ml_fis/Resources/cfg` directories. `SHA256SUMS` records every payload.
`source-fingerprints.json` records the original executable/library fingerprints
for research reproducibility; those private executables are **not included**.

The ordinary Core ML model's five encoded resources are identical to the old
1.1.45 snapshot. `DjiPisFlowAiCoreMlModel` decodes these resources using SDK source
and executes their graph/weights through system Core ML. The rest of the new
snapshot still requires stage-by-stage algorithm verification. Copying resources
alone does not complete the NN or HighPrecision pipeline.

Reproduction: `python3 tools/snapshot_dji_algorithm_resources.py APPLICATION NEW_DIRECTORY`.
The tool refuses an existing destination and refuses executable/Metal-library data.
The EIS research bundle, when needed for an oracle, is generated separately under
`build/` by `tools/prepare_eis_oracle_bundle.py`; it is never a runtime dependency
of the local stabilizer.

Two MTK-derived 91.8-degree PanoRect mask planes are also included. Their source
PNGs are byte-identical to the previously verified 1.1.45 PNGs, so the verified
derived planes were reused; their hashes and provenance are recorded in
source-fingerprints.json and SHA256SUMS. The original data_file_count remains
159 source-distributed files, with these two derived files tracked separately.

Two OQ102 mask planes are derived from `102_mask_00.png` and `102_mask_01.png`
using `tools/research_export_metal_mask.mm` (system MetalKit, SRGB disabled,
R8Unorm, 1920×1920), then gzip compressed with mtime=0. Their fingerprints are
listed in the same manifests. The 1.2.11 host binds plane 00 to the master and
plane 01 to the slave after swapping its product mask paths. These derived data
files introduce no private executable dependency.
