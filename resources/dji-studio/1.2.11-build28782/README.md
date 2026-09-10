# DJI Studio 1.2.11 build 28782 algorithm data

This directory contains the graph/weight files, calibration, masks and configuration
used by the SDK. SHA256SUMS covers all retained runtime payloads. The SDK decodes the
ordinary model's encoded resources itself; no DJI private executable is distributed.

source-fingerprints.json preserves the source snapshot provenance and original
executable fingerprints for traceability. The original data_file_count describes
the source snapshot, before SDK exclusions and derived masks. It is not the current
number of files in this directory.

The unused audio-highlight classifier was excluded when preparing the SDK repository:
the old checkout contained its Git LFS pointer rather than a model. No stitching
code refers to that file. All retained payloads are complete and checksum-verified.

Derived PanoRect mask planes for OQ101 and OQ102 are included as runtime data. Their
hashes and source information remain recorded in the manifests. Converted Linux
ordinary models are maintained separately in resources/models/.
