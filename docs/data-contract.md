# Benchmark data contract

Supply a CSV with grid, scenario, label (0 normal, 1 abnormal), and explicitly selected numeric measurement features. Each scenario must be an independent experimental run; overlapping windows from the same run must share a scenario identifier. Feature definitions and units must be comparable across grids. Do not include identifiers, labels, or post-event information as predictors.

The intended benchmark is PowerBench (Sandia National Laboratories description). The raw files, license, schema and mapping have not been verified. No PowerBench data are bundled. Record source URL, version, checksum, license, feature mapping and exclusions before running the study. The generic CSV interface is not a verified PowerBench adapter.

Run: python -m gridstudy.evaluate data/benchmark.csv --features FEATURE1 FEATURE2

The tests use artificial fixtures only, not scientific evidence.
