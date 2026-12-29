# Cross-network study protocol

**Research title:** Cross-Network Generalisation and False-Alarm Reliability in AI-Based Anomaly Detection for Power Distribution Systems: The Case of the United States

The US is the intended application context; the experimental benchmark is not US operational telemetry. The [successful expanded run](https://github.com/FaresGit189/ai-power-grid-anomaly-detection-/actions/runs/52594975935) is the reference execution at commit `fcbcc69325d6fb3d745c5099832efd0565c38989`.

## Design and allocation

The original source pool consists of IEEE 33-bus, CIGRE MV and CIGRE LV. Rural LV (`create_synthetic_voltage_control_lv_network('rural_1')`) and Oberrhein MV (`mv_oberrhein`) are held out of all transfer fitting and transfer source calibration. The within-network arm is a reference comparator and does intentionally fit models on each target's independent fitting groups. No target test data are used in any fitting, selection or calibration.

Each feeder has 36 scenario groups, each with eight independent static AC operating points. Groups 0–11 are fitting, 12–17 source calibration, 18–23 target commissioning, 24–29 nominal test, 30–35 shifted test. Simulation seeds are 9100–9104 in factory order. The original exploratory results informed this design; this is not a formally preregistered study.

Nominal operating points vary common load scale (0.85–1.05) and individual scale (0.9–1.1), with fixed base generation and source voltage. Shifted test points use a wider common load range (0.65–1.10), existing static generation scaled by 0.5–1.0 and modest common source-voltage variation. These are illustrative physical operating variations, not validated load profiles. Inactive/unsupplied buses are omitted using the initial finite-voltage mask; subsequent nonfinite or nonconvergent solutions fail the run.

Fitting includes 0%, 10%, 30% corruption. Test also includes 1% and 5%. Calibration uses fully clean snapshots. Noise and corruption draws are shared across prevalence regimes at a given operating point, so those regimes are paired. Regime and identity columns are not predictors. Test labels indicate injected measurement errors, not physical grid faults or malicious attribution.

For each of seeds 11, 23, 42, the fitter draws 96 complete operating points, balanced across source feeders; calibration draws 48, also balanced. Each within-feeder comparator uses 96 and 48 points from its own reserved groups. Equal point counts do not imply equal numbers of sensors. Seed repetition changes the selected source snapshots and target calibration ordering, not test data or feeder identities.

Target commissioning budgets are nested subsets of 1, 4, 16, 48 clean operating points. Budget zero means source-only threshold. For both alarm budgets (1%, 5%), thresholds are the empirical upper quantile using the `higher` rule; scores strictly greater than the threshold are flagged. No guarantee is claimed for dependent sensors, unseen conditions, or corrupted peer measurements. Target adaptation changes thresholds only, not the model or preprocessing.

## Detectors

Matched logistic regressions use voltage alone, voltage plus signed global residual and global median, the same features plus global median absolute deviation (MAD) score, and the robust features plus topology-local residual, median and MAD score. Direct global/local MAD scores provide statistical comparators; gradient boosting uses the same global inputs as the nonrobust global logistic regression. All peer statistics exclude the current sensor. The MAD denominator is floored at 0.001 p.u. Local peers are connected buses in the switch-aware graph; if no observed neighbour exists the global statistics are used. The local arm has additional topology information and is not a strictly voltage-only comparator. No fitted model uses true voltage, anomaly status of peers or test-set normalisation.

## Files and interpretation

- `benchmark.csv`: grid, role, scenario, step, condition, regime, bus, label, voltage, global residual/median/MAD score and corresponding local features. A bus identifies a measurement within the benchmark model. Regime is the Bernoulli corruption probability (not exact prevalence).
- `scenarios.csv`: result per grid, evaluation mode, seed, model, scenario, condition, regime, alpha and calibration budget; calibration row count, threshold, class counts, false and true positive counts, FPR, recall, precision, average precision (AP), and ROC-AUC. AP and ROC-AUC are undefined for one-class groups; recall is undefined without anomalies, precision without predicted positives. Undefined values remain missing.
- `summary.csv`: scenario means and descriptive percentile intervals, with repeats averaged before 1,000 scenario-cluster bootstrap draws. Intervals are conditional on the selected feeder and six test scenarios per operating condition; interpret them cautiously. AP depends on prevalence; comparisons should use the same regime and test observations.
- `transfer_contrasts.csv`: paired transfer minus within-network outcomes (source-only thresholds), matched by target, model, scenario, condition, regime, seed and budget alpha.
- `calibration_contrasts.csv`: paired adapted minus source-only false-positive and recall rates; negative alarm-error delta indicates a rate closer to nominal. Interpret together with recall.
- `feature_contrasts.csv`: paired added-feature minus baseline outcomes, for robust global and topology-local feature additions.
- `calibration.png`: predetermined illustration of the gradient boosting detector at 10% corruption, 5% target FPR, nominal test conditions. Full tables, not the illustration alone, are the evidence.
- `protocol.json`: machine-readable split, regime and budget metadata.

For RQ3 compare `lr_robust` against `lr_global` and `lr_local` against `lr_robust` within matched rows of the results. These contrasts isolate the additional feature sets; they do not establish novelty of MAD or graph-aware detection. The study is exploratory-confirmatory in the limited sense that it extends an observed issue to fresh operating points and new held-out models; it is not an independent multi-site field trial.

Benchmark provenance: [pandapower network documentation](https://pandapower.readthedocs.io/en/v2.14.11/networks.html), [Baran and Wu (1989)](https://doi.org/10.1109/61.25627). The packaged network models are inputs to simulation, not a measured US dataset.
