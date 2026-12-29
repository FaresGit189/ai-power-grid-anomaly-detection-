# AI-powered grid sensor anomaly detection

Reproducible comparison of voltage sensor anomaly detectors on IEEE 33-bus and CIGRE medium- and low-voltage distribution networks.

## Navigation

- gridstudy/simulate.py: AC power flow and measurement generation.
- gridstudy/evaluate.py: held-out network evaluation, calibration and feature ablations.
- gridstudy/report.py: scenario bootstrap intervals and F1 figure.
- tests/: software tests.
- docs/data-contract.md: data schema.
- .github/workflows/research.yml: automated execution.

## Reproduce

Python 3.11:

```sh
pip install -r requirements.txt pandapower==2.14.11
python -m pytest -q
python -m gridstudy.simulate
python -m gridstudy.evaluate data/benchmark.csv --features voltage peer_residual peer_median robust_residual
python -m gridstudy.report
```

The workflow also records installed dependencies and output checksums. Download research-results from the corresponding successful Actions run; artifacts expire. Preserve the archive and commit identifier for long-term verification.

## Experiment

Three distribution networks, 24 scenario groups and 40 operating points each. Sparse and dense independent sensor corruption regimes (10% and 30% probabilities). Peer statistics are computed from observed, potentially corrupted measurements, excluding the target sensor. A proposed logistic classifier augments voltage and peer statistics with a median-absolute-deviation normalized residual. Compare with ordinary logistic regression, gradient boosting, isolation forest and voltage-only logistic regression. The ordinary logistic model also serves as the matched normalized-feature ablation. Five split seeds and held-out network testing are used.

## Experimental limitations

The experiment uses simulated voltage measurements from three established distribution network benchmarks. This controlled setting enables reproducible comparisons across network configurations, although validation using measurements from operating electricity networks would be necessary to establish practical applicability.

Sensor abnormalities are represented by independent additive measurement errors under two corruption regimes. The findings therefore relate to these specific conditions; persistent sensor drift, intermittent faults and coordinated measurement corruption are outside the present experimental scope.

The detection methods use voltage measurements and summary statistics from other sensors. Differences in network topology and normal voltage profiles may affect the transferability of these features between networks. The evaluation examines this issue through held-out network testing, with detection thresholds calibrated using both corruption regimes.

Reported confidence intervals characterize variability across simulated scenarios within the selected benchmarks. They should not be interpreted as estimates of performance across all distribution networks.

## Experimental results

The revised experiment completed successfully in [GitHub Actions run #8](https://github.com/FaresGit189/ai-power-grid-anomaly-detection-/actions/runs/52589259794). The associated results archive contains the generated measurements, scenario-level evaluation metrics, statistical summaries, figures, dependency records and output checksums. The comparison evaluates the relative performance of the selected detection methods; it does not presume that the proposed classifier is superior.
