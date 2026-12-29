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

## Limitations

Simulated measurements, not US utility observations. Additive independent errors only; no temporal faults or coordinated errors. Peer voltage comparisons may be confounded by network topology and nominal operating differences. Calibration pools both corruption regimes. Bootstrap intervals are conditional on selected networks and fitted models. The proposed feature combination is not established as novel. Revised results require verification; the earlier successful run used a different experiment. No operational deployment or nationwide performance claim is made.
