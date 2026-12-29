# AI-powered grid sensor anomaly detection

A reproducible experiment comparing machine-learning detectors of abnormal voltage sensor measurements under simulated electrical network operating conditions.

## Repository guide

| Path | Purpose |
|---|---|
| gridstudy/simulate.py | AC power-flow simulation and labelled measurement generation |
| gridstudy/evaluate.py | Grouped training, calibration and held-out network evaluation |
| gridstudy/report.py | Scenario-level bootstrap summaries and performance figure |
| tests/ | Automated software checks |
| docs/data-contract.md | Measurement schema and provenance |
| .github/workflows/research.yml | End-to-end experiment |

## Experiment

The pandapower IEEE 33-bus distribution benchmark and IEEE 14-bus transmission benchmark provide 45,120 planned voltage observations across 24 scenarios and 40 operating points per network. The experiment compares logistic regression, histogram gradient boosting and isolation forest. Thresholds are calibrated on separate normal observations at the 95th percentile of detector scores. Each network is held out in turn. Five training/calibration split seeds are evaluated.

## Reproduce

Python 3.11:

```sh
pip install -r requirements.txt pandapower==2.14.11
python -m pytest -q
python -m gridstudy.simulate
python -m gridstudy.evaluate data/benchmark.csv --features voltage peer_residual peer_median
python -m gridstudy.report
```

Alternatively run Research experiment in GitHub Actions.

## Results

[Successful experiment run #1](https://github.com/FaresGit189/ai-power-grid-anomaly-detection-/actions/runs/52587925853). Download the research-results artifact from that run. It contains data/benchmark.csv, results/scenarios.csv, results/summary.csv and results/f1.png. Artifacts expire; archive locally for long-term reproducibility. Numerical results have not yet been independently reviewed.

## Limitations

- Measurements are simulated, not observations from US utilities.
- The 14-bus case is a transmission benchmark, not a second distribution feeder.
- Peer features use clean simulated reference voltages, an idealized assumption.
- Only voltage magnitude, uniform load scaling and additive sensor errors are studied.
- Bootstrap intervals describe scenario variability conditional on the selected networks, not nationwide generalization.
- The implemented models are established baselines; no novel detector or operational readiness is claimed.

AI-assisted code requires independent author review before scientific publication.
