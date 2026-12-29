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

The experiment investigates how effectively machine-learning models detect abnormal voltage sensor measurements when applied to electrical distribution networks that were not encountered during training. It also examines how detection performance changes as a greater proportion of sensor measurements become unreliable.

### Data generation

Voltage measurements are generated through AC power-flow simulations of three established distribution network benchmarks: the IEEE 33-bus network and the CIGRE medium-voltage and low-voltage networks. Each network is evaluated across 24 scenario groups, with 40 operating points per group. Electrical loads are varied to represent different operating conditions.

Two measurement corruption regimes are considered. In the first, each sensor has a 10% probability of producing an abnormal measurement; in the second, this probability increases to 30%. Abnormalities are introduced as additive measurement errors. Statistics derived from other sensors are calculated using the observed measurements, which may themselves contain errors, rather than assuming that reference measurements are always reliable.

### Detection methods

The experiment compares five detector configurations: logistic regression, histogram gradient boosting, isolation forest, a proposed robust-feature logistic classifier, and a voltage-only logistic classifier.

The proposed classifier combines voltage measurements and peer-sensor statistics with a residual normalized by the median absolute deviation of other sensor measurements. This additional feature is intended to capture deviations relative to the dispersion of observed peer voltages. The standard logistic regression and voltage-only configurations provide controlled comparisons for assessing the contribution of the additional features.

### Evaluation methodology

A leave-one-network-out evaluation strategy is used to assess generalization. Models are trained and calibrated using two distribution networks and evaluated on the remaining network. This procedure is repeated until each network has served as the held-out test network.

Training and calibration data are separated by scenario group. Detection thresholds are determined from the 95th percentile of scores for normal calibration measurements, and the evaluation is repeated using five random seeds for the training and calibration splits.

Performance is assessed separately for each network and corruption regime using precision, recall, F1 score, false-positive rate, average precision and the area under the receiver operating characteristic curve (ROC-AUC). Scenario-level bootstrap confidence intervals are reported to characterize uncertainty in the estimated performance within the selected benchmarks.

## Experimental limitations

The experiment uses simulated voltage measurements from three established distribution network benchmarks. This controlled setting enables reproducible comparisons across network configurations, although validation using measurements from operating electricity networks would be necessary to establish practical applicability.

Sensor abnormalities are represented by independent additive measurement errors under two corruption regimes. The findings therefore relate to these specific conditions; persistent sensor drift, intermittent faults and coordinated measurement corruption are outside the present experimental scope.

The detection methods use voltage measurements and summary statistics from other sensors. Differences in network topology and normal voltage profiles may affect the transferability of these features between networks. The evaluation examines this issue through held-out network testing, with detection thresholds calibrated using both corruption regimes.

Reported confidence intervals characterize variability across simulated scenarios within the selected benchmarks. They should not be interpreted as estimates of performance across all distribution networks.

## Experimental results

The revised experiment completed successfully in [GitHub Actions run #8](https://github.com/FaresGit189/ai-power-grid-anomaly-detection-/actions/runs/52589259794). The associated results archive contains the generated measurements, scenario-level evaluation metrics, statistical summaries, figures, dependency records and output checksums. The comparison evaluates the relative performance of the selected detection methods; it does not presume that the proposed classifier is superior.
