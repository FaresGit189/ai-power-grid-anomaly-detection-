# AI-Based Detection of Abnormal Sensor Measurements in Electrical Distribution Grids: The Case of the United States

## Reproduction
Run the Research experiment workflow in GitHub Actions or install requirements.txt plus pandapower==2.14.11 and run:

```sh
python -m pytest -q
python -m gridstudy.simulate
python -m gridstudy.evaluate data/benchmark.csv --features voltage peer_residual peer_median
python -m gridstudy.report
```

The compact experiment uses packaged IEEE 33-bus distribution and IEEE 14-bus transmission benchmarks in pandapower, not PowerBench or OpenDSS. The 14-bus case is a cross-domain comparison, not a second distribution feeder. Measurements are simulated and sensor errors injected; they are not real US utility observations. Peer features assume reference measurements from other buses are clean. This assumption requires sensitivity analysis before operational claims. Scenario bootstrap intervals are conditional on these grids, not nationwide inference. The workflow exports results as artifacts. No completed results or novelty claim is made until verified. AI-assisted implementation requires author review.
