# Measurement schema

Generated using pandapower 2.14.11 packaged IEEE 33-bus and CIGRE MV/LV networks. No external dataset is required.

Columns: grid (network), scenario (group), step (operating point), bus (row index), regime (sparse/dense), label (0 normal, 1 injected error), voltage (observed per-unit voltage), peer_residual (voltage minus other observed buses' median), peer_median (other observed buses' median), robust_residual (absolute residual divided by peer MAD floored at 0.001 per unit).

Seeds 2026–2028; 24 groups and 40 steps per network. Individual load multipliers uniform 0.75–1.15. Measurement noise Gaussian with standard deviation 0.001 per unit. Independent additive errors of magnitude 0.005–0.03 per unit with random sign and probability 0.1 or 0.3 by regime.

Identifiers, regime and labels are excluded from predictors. Both regimes for each operating point remain in the same scenario group. Scenario intervals are conditional on the simulated networks.
