# Track B campaign analysis

Runs analysed: 120

## 1. Deadline guarantee

| Algorithm | Runs | Hits | Hit ratio (95% CI) | p̂ | Binomial p vs p̂ | P(ratio < p_T) test p |
|---|---|---|---|---|---|---|
| EPOSS | 30 | 29 | 0.97 [0.83, 1.00] | 0.917 | 0.511 | 0.958 |
| MOHEFT | 30 | 10 | 0.33 [0.17, 0.53] | 0.407 | 0.462 | 0.000 |
| HEFT | 30 | 30 | 1.00 [0.88, 1.00] | 0.968 | 1.000 | 1.000 |
| ICPCP | 30 | 11 | 0.37 [0.20, 0.56] | 0.355 | 1.000 | 0.000 |

EPOSS vs MOHEFT: Fisher one-sided p = 0.0000; paired by seed (n=30): EPOSS only met 19, MOHEFT only met 0, McNemar exact p = 0.0000.

EPOSS vs HEFT: Fisher one-sided p = 1.0000; paired by seed (n=30): EPOSS only met 0, HEFT only met 1, McNemar exact p = 1.0000.

EPOSS vs ICPCP: Fisher one-sided p = 0.0000; paired by seed (n=30): EPOSS only met 18, ICPCP only met 0, McNemar exact p = 0.0000.

## 2. Makespan distribution and cost

| Algorithm | Mean makespan obs / pred (s) | PIT KS | Coverage of q0.5 / q0.9 | Mean cost obs (95% CI) | E[C] pred |
|---|---|---|---|---|---|
| EPOSS | 201 / 199 | D=0.196, p=0.173 | 0.40 / 0.93 | $0.0484 [0.0462, 0.0506] | $0.0473 |
| MOHEFT | 300 / 294 | D=0.164, p=0.359 | 0.43 / 0.90 | $0.0325 [0.0303, 0.0348] | $0.0318 |
| HEFT | 169 / 161 | D=0.189, p=0.207 | 0.47 / 0.87 | $0.0635 [0.0593, 0.0676] | $0.0617 |
| ICPCP | 322 / 306 | D=0.192, p=0.193 | 0.40 / 0.80 | $0.0349 [0.0322, 0.0377] | $0.0333 |

## 3. Per-task calibration

| VM type | n | PIT marginal mean (KS) | PIT given work mean (KS) | obs/model median [P5, P95] |
|---|---|---|---|---|
| c5.large | 660 | 0.46 (D=0.198, p=0.000) | 0.47 (D=0.201, p=0.000) | 0.995 [0.698, 1.458] |
| c6a.xlarge | 1140 | 0.52 (D=0.100, p=0.000) | 0.53 (D=0.076, p=0.000) | 0.989 [0.684, 1.458] |
| c7i.2xlarge | 450 | 0.61 (D=0.174, p=0.000) | 0.62 (D=0.198, p=0.000) | 1.035 [0.695, 1.478] |
| m6i.xlarge | 150 | 0.48 (D=0.121, p=0.022) | 0.51 (D=0.067, p=0.486) | 0.971 [0.473, 1.416] |

| Task class | n | PIT marginal mean (KS) | PIT given work mean (KS) | obs/model median [P5, P95] |
|---|---|---|---|---|
| assemble | 120 | 0.87 (D=0.579, p=0.000) | 0.87 (D=0.581, p=0.000) | 1.106 [1.000, 1.255] |
| infer | 480 | 0.55 (D=0.179, p=0.000) | 0.55 (D=0.180, p=0.000) | 0.934 [0.491, 1.690] |
| ingest | 120 | 0.35 (D=0.408, p=0.000) | 0.35 (D=0.408, p=0.000) | 0.858 [0.791, 1.160] |
| prep_fe | 120 | 0.36 (D=0.337, p=0.000) | 0.36 (D=0.336, p=0.000) | 0.984 [0.952, 1.066] |
| prep_std | 120 | 0.74 (D=0.525, p=0.000) | 0.74 (D=0.525, p=0.000) | 1.195 [0.971, 1.643] |
| refit | 120 | 0.52 (D=0.124, p=0.047) | 0.52 (D=0.122, p=0.051) | 0.967 [0.564, 1.480] |
| report | 120 | 0.50 (D=0.062, p=0.721) | 0.50 (D=0.067, p=0.636) | 1.000 [0.863, 1.142] |
| select | 120 | 0.53 (D=0.127, p=0.037) | 0.53 (D=0.128, p=0.036) | 1.007 [0.836, 2.036] |
| split | 120 | 0.30 (D=0.401, p=0.000) | 0.30 (D=0.400, p=0.000) | 0.871 [0.810, 1.191] |
| train_hgb_0 | 120 | 0.47 (D=0.100, p=0.173) | 0.55 (D=0.178, p=0.001) | 1.026 [0.607, 1.248] |
| train_hgb_1 | 120 | 0.52 (D=0.087, p=0.301) | 0.45 (D=0.181, p=0.001) | 0.935 [0.657, 1.286] |
| train_mlp_0 | 120 | 0.49 (D=0.070, p=0.572) | 0.50 (D=0.178, p=0.001) | 0.996 [0.690, 1.243] |
| train_mlp_1 | 120 | 0.50 (D=0.141, p=0.015) | 0.54 (D=0.206, p=0.000) | 1.027 [0.592, 1.310] |
| train_rf_0 | 120 | 0.49 (D=0.079, p=0.421) | 0.44 (D=0.197, p=0.000) | 0.992 [0.680, 1.259] |
| train_rf_1 | 120 | 0.52 (D=0.117, p=0.069) | 0.57 (D=0.239, p=0.000) | 1.043 [0.763, 1.302] |
| train_xgb_0 | 120 | 0.54 (D=0.164, p=0.003) | 0.56 (D=0.147, p=0.010) | 1.020 [0.806, 1.326] |
| train_xgb_1 | 120 | 0.55 (D=0.129, p=0.034) | 0.61 (D=0.211, p=0.000) | 1.059 [0.801, 1.415] |

Transfers (observed / model):

- write c5.large: n=330, median 0.23 [0.09, 1.45]
- write c6a.xlarge: n=750, median 0.22 [0.19, 1.29]
- write c7i.2xlarge: n=240, median 0.29 [0.19, 1.37]
- write m6i.xlarge: n=150, median 0.23 [0.20, 0.30]
- read c5.large: n=270, median 1.10 [0.49, 3.82]
- read c6a.xlarge: n=840, median 1.07 [1.03, 1.38]
- read c7i.2xlarge: n=240, median 1.05 [0.27, 3.27]
- read m6i.xlarge: n=150, median 1.05 [1.02, 1.27]

## 4. Overhead

Observed minus replayed makespan: mean 0.046 s, max 0.093 s; relative mean 0.020%, max |0.054|%. Scheduling time: EPOSS 4.45 s, MOHEFT 0.06 s, HEFT 0.01 s, ICPCP 0.06 s.

## 5. Comparison

![cost vs hit ratio](cost_hit_ratio.png)

Simulated only: GreedyCost p̂ 0.000, E[C] $0.0349.

![PIT](pit.png)

## 6. Independence (variance of log slowdown)

2400 task executions, 120 runs, 162 hosts.

| Component | Variance | Share | SD (log) |
|---|---|---|---|
| host | 1.97e-03 | 3.4% | 0.0443 |
| run | 5.12e-03 | 8.8% | 0.0716 |
| residual | 5.10e-02 | 87.8% | 0.2259 |
