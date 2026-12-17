# Track A campaign analysis

Runs analysed: 120

## 1. Deadline guarantee

| Algorithm | Runs | Hits | Hit ratio (95% CI) | p̂ | Binomial p vs p̂ | P(ratio < p_T) test p |
|---|---|---|---|---|---|---|
| EPOSS | 30 | 28 | 0.93 [0.78, 0.99] | 0.959 | 0.349 | 0.816 |
| MOHEFT | 30 | 19 | 0.63 [0.44, 0.80] | 0.721 | 0.310 | 0.000 |
| HEFT | 30 | 29 | 0.97 [0.83, 1.00] | 0.998 | 0.055 | 0.958 |
| ICPCP | 30 | 12 | 0.40 [0.23, 0.59] | 0.539 | 0.145 | 0.000 |

EPOSS vs MOHEFT: Fisher one-sided p = 0.0051; paired by seed (n=30): EPOSS only met 9, MOHEFT only met 0, McNemar exact p = 0.0020.

EPOSS vs HEFT: Fisher one-sided p = 0.8814; paired by seed (n=30): EPOSS only met 0, HEFT only met 1, McNemar exact p = 1.0000.

EPOSS vs ICPCP: Fisher one-sided p = 0.0000; paired by seed (n=30): EPOSS only met 16, ICPCP only met 0, McNemar exact p = 0.0000.

## 2. Makespan distribution and cost

| Algorithm | Mean makespan obs / pred (s) | PIT KS | Coverage of q0.5 / q0.9 | Mean cost obs (95% CI) | E[C] pred |
|---|---|---|---|---|---|
| EPOSS | 220 / 211 | D=0.165, p=0.348 | 0.47 / 0.93 | $0.0429 [0.0408, 0.0451] | $0.0423 |
| MOHEFT | 330 / 314 | D=0.156, p=0.414 | 0.47 / 0.93 | $0.0220 [0.0207, 0.0234] | $0.0219 |
| HEFT | 154 / 144 | D=0.143, p=0.527 | 0.37 / 0.90 | $0.0560 [0.0524, 0.0595] | $0.0537 |
| ICPCP | 389 / 371 | D=0.154, p=0.429 | 0.37 / 0.90 | $0.0232 [0.0212, 0.0251] | $0.0228 |

## 3. Per-task calibration

| VM type | n | PIT marginal mean (KS) | PIT given work mean (KS) | obs/model median [P5, P95] |
|---|---|---|---|---|
| c5.large | 1620 | 0.51 (D=0.031, p=0.084) | 0.42 (D=0.309, p=0.000) | 0.981 [0.900, 1.045] |
| c6a.xlarge | 1110 | 0.51 (D=0.033, p=0.176) | 0.89 (D=0.829, p=0.000) | 1.020 [0.982, 1.168] |
| c7i.2xlarge | 660 | 0.51 (D=0.036, p=0.350) | 0.59 (D=0.266, p=0.000) | 0.997 [0.854, 1.154] |
| m6i.xlarge | 210 | 0.49 (D=0.051, p=0.617) | 0.71 (D=0.576, p=0.000) | 1.012 [0.949, 1.148] |

| Task class | n | PIT marginal mean (KS) | PIT given work mean (KS) | obs/model median [P5, P95] |
|---|---|---|---|---|
| extract | 240 | 0.54 (D=0.144, p=0.000) | 0.42 (D=0.181, p=0.000) | 0.986 [0.792, 1.065] |
| peak | 1560 | 0.51 (D=0.038, p=0.022) | 0.38 (D=0.331, p=0.000) | 0.980 [0.894, 1.039] |
| synth | 1560 | 0.50 (D=0.025, p=0.263) | 0.87 (D=0.742, p=0.000) | 1.023 [0.933, 1.184] |
| zip1 | 120 | 0.50 (D=0.168, p=0.002) | 0.60 (D=0.267, p=0.000) | 0.997 [0.942, 1.053] |
| zip2 | 120 | 0.53 (D=0.081, p=0.395) | 0.65 (D=0.267, p=0.000) | 1.004 [0.947, 1.051] |

Transfers (observed / model):

- write c5.large: n=1380, median 0.20 [0.08, 1.08]
- write c6a.xlarge: n=1050, median 0.19 [0.09, 0.24]
- write c7i.2xlarge: n=570, median 0.13 [0.09, 1.12]
- write m6i.xlarge: n=210, median 0.19 [0.08, 0.23]
- read c5.large: n=1440, median 0.70 [0.52, 4.41]
- read c6a.xlarge: n=1050, median 1.12 [0.74, 4.00]
- read c7i.2xlarge: n=270, median 1.13 [0.73, 4.48]
- read m6i.xlarge: n=210, median 1.12 [0.65, 2.02]

## 4. Overhead

Observed minus replayed makespan: mean 0.037 s, max 0.086 s; relative mean 0.015%, max |0.035|%. Scheduling time: EPOSS 14.66 s, MOHEFT 0.10 s, HEFT 0.01 s, ICPCP 0.14 s.

## 5. Comparison

![cost vs hit ratio](cost_hit_ratio.png)

Simulated only: GreedyCost p̂ 0.202, E[C] $0.0217.

![PIT](pit.png)

## 6. Independence (variance of log slowdown)

3600 task executions, 120 runs, 127 hosts.

| Component | Variance | Share | SD (log) |
|---|---|---|---|
| host | 1.20e-03 | 22.4% | 0.0347 |
| run | 1.78e-05 | 0.3% | 0.0042 |
| residual | 4.14e-03 | 77.2% | 0.0643 |
