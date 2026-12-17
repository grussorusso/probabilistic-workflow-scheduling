# Track A campaign analysis

Runs analysed: 120; failed (excluded): 1

## 1. Deadline guarantee

| Algorithm | Runs | Hits | Hit ratio (95% CI) | p̂ | Binomial p vs p̂ | P(ratio < p_T) test p |
|---|---|---|---|---|---|---|
| EPOSS | 30 | 28 | 0.93 [0.78, 0.99] | 0.974 | 0.188 | 0.816 |
| MOHEFT | 30 | 21 | 0.70 [0.51, 0.85] | 0.701 | 1.000 | 0.002 |
| HEFT | 30 | 30 | 1.00 [0.88, 1.00] | 0.999 | 1.000 | 1.000 |
| ICPCP | 30 | 18 | 0.60 [0.41, 0.77] | 0.565 | 0.854 | 0.000 |

EPOSS vs MOHEFT: Fisher one-sided p = 0.0210; paired by seed (n=30): EPOSS only met 7, MOHEFT only met 0, McNemar exact p = 0.0078.

EPOSS vs HEFT: Fisher one-sided p = 1.0000; paired by seed (n=30): EPOSS only met 0, HEFT only met 2, McNemar exact p = 1.0000.

EPOSS vs ICPCP: Fisher one-sided p = 0.0024; paired by seed (n=30): EPOSS only met 10, ICPCP only met 0, McNemar exact p = 0.0010.

## 2. Makespan distribution and cost

| Algorithm | Mean makespan obs / pred (s) | PIT KS | Coverage of q0.5 / q0.9 | Mean cost obs (95% CI) | E[C] pred |
|---|---|---|---|---|---|
| EPOSS | 396 / 405 | D=0.130, p=0.649 | 0.60 / 0.93 | $0.0374 [0.0334, 0.0415] | $0.0382 |
| MOHEFT | 605 / 587 | D=0.075, p=0.992 | 0.50 / 0.93 | $0.0366 [0.0325, 0.0407] | $0.0363 |
| HEFT | 262 / 264 | D=0.116, p=0.771 | 0.53 / 0.90 | $0.0554 [0.0486, 0.0622] | $0.0543 |
| ICPCP | 692 / 670 | D=0.112, p=0.809 | 0.53 / 0.90 | $0.0406 [0.0348, 0.0464] | $0.0412 |

## 3. Per-task calibration

| VM type | n | PIT marginal mean (KS) | PIT given work mean (KS) | obs/model median [P5, P95] |
|---|---|---|---|---|
| c5.large | 1380 | 0.51 (D=0.035, p=0.063) | 0.32 (D=0.392, p=0.000) | 0.979 [0.920, 1.061] |
| c6a.xlarge | 450 | 0.52 (D=0.046, p=0.282) | 0.62 (D=0.422, p=0.000) | 1.001 [0.950, 1.131] |
| c7i.2xlarge | 570 | 0.50 (D=0.038, p=0.379) | 0.57 (D=0.287, p=0.000) | 0.986 [0.924, 1.102] |

| Task class | n | PIT marginal mean (KS) | PIT given work mean (KS) | obs/model median [P5, P95] |
|---|---|---|---|---|
| bfq | 480 | 0.51 (D=0.057, p=0.088) | 0.28 (D=0.422, p=0.000) | 0.978 [0.873, 1.034] |
| fastQsplit | 120 | 0.47 (D=0.115, p=0.078) | 0.60 (D=0.447, p=0.000) | 0.996 [0.981, 1.050] |
| filter | 480 | 0.57 (D=0.103, p=0.000) | 0.45 (D=0.302, p=0.000) | 0.981 [0.935, 1.288] |
| mapMerge | 120 | 0.51 (D=0.093, p=0.236) | 0.37 (D=0.253, p=0.000) | 0.984 [0.916, 1.041] |
| maps | 480 | 0.51 (D=0.057, p=0.088) | 0.74 (D=0.390, p=0.000) | 1.004 [0.940, 1.094] |
| maqIndex | 120 | 0.41 (D=0.181, p=0.001) | 0.37 (D=0.292, p=0.000) | 0.988 [0.915, 1.041] |
| pileup | 120 | 0.50 (D=0.088, p=0.289) | 0.50 (D=0.167, p=0.002) | 0.994 [0.918, 1.054] |
| sol | 480 | 0.50 (D=0.039, p=0.459) | 0.26 (D=0.460, p=0.000) | 0.976 [0.903, 1.029] |

Transfers (observed / model):

- write c5.large: n=420, median 0.28 [0.16, 1.16]
- write c6a.xlarge: n=210, median 0.25 [0.21, 0.77]
- write c7i.2xlarge: n=240, median 0.24 [0.20, 1.17]
- read c5.large: n=210, median 1.27 [1.09, 4.32]
- read c6a.xlarge: n=240, median 1.27 [0.90, 5.15]
- read c7i.2xlarge: n=270, median 1.39 [0.83, 2.46]

## 4. Overhead

Observed minus replayed makespan: mean 0.048 s, max 0.104 s; relative mean 0.012%, max |0.031|%. Scheduling time: EPOSS 0.32 s, MOHEFT 0.06 s, HEFT 0.00 s, ICPCP 0.01 s.

## 5. Comparison

![cost vs hit ratio](cost_hit_ratio.png)

Simulated only: GreedyCost p̂ 0.553, E[C] $0.0443.

![PIT](pit.png)

## 6. Independence (variance of log slowdown)

2400 task executions, 120 runs, 89 hosts.

| Component | Variance | Share | SD (log) |
|---|---|---|---|
| host | 2.52e-03 | 45.4% | 0.0502 |
| run | 3.07e-08 | 0.0% | 0.0002 |
| residual | 3.03e-03 | 54.6% | 0.0550 |

## Failed runs

- icpcp-trackA-s10024: run timeout (1800 s)
