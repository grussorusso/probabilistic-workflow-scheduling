| Workflow | Algorithm | Runs | Hits | Hit ratio (95% CI) | p̂ | p vs p̂ | Makespan obs / pred (s) | Cost obs / pred (USD) |
|---|---|---|---|---|---|---|---|---|
| Epigenomics | EPOSS | 30 | 28 | 0.93 [0.78, 0.99] | 0.974 | 0.19 | 396 / 405 | 0.0374 / 0.0382 |
| Epigenomics | MOHEFT | 30 | 21 | 0.70 [0.51, 0.85] | 0.701 | 1 | 605 / 587 | 0.0366 / 0.0363 |
| Epigenomics | HEFT | 30 | 30 | 1.00 [0.88, 1.00] | 0.999 | 1 | 262 / 264 | 0.0554 / 0.0543 |
| Epigenomics | IC-PCP | 30 | 18 | 0.60 [0.41, 0.77] | 0.565 | 0.85 | 692 / 670 | 0.0406 / 0.0412 |
| CyberShake | EPOSS | 30 | 28 | 0.93 [0.78, 0.99] | 0.959 | 0.35 | 220 / 211 | 0.0429 / 0.0423 |
| CyberShake | MOHEFT | 30 | 19 | 0.63 [0.44, 0.80] | 0.721 | 0.31 | 330 / 314 | 0.0220 / 0.0219 |
| CyberShake | HEFT | 30 | 29 | 0.97 [0.83, 1.00] | 0.998 | 0.055 | 154 / 144 | 0.0560 / 0.0537 |
| CyberShake | IC-PCP | 30 | 12 | 0.40 [0.23, 0.59] | 0.539 | 0.14 | 389 / 371 | 0.0232 / 0.0228 |
| ML pipeline | EPOSS | 30 | 29 | 0.97 [0.83, 1.00] | 0.917 | 0.51 | 201 / 199 | 0.0484 / 0.0473 |
| ML pipeline | MOHEFT | 30 | 10 | 0.33 [0.17, 0.53] | 0.407 | 0.46 | 300 / 294 | 0.0325 / 0.0318 |
| ML pipeline | HEFT | 30 | 30 | 1.00 [0.88, 1.00] | 0.968 | 1 | 169 / 161 | 0.0635 / 0.0617 |
| ML pipeline | IC-PCP | 30 | 11 | 0.37 [0.20, 0.56] | 0.355 | 1 | 322 / 306 | 0.0349 / 0.0333 |

| Workflow | Comparison | Fisher p | McNemar (only EPOSS / only other met) |
|---|---|---|---|
| Epigenomics | EPOSS vs MOHEFT | 0.021 | 7 / 0 of 30 paired, p = 0.0078 |
| Epigenomics | EPOSS vs ICPCP | 0.0024 | 10 / 0 of 30 paired, p = 0.00098 |
| CyberShake | EPOSS vs MOHEFT | 0.0051 | 9 / 0 of 30 paired, p = 0.002 |
| CyberShake | EPOSS vs ICPCP | 9.4e-06 | 16 / 0 of 30 paired, p = 1.5e-05 |
| ML pipeline | EPOSS vs MOHEFT | 1.1e-07 | 19 / 0 of 30 paired, p = 1.9e-06 |
| ML pipeline | EPOSS vs ICPCP | 4e-07 | 18 / 0 of 30 paired, p = 3.8e-06 |

| Workflow | Replay overhead mean / max (s) | Slowdown variance: host / run / residual |
|---|---|---|
| Epigenomics | 0.048 / 0.104 | 45% / 0% / 55% |
| CyberShake | 0.037 / 0.086 | 22% / 0% / 77% |
| ML pipeline | 0.046 / 0.093 | 3% / 9% / 88% |
