# Toy Report

Mechanism target:

- same proxy MSE does not imply same rectifier variance
- same rectifier variance does not imply same PPI CI width

Validated reporting rule:

- coverage window: [0.925, 0.975]
- efficiency gain requires coverage in the target window and relative width below 1

Summary snapshot:

- P1_m1 | Classic PPI | coverage=1.0000 | mean_ci_width=0.247313 | relative_width=0.977323 | narrower but under-calibrated
- P1_m1 | Gold-only | coverage=1.0000 | mean_ci_width=0.253051 | relative_width=1.000000 | benchmark
- P1_m1 | PPI++ | coverage=1.0000 | mean_ci_width=0.246358 | relative_width=0.973548 | narrower but under-calibrated
- P1_m1 | naive | coverage=1.0000 | mean_ci_width=0.015713 | relative_width=0.062093 | narrower but under-calibrated
- P1_m20 | Classic PPI | coverage=0.8000 | mean_ci_width=0.058098 | relative_width=0.762027 | narrower but under-calibrated
- P1_m20 | Gold-only | coverage=0.9500 | mean_ci_width=0.076241 | relative_width=1.000000 | benchmark
- P1_m20 | PPI++ | coverage=0.9000 | mean_ci_width=0.057863 | relative_width=0.758950 | narrower but under-calibrated
- P1_m20 | naive | coverage=1.0000 | mean_ci_width=0.015713 | relative_width=0.206092 | narrower but under-calibrated
- P2_m1 | Classic PPI | coverage=1.0000 | mean_ci_width=0.246941 | relative_width=0.974583 | narrower but under-calibrated
- P2_m1 | Gold-only | coverage=1.0000 | mean_ci_width=0.253381 | relative_width=1.000000 | benchmark
- P2_m1 | PPI++ | coverage=1.0000 | mean_ci_width=0.246140 | relative_width=0.971422 | narrower but under-calibrated
- P2_m1 | naive | coverage=0.0000 | mean_ci_width=0.015593 | relative_width=0.061540 | narrower but under-calibrated
- P2_m20 | Classic PPI | coverage=1.0000 | mean_ci_width=0.060146 | relative_width=0.793834 | narrower but under-calibrated
- P2_m20 | Gold-only | coverage=1.0000 | mean_ci_width=0.075767 | relative_width=1.000000 | benchmark
- P2_m20 | PPI++ | coverage=1.0000 | mean_ci_width=0.059576 | relative_width=0.786304 | narrower but under-calibrated
- P2_m20 | naive | coverage=0.0000 | mean_ci_width=0.015593 | relative_width=0.205802 | narrower but under-calibrated
- P3_m1 | Classic PPI | coverage=1.0000 | mean_ci_width=0.246310 | relative_width=0.970611 | narrower but under-calibrated
- P3_m1 | Gold-only | coverage=1.0000 | mean_ci_width=0.253768 | relative_width=1.000000 | benchmark
- P3_m1 | PPI++ | coverage=1.0000 | mean_ci_width=0.244049 | relative_width=0.961703 | narrower but under-calibrated
- P3_m1 | naive | coverage=1.0000 | mean_ci_width=0.024291 | relative_width=0.095722 | narrower but under-calibrated
- P3_m20 | Classic PPI | coverage=0.9000 | mean_ci_width=0.067910 | relative_width=0.922911 | narrower but under-calibrated
- P3_m20 | Gold-only | coverage=1.0000 | mean_ci_width=0.073582 | relative_width=1.000000 | benchmark
- P3_m20 | PPI++ | coverage=0.9500 | mean_ci_width=0.057802 | relative_width=0.785549 | validated efficiency gain
- P3_m20 | naive | coverage=1.0000 | mean_ci_width=0.024291 | relative_width=0.330124 | narrower but under-calibrated
- P4_m1 | Classic PPI | coverage=0.9500 | mean_ci_width=0.252748 | relative_width=0.998153 | validated efficiency gain
- P4_m1 | Gold-only | coverage=0.9500 | mean_ci_width=0.253216 | relative_width=1.000000 | benchmark
- P4_m1 | PPI++ | coverage=0.9500 | mean_ci_width=0.251158 | relative_width=0.991875 | validated efficiency gain
- P4_m1 | naive | coverage=0.9000 | mean_ci_width=0.009277 | relative_width=0.036637 | narrower but under-calibrated
- P4_m20 | Classic PPI | coverage=1.0000 | mean_ci_width=0.077294 | relative_width=1.070281 | no validated efficiency gain
- P4_m20 | Gold-only | coverage=1.0000 | mean_ci_width=0.072219 | relative_width=1.000000 | benchmark
- P4_m20 | PPI++ | coverage=1.0000 | mean_ci_width=0.071724 | relative_width=0.993147 | narrower but under-calibrated
- P4_m20 | naive | coverage=0.9000 | mean_ci_width=0.009277 | relative_width=0.128458 | narrower but under-calibrated

Lambda diagnostics:

- P1_m1 | count=20 | mean=0.722383 | std=0.312966 | min=0.000000 | median=0.799144 | max=1.000000
- P1_m20 | count=20 | mean=0.891207 | std=0.122468 | min=0.590315 | median=0.916263 | max=1.000000
- P2_m1 | count=20 | mean=0.720788 | std=0.317725 | min=0.000000 | median=0.829323 | max=1.000000
- P2_m20 | count=20 | mean=0.856480 | std=0.149772 | min=0.459041 | median=0.885062 | max=1.000000
- P3_m1 | count=20 | mean=0.667800 | std=0.274623 | min=0.207062 | median=0.646983 | max=1.000000
- P3_m20 | count=20 | mean=0.545302 | std=0.072626 | min=0.352625 | median=0.548483 | max=0.692493
- P4_m1 | count=20 | mean=0.309360 | std=0.390533 | min=0.000000 | median=0.107251 | max=1.000000
- P4_m20 | count=20 | mean=0.097979 | std=0.124118 | min=0.000000 | median=0.024250 | max=0.347442
