# REVS: Reinforced Exploration for Variable Selection via Thompson Sampling with UCB-Augmented Variance

Official R implementation and full reproduction code for the *Neurocomputing* paper:

> **REVS: A Reinforced Exploration Algorithm for Variable Selection via Thompson Sampling with UCB-Augmented Variance**  
> Yuan Le and Xi Lin (School of Mathematics and Statistics, Fuzhou University)

## Algorithm Overview

REVS formulates variable selection as a pure exploration problem in Combinatorial Multi-Armed Bandits (CMAB) and combines:

1. **Beta-Bernoulli Posterior Updating** over candidate features $j \in [p]$.
2. **UCB-Augmented Gaussian Reinforced Exploration** drawing $M$ candidate subsets ($M = 6$ default) with variance inversely proportional to observation counts, merging the working anchor $S_t$, most optimistic candidate $S^{(m^\*)}$, and least-observed uncertain target $j^*$ into $\tilde{S}_t = S_t \cup S^{(m^\*)} \cup \{j^\*\}$ ($|\tilde{S}_t| \le 2q + 1$) for unbiased immediate evaluation (zero artificial rewards).
3. **Baseline-Adjusted Normalized Importance Thresholding:**

$$
   \mathrm{Imp}_j(t) = \frac{\mathcal{I}_j(\mathbf{X}, \mathbf{y} \mid \tilde{S}_t) - \mathrm{median}(\mathcal{I})}{\max_{k \in \tilde{S}_t} \mathcal{I}_k - \mathrm{median}(\mathcal{I})}, \qquad r_j(t) = \mathbb{I}\{\mathrm{Imp}_j(t) \ge \tau\}, \quad \tau = 0.20
$$

   supporting both **Random Forest** (`importance(..., type = 1, scale = TRUE)`) for regression & classification and **BART** (`ntree = 10`) for regression.
4. **Anytime Martingale Confidence-Calibrated Stopping** using per-arm confidence radius

   $$\mathrm{rad}_j(t) = \sqrt{\frac{\log(4p N_j(t)^2 / \delta)}{2 N_j(t)}}$$

   and outputting the Median Probability Model (MPM) subset $j : \hat{\theta}_j(T) > 0.5$.
  
## Requirements

- R ($\ge 4.1$)
- CRAN packages: `randomForest`, `BART`, `glmnet`, `SSLASSO`, `SIS`, `rpart`, `ggplot2`, `gridExtra`, `parallel`

```r
install.packages(c("randomForest", "BART", "glmnet", "SSLASSO", "SIS", "rpart", "ggplot2", "gridExtra"))
```

## Quick Start

Run from the repository root:

```r
source("R/revs_core.R")

# Generate Friedman nonlinear regression benchmark (randomly permuted columns)
set.seed(2024)
d <- gen_case1(n = 300, p = 1000, permute = TRUE)

# Run REVS-RF (supports both numeric Y for regression and factor Y for classification)
fit_rf <- revs_run(d$Y, d$X, eval_type = "rf", topq = 10, M_theta = 6,
                   max_iter = 150, ntree = 75, tau = 0.20)
fit_rf$selected      # MPM selected variable indices {j : theta_hat_j > 0.5}
fit_rf$prob          # Posterior inclusion probabilities

# Run REVS-BART (regression)
fit_bart <- revs_run(d$Y, d$X, eval_type = "bart", topq = 10, M_theta = 6,
                     max_iter = 150, ntree = 10, bart_niter = 200, tau = 0.20)
fit_bart$selected
```

## Reproducing Paper Tables & Figures

Run all commands from the repository root directory:

| Paper Item | Script | Output CSV / PDF |
|---|---|---|
| Tables 4.1 & 4.2 (Main Simulations, 50 runs) | `Rscript scripts/exp3a_main_tables.R` (+ `scripts/exp3a_patch_bart_psock.R`) | `results/exp3a_main_*.csv` |
| Table 4.3 & Tables B.6--B.7 ($q, M, \tau$ Sensitivity, 50 runs) | `Rscript scripts/exp4_sensitivity.R` | `results/exp4_sens_*.csv` |
| Tables B.2--B.5 (Additional Simulation Regimes, 30 runs) | `Rscript scripts/exp3b_appendix_tables.R` | `results/exp3b_appendix_*.csv` |
| Table 5.2 & Table B.8 (Leakage-Free Real Data, 20 splits) | `Rscript scripts/exp5_real_data_train_val_test.R` | `results/exp5_real_*.csv` |
| Figure 5.1 (Validation Trajectories on 4 Real Datasets) | `Rscript scripts/plot_fig5_1.R` | `results/combined_plot.pdf` |
| Stopping-Rule Demonstration (Appendix B.1, Case 1, $p=50$) | `Rscript scripts/exp6_stopping_demo.R` | `results/exp6_stopping_demo.csv` |
| Controlled One-Factor Ablation (Response Letter Table R2) | `Rscript scripts/exp1_ablation_onefactor.R` | `results/exp1_ablation_summary.csv` |
| Binarization Rule Comparison (Response Letter Table R1) | `Rscript scripts/exp2_threshold_comparison_letter.R` | `results/exp2_threshold_comparison.csv` |

## Repository Structure

```text
.
├── R/
│   └── revs_core.R        # Core REVS algorithm, baselines, and synthetic generators
├── scripts/               # Self-contained reproduction scripts (all repo-relative paths)
├── data/                  # UCI benchmark datasets (Communities & Crime, Student Performance, Wiki4He)
├── results/               # Verified CSV results and combined_plot.pdf corresponding to the manuscript
├── sessionInfo.txt        # Exact R version, OS, and package versions used for all runs
└── README.md
```
