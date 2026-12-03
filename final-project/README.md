# ECE 3715 Final Project

Detection, Decision, and Estimation

## Project Overview

This project develops Gaussian detectors and applies probability models to radar detection with unknown noise power.

- **Part I** validates likelihood-ratio detection, error probabilities, ROC curves, unequal-covariance classification, and parameter estimation from training data.
- **Part II uses Track A2, radar detection with cell-averaging CFAR (CA-CFAR).** It derives and verifies false-alarm control, measures the additional SNR needed to estimate noise power, and demonstrates target masking when another target contaminates the reference window.
- **Extra credit includes Bonuses A and D.**

## Team Contributions

| Team member | Contribution |
| --- | --- |
| Richmond Ian Ramirez | Implemented Part I Steps 1–3 and Bonus A, and Part II Track A2 Sections 1–4. |
| Ludy A. Palacios | Implemented Part I Steps 4–5 and Bonus D, completed the Part II CFAR-loss and target-masking experiments, revised the notebooks and supporting library, and finalized the report. |
| Andrew Santillana | Will review all required steps, both extra-credit sections, and the report before final submission. |

## Random Seed

The seed was drawn once and is hard-coded in both notebooks.

```python
SEED = 1991319134
```

Each setup cell creates the root generator and spawns a separate child generator for Part I and Part II. Each notebook uses its assigned stream. The notebooks retain the same seed throughout execution.

## Files

| File or folder | Contents |
| --- | --- |
| [part1.ipynb](part1.ipynb) | Part I Steps 1–5 and Bonuses A and D, including derivations, simulations, figures, and interpretations. |
| [part2.ipynb](part2.ipynb) | Track A2 model, derivations, CA-CFAR implementation checks, false-alarm experiments, CFAR loss, target masking, and limitations. |
| [finallib.py](finallib.py) | Shared detection, ROC, sampling, covariance, CFAR, and sequential-testing functions. |
| [report.pdf](report.pdf) | Six-page written report focused on Part II, with a short Part I calibration summary, numerical comparisons, figures, limitations, conclusions, and references. |
| [figures/](figures/) | Four plots saved by Part II for the report and presentation. Running Part II recreates these images. |

## Part I

1. Derive the general Gaussian log-likelihood ratio and the equal-covariance linear rule.
2. Compare optimal and naive detectors through analytic error probabilities and Monte Carlo simulation.
3. Construct ROC curves by sweeping pooled scores, compare with analytic curves and scikit-learn, and evaluate AUC and low-false-alarm operating points.
4. Implement unequal-covariance quadratic detection and compare it with unchanged and pooled-covariance linear rules.
5. Measure the effect of training size using independent test data and investigate the rank threshold of pooled covariance estimates.

### Extra Credit

- **Bonus A — Neyman–Pearson lemma by brute force.** Generate 10,000 random linear decision rules and compare their false-alarm and detection probabilities with the optimal ROC.
- **Bonus D — Sequential detection.** Implement Wald’s sequential probability ratio test and compare average observation counts with fixed-length tests at matched theoretical error rates. Numerical boundary calibration accounts for threshold overshoot, and independent simulations verify error rates and stopping times.

## Part II — Track A2

The receiver model uses independent complex Gaussian noise, exponential square-law measurements, and a single-pulse Swerling I target. All data are generated from the stated probability model.

The notebook derives the exact CA-CFAR threshold multiplier and detection probability, then evaluates three aspects of performance.

1. **False-alarm control.** Compare the exact multiplier with a plug-in known-noise threshold across reference-window sizes and design probabilities.
2. **CFAR loss.** Compare the SNR required by CA-CFAR with the known-noise-power detector, using analytic formulas and Monte Carlo quantile estimates.
3. **Target masking.** Place a target in the reference window and measure how threshold inflation reduces detection. Also examine the limiting performance of two equal-strength targets.

Numerical comparisons include trial counts, differences from theory, and standard errors. The limitations discuss homogeneous-window assumptions, independence, target fluctuations, and validation using synthetic data.

## Running the Project

Use a Python 3 Jupyter kernel with NumPy 2.x, SciPy, Matplotlib, scikit-learn, and ipykernel installed.

```bash
python -m pip install "numpy>=2" scipy matplotlib scikit-learn notebook ipykernel
```

Keep the notebooks and `finallib.py` together. Start Jupyter from this folder.

```bash
python -m notebook
```

For each notebook, restart its kernel and run all cells from top to bottom. Part II creates the `figures` folder and saves its plots automatically. Both notebooks print elapsed runtime in their final code cell.

## Runtime and Verification

The latest runtimes reported by the team are approximately as follows.

| Notebook | Executed code cells | Runtime | Required limit |
| --- | --- | --- | --- |
| Part I | 21 | 30 seconds | Under 5 minutes |
| Part II | 11 | 27 seconds | Under 15 minutes |

Both notebooks passed clean-kernel verification with no errors. They include 12 notebook figures in total. Numerical checks include agreement with the Part I reference results, independent library comparisons, CFAR probability verification, covariance-rank checks, and sequential-detection error matching. Exact elapsed times depend on the machine and appear in each notebook’s output.

## Recorded Demo

**Demo link pending.** Add the recorded walkthrough link before submission. Every team member should explain the portion they contributed.

## Final Submission

- [x] Complete Part I and Part II.
- [x] Complete Bonuses A and D.
- [x] Verify both notebooks on clean kernels within the runtime limits.
- [x] Include the six-page report and supporting figures.
- [x] Record the seed, track, runtimes, and contributions in this README.
- [ ] Complete Andrew’s final review.
- [ ] Add the recorded demo link.
- [ ] Confirm the latest files are uploaded to the repository and submit on Canvas.

