# Log anomaly detection on BGL: performance and calibration under temporal shift

## Research question
When a log anomaly classifier is tested on **later** data than it was trained on,
how much do its performance and its calibration change? ("Calibrated" means: when
the model says 90%, it is right about 90% of the time.)

## Data
- Blue Gene/L supercomputer logs from [Loghub](https://github.com/logpai/loghub):
  4,747,963 log lines, June 2005 to January 2006.
- Lines are grouped into 1-minute windows. Empty minutes are removed,
  which leaves **27,670 windows**.
- A window is labelled *anomaly* if at least one line inside it is an alarm.
- Anomaly rate: 6.64% overall, **8.25% in train** and **4.23% in test**.
  The anomaly rate dropped over time. The reason is unknown.

## Method
- **Temporal split:** first 60% of windows (by time) = train, last 40% = test.
- **Random split (for comparison):** same proportions, shuffled.
- **Features:** TF-IDF (2000 terms) on the window text, fitted on train only
  (no leakage). Numbers and hex addresses are replaced by `NUM` / `HEX`.
- **Models:** Logistic Regression and Random Forest (100 trees), seeds 42, 43, 44.
- **Metrics:** precision and recall (threshold 0.5), PR-AUC, and ECE
  (Expected Calibration Error, 10 bins).
- **Uncertainty:** 95% bootstrap confidence intervals (1000 resamples),
  computed for seed 42 only.

## Results
Point estimates are means over 3 seeds; intervals are from seed 42, so a mean
can fall near an interval edge.

| model  | split  | precision | recall | PR-AUC | ECE    |
|--------|--------|-----------|--------|--------|--------|
| logreg | time   | 0.963 [0.941, 0.981] | 0.776 [0.738, 0.812] | 0.923 [0.897, 0.946] | 0.0088 |
| logreg | random | 0.966 [0.952, 0.981] | 0.827 [0.782, 0.838] | 0.946 [0.926, 0.963] | 0.0090 |
| rf     | time   | 0.953 [0.915, 0.959] | 0.942 [0.913, 0.957] | 0.982 [0.971, 0.988] | 0.0157 |
| rf     | random | 0.992 [0.985, 0.997] | 0.976 [0.961, 0.985] | 0.9985 [0.997, 0.999] | 0.0032 |

Full table: `results/tables/summary.csv`.

Reliability diagrams (seed 42). The number above each point is how many
windows fall in that bin:

![RF, time split](results/figures/reliability_rf_time_seed42.png)
![RF, random split](results/figures/reliability_rf_random_seed42.png)
![LogReg, time split](results/figures/reliability_logreg_time_seed42.png)
![LogReg, random split](results/figures/reliability_logreg_random_seed42.png)

Note: the ECE in the figures is for seed 42 only (RF time 0.0123, RF random 0.0031);
the table shows the mean over 3 seeds.

## Main findings
1. **The random split is too optimistic.** For both models, precision, recall and
   PR-AUC are higher with the random split. For Random Forest, PR-AUC goes from
   0.982 (time) to 0.9985 (random), and the precision intervals do not overlap.
2. **Random Forest finds many more anomalies than Logistic Regression**
   under the time split (recall 0.942 vs 0.776, intervals do not overlap).
3. **Random Forest calibration gets worse under temporal shift**
   (ECE 0.0032 on the random split, 0.0157 on the time split, about 5 times
   higher on average). Logistic Regression calibration is about the same in
   both (0.0090 vs 0.0088).
4. **Under the time split, Random Forest is unsure about many more windows.**
   In seed 42, 714 test windows get a probability between 0.1 and 0.9,
   against 160 with the random split. Its curve is S-shaped:
   low probabilities are too high (the bin at 0.14 contains 381 windows,
   of which only about 1.6% are real anomalies), and high probabilities are too low.

## Hypothesis (not tested)
A Random Forest probability is just the share of trees that vote "anomaly".
It is not trained to give correct probabilities. When the logs change over time,
new word combinations appear, the trees disagree more, and more windows end up
with in-between probabilities that are not reliable. Logistic Regression is
trained to give correct probabilities directly, so it may be less affected.

Finding 4 fits this idea, but we did **not** prove that it is the cause.
Another explanation is also possible: the random split looks well calibrated
partly because neighbouring minutes are almost identical, so the same
patterns appear in both train and test.

Possible next tests: (1) compare the full probability distributions of the two
splits, (2) apply Platt or isotonic recalibration to Random Forest and check
whether the ECE under the time split drops.

## Limitations
- Only one system (BGL), and the labels come from the type of message, so the
  models may learn alarm keywords instead of "abnormal behaviour".
- The gap between random and time split mixes two effects: temporal shift and
  leakage from near-identical neighbouring windows. This study does not separate them.
- Confidence intervals are for one seed only, and 3 seeds is few.
  Logistic Regression with the time split is deterministic, so its std is 0.
- ECE is dominated by the bin near 0, which holds about 95% of the windows.
- Middle bins mostly hold fewer than 80 windows (RF time is the exception:
  its second bin holds 381), so many points on the curves are noisy.
- Precision and recall depend on the 0.5 threshold; PR-AUC does not.
- The drop in anomaly rate from train to test (8.25% to 4.23%) is not explained.

## Reproduce
1. Download `BGL.log` from Loghub and put it in `data/raw/BGL.log`.
2. Create an environment and install the packages:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. Run everything (takes a few minutes):
   ```powershell
   python run_all.py
   ```

## Project structure
```
src/        data.py, features.py, models.py   (data, windows, models)
analysis/   stats.py, calibration.py, summary.py   (bootstrap, ECE, summary table)
results/    tables/ (predictions, summary.csv), figures/ (reliability diagrams)
run_all.py  runs all steps in order
```