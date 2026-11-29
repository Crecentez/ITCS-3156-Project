# Project Checklist: CLT Departure Delays

**Status:** All code is done (Phases 0–6). What's left is the report and submission.
**Due date:** ________

## What's left

### Before writing
- [ ] Fill in the due date above
- [ ] Sign up on the Project Team Sign-Up Sheet
- [ ] Confirm team members (solo, or two-person with Crecentez) and add names to README
- [ ] (Optional) Open the notebooks with the **Python (CLT delays .venv)** kernel and skim the outputs

### Report sections
- [ ] Cover page: title and team member names
- [ ] Introduction: problem and why it matters
- [ ] Data: dataset, EDA visuals, preprocessing. Sources: notebooks 01–02, figures 01–10
- [ ] Methods: baseline + logistic regression, random forest, gradient boosting, and why each was chosen. Sources: notebook 03, `src/models.py`, `reports/results/best_params.json`
- [ ] Results: setup (time split, `TimeSeriesSplit` tuning, Aug–Sep thresholds), metrics, comparison, analysis. Sources: `reports/results/test_metrics.csv`, figures 11–17 (notebook 04)
- [ ] Improvement experiments: recent history and weather, including the upper-bound caveat. Sources: `reports/results/feature_set_metrics.csv`, figures 18–20 (notebook 05)
- [ ] Conclusions, including what you learned
- [ ] References in MLA (BTS on-time data, Iowa Environmental Mesonet, scikit-learn, 2–3 papers)
- [ ] Acknowledgement: how online resources and AI were used
- [ ] Team contributions (two-person teams only)
- [ ] GitHub link in the report

### Wrap-up
- [ ] README: final results summary
- [ ] Export the report as PDF
- [ ] Submit the PDF and GitHub link on Canvas

---

## Done

## Phase 0: Setup
- [x] Public GitHub repo created and shared with ckelly55-sudo
- [x] Repo cloned locally; commits go out as ckelly55-sudo
- [x] Folder layout: `src/`, `notebooks/`, `data/`, `reports/figures/`
- [x] `README.md`, `requirements.txt`, `.gitignore`
- [x] Python environment with pandas, scikit-learn, matplotlib, seaborn, Jupyter

## Phase 1: Get the data
- [x] Download all 12 months of 2025 BTS on-time data
- [x] Filter to CLT departures: 195,425 rows × 35 columns
- [x] Save `data/processed/clt_departures_2025.csv.gz` and push it
- [x] Target checked: 23.9% of 191,629 flown flights left 15+ min late
- [x] Leakage columns listed in README
- [x] Starter notebook loads the data, missing-value table, target rate

## Phase 2: Exploratory data analysis
- [x] Chart: share of flights delayed vs on time
- [x] Chart: delay rate by scheduled departure hour
- [x] Chart: delay rate by month
- [x] Chart: delay rate by day of week
- [x] Chart: delay rate by airline
- [x] Chart: delay rate for top 15 destinations
- [x] Chart: distance distribution
- [x] Chart: correlation heatmap of numeric features
- [x] Chart (optional): delay causes breakdown (EDA only)
- [x] One-sentence takeaway under each chart
- [x] Figures saved to `reports/figures/`

## Phase 3: Preprocessing
- [x] Set aside cancelled and diverted flights, and explain why
- [x] Drop leakage columns from model features
- [x] Features: departure hour, part of day, weekend flag
- [x] Features: days to nearest holiday
- [x] Feature: scheduled CLT departures in the same hour (congestion)
- [x] Encode airline; destination as top 30 + "other"
- [x] Scale numeric features (logistic regression only)
- [x] Time-based split: Jan–Sep train, Oct–Dec test
- [x] Recent-history features (flight number, destination, CLT-wide) from prior days only
- [x] All steps wrapped in a scikit-learn `Pipeline`

## Phase 4: Models
- [x] Baseline: always predict "on time" (78% test accuracy, 0 recall)
- [x] Model 1: logistic regression (trained and tuned)
- [x] Model 2: random forest (trained and tuned)
- [x] Model 3: histogram gradient boosting (trained and tuned)
- [x] Class weights to handle the 24% / 76% imbalance
- [x] Tune with `RandomizedSearchCV` + `TimeSeriesSplit`, scored on F1 or PR-AUC
- [x] Decision threshold tuned for F1 on Aug–Sep

## Phase 5: Results and analysis
- [x] Metrics table: accuracy, precision, recall, F1, ROC-AUC, PR-AUC
- [x] ROC and precision-recall curves
- [x] Confusion matrix per model
- [x] Feature importance (permutation importance)
- [x] Error analysis by month, hour, and airline
- [x] Probability calibration curve
- [x] By-month results covering the Oct–Dec shift (notebook 04)

## Phase 6: Improvement experiment (weather)
- [x] Download 2025 hourly KCLT weather from Iowa Environmental Mesonet
- [x] Join weather to flights by date and hour
- [x] Retrain all models on schedule / + history / + weather and compare
- [x] Upper-bound caveat noted in notebook 05

## Repo
- [x] Repo is publicly accessible
- [x] README: data, features, models, layout, how to run
- [x] All commits authored by ckelly55-sudo
