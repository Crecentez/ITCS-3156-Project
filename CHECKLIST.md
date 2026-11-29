# Project Checklist: CLT Departure Delays

**Status:** Phases 0–3 done. Next up: models (Phase 4).
**Due date:** ________

## Phase 0: Setup
- [x] Public GitHub repo created and shared with ckelly55-sudo
- [x] Repo cloned locally; commits go out as ckelly55-sudo
- [x] Folder layout: `src/`, `notebooks/`, `data/`, `reports/figures/`
- [x] `README.md`, `requirements.txt`, `.gitignore`
- [x] Python environment with pandas, scikit-learn, matplotlib, seaborn, Jupyter
- [ ] Team signed up on the Project Team Sign-Up Sheet
- [ ] Team members confirmed (solo or two-person) and names added to README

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
- [ ] Baseline: always predict "on time" (~76% accuracy, which shows why accuracy misleads)
- [ ] Model 1: logistic regression, with rationale
- [ ] Model 2: Random Forest or gradient boosting, with rationale
- [ ] Class weights to handle the 24% / 76% imbalance
- [ ] Tune with `RandomizedSearchCV` + `TimeSeriesSplit`, scored on F1 or PR-AUC
- [ ] (Optional) tune the decision threshold

## Phase 5: Results and analysis
- [ ] Metrics table: accuracy, precision, recall, F1, ROC-AUC, PR-AUC
- [ ] ROC and precision-recall curves
- [ ] Confusion matrix per model
- [ ] Feature importance (permutation importance)
- [ ] Error analysis by month, hour, and airline
- [ ] Note the Oct–Dec holiday shift between train and test

## Phase 6: Improvement experiment (weather)
- [ ] Download 2025 hourly KCLT weather from Iowa Environmental Mesonet
- [ ] Join weather to flights by date and hour
- [ ] Retrain both models with weather and compare
- [ ] Explain that observed weather is an upper bound on what a forecast would give

## Phase 7: Report and submission
- [ ] Cover page: title and team member names
- [ ] Introduction: problem and why it matters
- [ ] Data: dataset, EDA visuals, preprocessing
- [ ] Methods: both algorithms and why they were chosen
- [ ] Results: setup, results, comparison, analysis
- [ ] Conclusions, including what you learned
- [ ] References in MLA (BTS, IEM, scikit-learn, 2–3 papers)
- [ ] Acknowledgement: how online resources and AI were used
- [ ] Team contributions (two-person teams only)
- [x] Repo is publicly accessible
- [ ] GitHub link in the report
- [ ] README updated with final results and how to run
- [ ] Export PDF and submit on Canvas
