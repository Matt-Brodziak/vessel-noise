# Vessel Noise Challenge (Zindi)

## Goal
Predict `share_added_vessel` (0–1) for 1,500 test windows (15 min × 25 bands).
Score = 1 − RMSE on `share_added_vessel`. `score_added_vessel` is for ROC AUC only.
Full competition text: @docs/competition/description.md @docs/competition/data.md @docs/competition/evaluation.md @docs/competition/rules.md

## Hard facts
- Deadline: 13 Dec 2026, 11:30 UTC (13:30 SAST). Prediction and write-up close at the same time.
- 2 submissions per day. Never submit without a CV score in `submissions/log.csv`.
- Open-source tools only. No code sharing outside the team.
- Test windows: no site, no timestamp, no AIS. Blank cell = missing (NaN), never silence.

## Energy rule (critical)
- Do all energy maths in linear units: `E = 10 ** (dB / 10)`. Never add or average dB values.
- Target = sum(added E) / sum(total E) over observed cells of the 25 bands.

## Strategy
- SA training data has no labels. Make synthetic labelled windows that copy the test recipe:
  real SA 15-min background + added passage reference, mixed in linear energy.
- Copy test NaN patterns and band coverage in synthetic windows.

## Stack
- Python 3.11, Polars + PyArrow, NumPy/SciPy, LightGBM, PyTorch (optional CNN).
- Validation: GroupKFold by site and time period. Never random KFold on overlapping windows.
- Plots: Matplotlib, GeoPandas.

## Layout
- `src/io.py` load Parquet, reshape Test.csv to (N, 15, 25)
- `src/energy.py` dB <-> linear, mixing, target
- `src/simulate.py` synthetic mixtures
- `src/features.py`, `src/train.py`
- `notebooks/` EDA and write-up figures
- `submissions/` one CSV per submission + `log.csv` (date, file, CV RMSE, LB score, notes)
- `data/` is not committed.

## Working rules
- Set random seeds. Pin versions in `requirements.txt`.
- Before each submission: check 1,500 rows, ID order matches SampleSubmission, values finite and clipped to [0, 1].
- Record major decisions and their reasons in `docs/decisions.md`.
- Write explanations in simple ASD-STE100 style English: short sentences, active voice.
