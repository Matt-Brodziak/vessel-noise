# Decision log

One line per decision: date, decision, reason.

| Date | Decision | Reason |
|---|---|---|
| 2026-12-02 | Make synthetic labelled windows that copy the test recipe (SA background + added passage, linear energy). | SA data has no labels; the test target is defined by this recipe. |
| 2026-12-02 | Stack: Python 3.11, Polars, LightGBM, GroupKFold by site/period. | Fast on CPU; group split prevents leakage between overlapping windows. |
| 2026-12-02 | All energy maths in linear units (10^(dB/10)). | Target is an energy fraction; dB values do not add. |
| 2026-12-02 | Run Claude Code locally, not on the web. | Data needs a Zindi login and must not go into Git. |


## Data facts (measured)

| Date | Fact | Source |
|---|---|---|
| 2026-12-02 | Test.csv: 1,500 windows, shape (1500, 15, 25) = 15 minutes × 25 bands. | check_setup.py |
| 2026-12-02 | Test bands: 25 third-octave centres, 31.6 Hz to 7943.3 Hz (base-10 grid). | check_setup.py |
| 2026-12-02 | Test missing cells: 3.26% of all cells are NaN. | check_setup.py |
| 2026-12-02 | SA training data: 10 site Parquet files, 1,715,779 rows in total. | Data doc + check_setup.py |
| 2026-12-02 | 01_Richards_Bay.parquet: 1,001,174 rows (about 58% of all SA rows). | check_setup.py |
| 2026-12-02 | 01_Richards_Bay.parquet has 62 TOL bands; the test uses 25. | check_setup.py |

## Decisions from data facts

| Date | Decision | Reason |
|---|---|---|
| 2026-12-02 | Select only the 25 test band centres from each site file. Match them exactly by centre frequency. | The model input must have the same shape and frequencies as the test. |
| 2026-12-02 | Sample the same number of training windows from each site. | Richards Bay has about 58% of the rows. Random sampling makes the model learn mostly one site. |
| 2026-12-02 | GroupKFold with site as the group. | Shows how the model does on sites it did not see. The test site is not known. |
| 2026-12-02 | Add NaN cells to synthetic windows at about the test rate (3.26%). Copy the test NaN pattern where possible. | The model must learn to handle missing cells as they appear in the test. |
| 2026-12-02 | Standard file name: data/raw/SampleSubmission.csv. | One fixed name prevents errors in the submission step. |
