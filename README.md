# oil-gas-productivity-analysis

Group project (Team 3): analysis of oil and gas well productivity across U.S. states using EIA data. The work is exploratory data analysis, two statistical questions about marginal and high-productivity wells, and three prediction tasks (oil production, non-associated gas production, and rate class).

## Data

| File | What it is |
| --- | --- |
| `data/raw/all-years-states.xls` | Source spreadsheet. `EDA.py` reads this copy. |
| `scripts/all-years-states.csv` | CSV the main scripts read: 37,312 rows, one per state, production year and rate class, covering 1919 to 2009 and 33 state codes. |
| `scripts/all-years-states.xls` | A second copy of the spreadsheet, read by `1_eda_cleaning_test.py`. It is the same size as the `data/raw` copy but not byte-identical. |

Columns: `state`, `prod_year`, `rate_class`, `num_oil_wells`, `oil_prod_BBL` (oil, barrels), `ADgas_prod_MCF` (associated gas, thousand cubic feet), `oil_wells_dayson` (oil well production days), `num_gas_wells`, `NAgas_prod_MCF` (non-associated gas, thousand cubic feet), `conden_prod_BBL` (condensate, barrels), `gas_wells_dayson`.

## Analysis files

The `.py` files are cell scripts (`#%%` markers) written for the VS Code interactive window or Jupyter.

| File | Contents |
| --- | --- |
| `scripts/finalProject_Group3.py` | Main analysis. Cleaning, distributions and trends, correlations, choropleth maps of average oil and non-associated gas production by state, SMART question 1 (share of marginal wells, rate class 5 or below, by state), SMART question 2 (production efficiency against production days for rate classes 15 to 16, with Spearman correlations and an OLS model with state interactions), Task 1 oil production (linear regression on a log target, random forest with recursive feature elimination), Task 2 non-associated gas production (linear regression and random forest), Task 3 rate class (random forest classifier). |
| `scripts/final.py` | Earlier version of the main analysis, filtered to 1995 to 2009 and the states TX, AK, CA and ND. |
| `final.py` | Earlier, shorter version: ANOVA across states, a Pearson test of production against production days, a correlation plot, and a random forest with recursive feature elimination. |
| `scripts/1_eda_cleaning_test.py` | EDA, KMeans clustering with a PCA view, a random forest classifier for marginal wells, a linear regression for oil production, and association rules (mlxtend). Writes `processed_oil_well_data.csv` to the working directory. |
| `scripts/Interactive-1.ipynb` | Notebook export of an interactive session over the same CSV. |
| `oil-gas-productivity-analysis/scripts/EDA.py` | Exploratory script: inspection, missing values, distributions, temporal and correlation analysis, state and rate class breakdowns, outlier checks, and trends by rate class. |
| `oil-gas-productivity-analysis/scripts/1_eda_cleaning_test.py` | Identical copy of `scripts/1_eda_cleaning_test.py`. |
| `oil-gas-productivity-analysis/percentager.png` | Line chart of the share of marginal wells by state and year. |

## How to run

Python 3 with:

```bash
pip install pandas numpy matplotlib seaborn scipy statsmodels scikit-learn plotly
# also: xlrd for the .xls readers, mlxtend for 1_eda_cleaning_test.py, geopandas for EDA.py (imported at the top)
```

The scripts in `scripts/` open the data files by relative path, so run them from that folder:

```bash
cd scripts
python finalProject_Group3.py
```

Or open the file in VS Code or Jupyter and run it cell by cell. `EDA.py` finds `data/raw` on its own and can be run from anywhere.

Notes:

- The random forest with recursive feature elimination in Task 1 refits a 100-tree forest once per eliminated feature, so it takes a long time on the full table.
- Task 1's linear regression prints an implausibly large MAE: it back-transforms predictions from the log scale, and a few predictions are extreme. Read the R2 score on the log scale instead.

## Credits

Group project by Team 3. Contributors, by GitHub handle from the commit history: [omoissy](https://github.com/omoissy), [siddhant1599](https://github.com/siddhant1599), [Manojjj7](https://github.com/Manojjj7).
