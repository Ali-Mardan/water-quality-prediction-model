# River Water Quality Prediction (EY AI & Data Challenge)

Predicting three water quality measures for South African rivers from satellite and climate data, with XGBoost, for the EY AI & Data Challenge.

![Actual vs predicted values on the held-out stations](models/ML_project_submission/plots/eval_actual_vs_predicted.png)

## The problem

South Africa samples river water at fixed monitoring stations, and sampling is sparse in time and place. The challenge was to predict three measures at sites and dates without a sample:

- **Total alkalinity (TA)**
- **Electrical conductance (EC)**, a proxy for dissolved salts
- **Dissolved reactive phosphorus (DRP)**, a nutrient linked to fertilizer runoff

All three are dissolved in the water, so a satellite cannot see them directly. The model has to learn them from indirect signals: land cover, terrain, soil, rainfall and the spectral signature of the surrounding area.

The training data has 9,319 samples from 162 stations, taken between 2011 and 2015.

![Where the stations are and what they measure](models/ML_project_submission/plots/eda_spatial_map.png)

## Approach

1. **Features.** Scripts in `models/ML_project_submission/feature_extraction_ali/` and `src/` pull Landsat bands and TerraClimate climate variables for each sample from the Microsoft Planetary Computer, then derive spectral indices (for example NDTI, MNDWI and a SWIR-based carbonate index), rolling 3- and 6-month rainfall, soil and terrain variables, land-cover shares and seasonal terms. The final table, `data/processed/master_dataset_ultimate.csv`, has 80+ features.
2. **Validation by station, not by row.** A random split puts samples from the same station in both train and test, so the model can memorize places. The final evaluation holds out 20% of the stations (`GroupShuffleSplit`, grouped by coordinates). Missing values are filled with medians computed on the training stations only.
3. **One model per target.** Three XGBoost regressors, each tuned separately. Deep trees fit the training stations almost perfectly and do worse on the held-out ones, so the final models are shallow (depth 2 to 4) with strong L2 regularization (`reg_lambda=50`).
4. **Other models tried.** Random forest, gradient boosting and ridge baselines, an LSTM and Nixtla's TimeGPT are in `src/` and `reports/`.

![Train vs held-out R² as tree depth grows](reports/model_overfitting_analysis.png)

## Result

On the held-out stations (33 of 162):

| Target | R² | RMSE |
|---|---|---|
| Electrical conductance | 0.75 | 160.95 |
| Total alkalinity | 0.70 | 38.79 |
| Dissolved reactive phosphorus | 0.56 | 0.66 (log scale) |

DRP is modelled as log(1 + value), so its RMSE is in log units. The scores come from `reports/technical_report.md`; re-running the evaluation code gives the same values to two decimals.

### What these numbers depend on

The strongest features are `loc_mean_*` (an average of the target at the station) and `neighbor_*` (the target at nearby stations). Both are built from measured target values. For a station that has never been sampled, those values would not exist.

`src/check_target_features.py` re-runs the same evaluation without those six features. R² on the held-out stations falls to 0.18 for TA, 0.06 for EC and 0.10 for DRP. So the satellite and climate features alone explain little of the variation at new stations. The 0.56 to 0.75 range applies where nearby or past measurements are available.

![Top 10 features by XGBoost gain for each target](models/ML_project_submission/plots/eval_feature_importance.png)

### More plots

| | |
|---|---|
| ![Target distributions](models/ML_project_submission/plots/eda_target_distributions.png) | ![Correlation heatmap](models/ML_project_submission/plots/eda_correlation_heatmap.png) |
| Target distributions (log scale) | Correlations between key features and targets |
| ![Spatial residuals](models/ML_project_submission/plots/eval_spatial_residuals.png) | ![Tuning curves](reports/tuning_curves_all_targets.png) |
| Absolute error at each held-out station | Tuning curves for all three targets |

## Repository layout

- `data/raw/`, `data/processed/`: the challenge data and the feature tables built from it
- `notebooks/`: Landsat and TerraClimate extraction and the modelling notebook
- `src/`: feature extraction, training, tuning and plotting scripts
- `models/ML_project_submission/`: the submitted feature scripts, final dataset and plots
- `reports/`: the technical report, baseline results and tuning plots

## Run it

```bash
pip install -r src/requirements.txt
python src/check_target_features.py data/processed/master_dataset_ultimate.csv
```

`src/model_timegpt.py` needs a Nixtla key in the `NIXTLA_API_KEY` environment variable.

## Stack

Python, pandas, XGBoost, scikit-learn, Landsat and TerraClimate via the Microsoft Planetary Computer, matplotlib, seaborn.

## License

MIT, see [LICENSE](LICENSE).
