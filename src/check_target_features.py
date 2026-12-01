"""Re-run the final evaluation from src/generate_all_visualizations.py (same params, split, imputation),
with and without the loc_mean_* and neighbor_<target> features. Read-only on the repo.

Usage (from the repo root):
    python src/check_target_features.py data/processed/master_dataset_ultimate.csv
"""
import sys
import numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import r2_score, mean_squared_error
from xgboost import XGBRegressor

df = pd.read_csv(sys.argv[1])
targets = ['Total Alkalinity', 'Electrical Conductance', 'Dissolved Reactive Phosphorus']
params = {
    'Total Alkalinity': {'subsample': 0.6, 'reg_lambda': 50, 'reg_alpha': 0.5, 'min_child_weight': 20, 'max_depth': 4, 'learning_rate': 0.01},
    'Electrical Conductance': {'subsample': 0.75, 'reg_lambda': 50, 'reg_alpha': 0, 'min_child_weight': 5, 'max_depth': 3, 'learning_rate': 0.01},
    'Dissolved Reactive Phosphorus': {'subsample': 0.75, 'reg_lambda': 50, 'reg_alpha': 5, 'min_child_weight': 10, 'max_depth': 2, 'learning_rate': 0.01},
}
drop = targets + ['Latitude', 'Longitude', 'Sample Date', 'spatial_cluster', 'lat_bin', 'lon_bin', 'spatial_group']
df['spatial_group'] = df['Latitude'].astype(str) + "_" + df['Longitude'].astype(str)
for c in df.columns:
    if df[c].dtype == 'object' and c not in drop:
        df[c] = pd.factorize(df[c])[0]
feats_all = [c for c in df.columns if c not in drop]
target_derived = ['loc_mean_alk', 'loc_mean_cond', 'loc_mean_phos', 'neighbor_alkalinity', 'neighbor_conductance', 'neighbor_phosphorus']
for label, feats in [('as committed', feats_all), ('without loc_mean_* and neighbor_<target>', [f for f in feats_all if f not in target_derived])]:
    print(f"--- {label} ({len(feats)} features)")
    for t in targets:
        d = df.dropna(subset=[t])
        X, y, g = d[feats], d[t], d['spatial_group']
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42).split(X, y, g))
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        med = Xtr.median(); Xtr = Xtr.fillna(med); Xte = Xte.fillna(med)
        m = XGBRegressor(n_estimators=500, random_state=42, n_jobs=-1, **params[t]).fit(Xtr, y.iloc[tr])
        p = m.predict(Xte)
        print(f"{t:32s} R2={r2_score(y.iloc[te], p):.3f} RMSE={mean_squared_error(y.iloc[te], p)**0.5:.2f} test_stations={g.iloc[te].nunique()}")
