import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from tqdm import tqdm

# ───────── FLAGS ─────────
is_gpu            = False     # True → GPU trees & CatBoost
is_mlp_enabled    = True     # include MLP branch?
remove_anomalies  = False
add_physics_feats = True      # weighted-mean/var + spread features
N_SPLITS, SEED    = 20, 42

# ───────── LOAD DATA ─────────
train_df = pd.read_csv("train.csv")
test_df  = pd.read_csv("test.csv")



# detach test features from ID immediately
test_ids   = test_df.pop("ID").values
test_feats = test_df.copy()          # keep a feature-only frame

# ───────── FEATURE ENGINEERING ─────────
def add_phys_feats(df: pd.DataFrame) -> pd.DataFrame:
    frac_cols = df.columns[:5]                 # Component*_fraction
    # Build property columns in component-major order
    prop_cols = [f"Component{c}_Property{p}"
                 for p in range(1, 11)         # Property1-10
                 for c in range(1, 6)]         # Component1-5

    P = df[prop_cols].to_numpy().reshape(-1, 10, 5).transpose(0, 2, 1)
    # shape: (rows, 5 components, 10 props)
    F = df[frac_cols].to_numpy()[..., None]     # (rows, 5, 1)

    wmean = (F * P).sum(axis=1)                 # (rows, 10)
    wvar  = (F * (P - wmean[:, None, :])**2).sum(axis=1)

    df[[f"wmean_prop{i+1}" for i in range(10)]] = wmean
    df[[f"wvar_prop{i+1}"  for i in range(10)]] = wvar

    # spread between Property1 & Property4 (index 0 & 3)
    # spread = (F[:, :, 0] * np.abs(P[:, :, 0] - P[:, :, 3])).sum(axis=1)
    # df["spread_prop1_4"] = spread

    return df

if add_physics_feats:
    train_df = add_phys_feats(train_df.copy())
    test_feats = add_phys_feats(test_feats.copy())

if remove_anomalies:
    from detect_anomalies import get_anomaly_indices
    train_df = train_df.drop(get_anomaly_indices(train_df))

# ───────── SPLIT FEATURES/TARGETS ─────────
feature_cols = train_df.columns[:55]
blend_cols   = [c for c in train_df.columns if c.startswith("BlendProperty")]
extra_cols   = [c for c in train_df.columns
                if c.startswith(("wmean_", "wvar_", "spread_"))]
all_cols     = list(feature_cols) + (extra_cols if add_physics_feats else [])

X      = train_df[all_cols].to_numpy()
y      = train_df[blend_cols].to_numpy()
X_test = test_feats[all_cols].to_numpy()

n_tgt   = y.shape[1]
n_train, n_test = X.shape[0], X_test.shape[0]

# ───────── CV PREP ─────────
kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

oof_xgb = np.zeros((n_train, n_tgt))
oof_lgb = np.zeros((n_train, n_tgt))
oof_cat = np.zeros((n_train, n_tgt))
test_xgb = np.zeros((n_test, n_tgt))
test_lgb = np.zeros((n_test, n_tgt))
test_cat = np.zeros((n_test, n_tgt))
if is_mlp_enabled:
    oof_mlp  = np.zeros((n_train, n_tgt))
    test_mlp = np.zeros((n_test,  n_tgt))

# ───────── CV LOOP ─────────
for fold, (tr_idx, val_idx) in tqdm(enumerate(kf.split(X), 1),
                                    total=N_SPLITS, desc="Outer CV"):
    X_tr, X_val = X[tr_idx], X[val_idx]
    y_tr, y_val = y[tr_idx], y[val_idx]
    print(f"\nFold {fold}")

    for t in tqdm(range(n_tgt), total=n_tgt, desc="Targets", leave=False):

        # XGBoost
        xgb = XGBRegressor(
            n_estimators=1000, learning_rate=0.05, max_depth=8,
            subsample=0.8, colsample_bytree=0.8,
            device=("cuda" if is_gpu else "cpu"),
            eval_metric="mae", random_state=SEED, early_stopping_rounds=200)
        xgb.fit(X_tr, y_tr[:, t],
                eval_set=[(X_val, y_val[:, t])])
        oof_xgb[val_idx, t] = xgb.predict(X_val)
        test_xgb[:, t]     += xgb.predict(X_test) / N_SPLITS

        # LightGBM
        lgb = LGBMRegressor(
            n_estimators=2000, learning_rate=0.03, num_leaves=128,
            feature_pre_filter=False, min_data_in_leaf=1, subsample=0.8,
            colsample_bytree=0.8, random_state=SEED,
            device=("gpu" if is_gpu else "cpu"), early_stopping_rounds=200)
        lgb.fit(X_tr, y_tr[:, t],
                eval_set=[(X_val, y_val[:, t])],
                eval_metric="l1",)
        oof_lgb[val_idx, t] = lgb.predict(X_val)
        test_lgb[:, t]     += lgb.predict(X_test) / N_SPLITS

        # CatBoost
        cat = CatBoostRegressor(
            iterations=1500, learning_rate=0.03, depth=8,
            l2_leaf_reg=3, loss_function="MAE", eval_metric="MAE",
            random_seed=SEED, task_type=("GPU" if is_gpu else "CPU"),
            od_type="Iter", od_wait=200)
        cat.fit(X_tr, y_tr[:, t], eval_set=(X_val, y_val[:, t]))
        oof_cat[val_idx, t] = cat.predict(X_val)
        test_cat[:, t]     += cat.predict(X_test) / N_SPLITS

    # single MLP per fold
    if is_mlp_enabled:
        mlp = Pipeline([("scale", StandardScaler()),
                        ("mlp", MLPRegressor(
                            hidden_layer_sizes=(128, 64),
                            activation="relu",
                            learning_rate_init=0.01,
                            max_iter=500,
                            early_stopping=True,
                            n_iter_no_change=20,
                            random_state=SEED))])
        mlp.fit(X_tr, y_tr)
        oof_mlp[val_idx, :] = mlp.predict(X_val)
        test_mlp[:, :]     += mlp.predict(X_test) / N_SPLITS

# ───────── CV METRICS ─────────
print("\nOOF MAPE")
print(" XGB :", mean_absolute_percentage_error(y, oof_xgb))
print(" LGB :", mean_absolute_percentage_error(y, oof_lgb))
print(" CAT :", mean_absolute_percentage_error(y, oof_cat))
if is_mlp_enabled:
    print(" MLP :", mean_absolute_percentage_error(y, oof_mlp))

# ───────── STACKING ─────────
final_pred = np.zeros((n_test, n_tgt))
for t in range(n_tgt):
    features_train = [oof_xgb[:, t], oof_lgb[:, t], oof_cat[:, t]]
    features_test  = [test_xgb[:, t], test_lgb[:, t], test_cat[:, t]]
    if is_mlp_enabled:
        features_train.append(oof_mlp[:, t])
        features_test.append(test_mlp[:, t])

    meta_train = np.column_stack(features_train)
    meta_test  = np.column_stack(features_test)
    final_ridge_model = Ridge(alpha=1.0).fit(meta_train, y[:, t])
    final_pred[:, t] = final_ridge_model.predict(meta_test)

# ───────── SUBMISSION ─────────
fname = "submission.csv"
pd.DataFrame(final_pred,
             columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)]
            ).assign(ID=test_ids).to_csv(fname, index=False)
print(f"\nSaved {fname}")
print(pd.read_csv(fname).head())
