# ---------------------------------------------------------------
#  solution_fe_fixed.py  •  LightGBM + physics features
#  • handles 'ID' column in test.csv
#  • proper early_stopping_rounds usage
# ---------------------------------------------------------------
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.linear_model import Ridge
from tqdm import tqdm

# ---------------- CONFIG ----------------
N_SPLITS  = 5
RND_SEED  = 42
LGB_PARAMS = dict(
    n_estimators      = 2000,
    learning_rate     = 0.03,
    num_leaves        = 128,
    max_depth         = -1,
    min_data_in_leaf  = 1,
    min_gain_to_split = 0.0,
    feature_pre_filter= False,
    subsample         = 0.8,
    colsample_bytree  = 0.8,
    random_state      = RND_SEED,
    early_stopping_rounds=200,      # <- correct place
)

# ---------------- LOAD ------------------
train_df = pd.read_csv("train.csv")
test_df  = pd.read_csv("test.csv")

if 'ID' in test_df.columns:                 # drop ID but remember row count
    test_df = test_df.drop(columns='ID')
n_test_rows = len(test_df)

FEATURE_COLS = train_df.columns[:55]        # 5 fractions + 50 props
TARGET_COLS  = train_df.columns[55:]        # 10 blend props

# ---------------- FEATURE ENG. -----------
def add_physics_features(df):
    frac_cols     = FEATURE_COLS[:5]
    property_cols = FEATURE_COLS[5:]        # 50 columns

    P = df[property_cols].values.reshape(-1, 5, 10)   # (rows, comps, props)
    F = df[frac_cols].values[..., None]               # (rows, comps, 1)

    w_mean = (F * P).sum(axis=1)                      # (rows, 10)
    w_var  = (F * (P - w_mean[:, None, :])**2).sum(axis=1)

    df[[f"wmean_prop{i+1}" for i in range(10)]] = w_mean
    df[[f"wvar_prop{i+1}"  for i in range(10)]] = w_var
    return df

train_fe = add_physics_features(train_df.copy())
test_fe  = add_physics_features(test_df.copy())

ALL_FEATS = train_fe.columns.difference(TARGET_COLS)

X       = train_fe[ALL_FEATS].values
y       = train_fe[TARGET_COLS].values
X_test  = test_fe[ALL_FEATS].values

# ---------------- CV + LGBM --------------
kf         = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RND_SEED)
n_targets  = y.shape[1]

oof        = np.zeros_like(y, dtype=float)
test_pred  = np.zeros((X_test.shape[0], n_targets))

for t in tqdm(range(n_targets), desc="Targets"):
    fold_preds = np.zeros((X_test.shape[0], N_SPLITS))
    for fold, (tr_idx, val_idx) in enumerate(kf.split(X), 1):
        model = LGBMRegressor(**LGB_PARAMS)
        model.fit(
            X[tr_idx], y[tr_idx, t],
            eval_set=[(X[val_idx], y[val_idx, t])],
            eval_metric="l1",
        )
        oof[val_idx, t]        = model.predict(X[val_idx])
        fold_preds[:, fold-1]  = model.predict(X_test)

    test_pred[:, t] = fold_preds.mean(axis=1)
    mape = mean_absolute_percentage_error(y[:, t], oof[:, t])
    print(f"Target {TARGET_COLS[t]}  CV MAPE: {mape:.4f}")

overall = mean_absolute_percentage_error(y, oof)
print(f"\nOverall CV MAPE (10 targets): {overall:.4f}")

# ---------------- optional ridge stack ---
stacked_test = np.empty_like(test_pred)
for t in range(n_targets):
    ridge = Ridge(alpha=1.0)
    ridge.fit(oof[:, [t]], y[:, t])
    stacked_test[:, t] = ridge.predict(test_pred[:, [t]])

# ---------------- SAVE SUBMISSION --------
submission = pd.DataFrame({'ID': np.arange(1, n_test_rows + 1, dtype=int)})
submission[TARGET_COLS] = stacked_test
submission.to_csv("submission_fe.csv", index=False)
print("Saved submission_fe.csv")
