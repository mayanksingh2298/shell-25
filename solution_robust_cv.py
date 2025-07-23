import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
import pickle
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor, log_evaluation
from catboost import CatBoostRegressor
from tqdm import tqdm
from scipy.optimize import minimize
import torch
from utils import train_custom_mlp, optimize_predictions_for_mape, weighted_mse_objective, mse_objective
# Set torch to use single thread to avoid segmentation faults
SYNTHETIC_PATH = "synthetic_blends.csv"
torch.set_num_threads(1)
import os
os.system("mkdir -p subs")
os.system("mkdir -p subs/oof")
os.system("mkdir -p subs/test")

use_svr           = False      # include SVR?
use_et            = False      # include Extra Trees?
use_rf            = False      # include Random Forest?
is_gpu            = False     # True → GPU trees & CatBoost
use_weights_in_loss = False    # False → weighted MSE (1/|y| weights), False → standard MSE
remove_anomalies  = False
add_physics_feats = True      # weighted-mean/var + spread features
drop_frac_cols    = False     # drop fraction columns from dataframe
use_syn_to_train  = False
predict_syn       = False
use_autogluon     = False

# ───────── FLAGS ─────────
is_mlp_enabled    = False      # include MLP branch?
use_lgbm          = False      # include LightGBM?
use_cat           = False      # include CatBoost?
use_independent_mlp = True
use_pfn_transformer = False
use_xgb           = False      # include XGBoost?

N_SPLITS, SEED    = 20, 42
ridge_alpha       = 0.01 if use_xgb and use_rf and use_et and use_svr else 1.0
if use_pfn_transformer:
    ridge_alpha = 10
is_clamp          = -1 if use_xgb and use_rf and use_et and use_svr else -1
local_preds_clamper = 1e-10
print(f"ridge_alpha: {ridge_alpha}")
print(f"is_clamp: {is_clamp}")

# ───────── LOAD DATA ─────────
# train_df = pd.read_csv("train_head.csv")
train_df = pd.read_csv("train.csv")
test_df  = pd.read_csv("test.csv")



class MAPEMetric:
    # def get_profit(self, y_true, y_pred):
    #     return mean_absolute_percentage_error(y_true, y_pred)
    
    def is_max_optimal(self):
        return False 

    def evaluate(self, approxes, target, weight):            
        assert len(approxes) == 1
        assert len(target) == len(approxes[0])
        
        penalty = 0


        epsilon = 1e-10
        y_true_abs = np.abs(target)
        approx = approxes[0]
        score = np.mean(np.abs(approx - target) / (np.maximum(y_true_abs, epsilon)))
        return score + penalty, 1

    def get_final_error(self, error, weight):
        return error
    
def lgbm_mape(preds, labels):
    return "mape", mean_absolute_percentage_error(preds,labels), False

# detach test features from ID immediately
test_ids   = test_df.pop("ID").values
test_feats = test_df.copy()          # keep a feature-only frame

# ───────── DISTRIBUTION-AWARE CV CLASS ─────────
class DistributionAwareCV:
    """
    Cross-validation that creates validation sets more similar to test distribution
    """
    def __init__(self, n_splits=5, test_data=None, stratify_col=None, random_state=42):
        self.n_splits = n_splits
        self.test_data = test_data
        self.stratify_col = stratify_col
        self.random_state = random_state
        self.clamp = 1e-2  # Always force samples with any target < clamp into train
    
    def split(self, X, y=None, df=None):
        """Create distribution-aware splits, always keeping any sample with any target < clamp in train."""
        n_samples = X.shape[0]
        
        # Identify indices where any target is less than clamp
        if y is not None:
            # y shape: (n_samples, n_targets)
            y = np.asarray(y)
            force_train_mask = (np.abs(y) < self.clamp).any(axis=1)
            force_train_indices = np.where(force_train_mask)[0]
            candidate_indices = np.where(~force_train_mask)[0]
        else:
            force_train_indices = np.array([], dtype=int)
            candidate_indices = np.arange(n_samples)
        
        if self.stratify_col is not None and df is not None:
            stratify_values = df.iloc[candidate_indices][self.stratify_col].values
            bins = np.percentile(stratify_values, np.linspace(0, 100, 6))
            bin_indices = np.digitize(stratify_values, bins) - 1
            bin_indices = np.clip(bin_indices, 0, 4)
            skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
            for train_idx, val_idx in skf.split(X[candidate_indices], bin_indices):
                # Map back to original indices
                train_idx_full = np.concatenate([force_train_indices, candidate_indices[train_idx]])
                val_idx_full = candidate_indices[val_idx]
                yield np.sort(train_idx_full), np.sort(val_idx_full)
        else:
            kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
            for train_idx, val_idx in kf.split(X[candidate_indices]):
                train_idx_full = np.concatenate([force_train_indices, candidate_indices[train_idx]])
                val_idx_full = candidate_indices[val_idx]
                yield np.sort(train_idx_full), np.sort(val_idx_full)

# ───────── FEATURE ENGINEERING ─────────
def add_redlich_kister_features(df):
    # Extract component fractions and properties
    fractions = df[['Component1_fraction', 'Component2_fraction', 
                   'Component3_fraction', 'Component4_fraction', 'Component5_fraction']].values
    
    # Property arrays for each component (10 properties × 5 components)
    properties = df[[f"Component{c}_Property{p}" for p in range(1,11) for c in range(1,6)]]
    properties = properties.values.reshape(-1, 10, 5).transpose(0, 2, 1)

    rk_features = []
    
    # Binary interaction terms for all component pairs
    for i in range(5):
        for j in range(i+1, 5):
            xi, xj = fractions[:, i], fractions[:, j]
            
            # For each property
            for p in range(10):
                pi, pj = properties[:, i, p], properties[:, j, p]
                
                # Redlich-Kister excess terms
                excess_0 = xi * xj * (pi - pj)  # A₀ term
                # excess_0 = pi*pj)  # A₀ term
                excess_1 = xi * pi - xj*pj # A₁ term  
                # excess_2 = xi * xj * (xi - xj)**2 * (pi - pj)  # A₂ term
                
                rk_features.extend([excess_0, excess_1])
                # rk_features.extend([excess_0])

    
    return np.column_stack(rk_features)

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
    wssquares = (F * P**2).sum(axis=1)
    wvar  = (F * (P - wmean[:, None, :])**2).sum(axis=1)
    
    # # Add interaction term between Component2_fraction and Component4_fraction
    # # This captures the specific interaction effect between components 2 and 4
    # df['frac_prod_frac2_frac4'] = df['Component2_fraction'] * df['Component4_fraction']
    
    # Harmonic mean (weighted)
    epsilon = 1e-10  # To avoid division by zero
    whmean = 1.0 / ((F / (P + epsilon)).sum(axis=1) + epsilon)
    
    # Log-sum-exp (weighted)
    wlse = np.log(np.sum(F * np.exp(P), axis=1) + epsilon)
    
    # Weighted Root Mean Square
    wrms = np.sqrt(wssquares)

    # doesn't help target 6
    df[[f"wmean_prop{i+1}" for i in range(10)]] = wmean
    df[[f"wssquares_prop{i+1}" for i in range(10)]] = wssquares
    df[[f"wvar_prop{i+1}"  for i in range(10)]] = wvar

    # df[["whmean_prop{i+1}" for i in range(10)]] = whmean
    # df[["wlse_prop{i+1}" for i in range(10)]] = wlse
    # df[["wrms_prop{i+1}" for i in range(10)]] = wrms

    # spread between Property1 & Property4 (index 0 & 3)
    # spread = (F[:, :, 0] * np.abs(P[:, :, 0] - P[:, :, 3])).sum(axis=1)
    # df["spread_prop1_4"] = spread
    # Add Redlich-Kister interaction features
    rk_features = add_redlich_kister_features(df)
    # rk_columns = [f"rk_pair{i}_{j}_prop{p}_term{t}" 
    #               for i in range(5) for j in range(i+1,5) 
    #               for p in range(1,11) for t in range(3)]
    rk_columns = [f"rk_pair{i}_{j}_prop{p}_term{t}" 
                  for i in range(5) for j in range(i+1,5) 
                  for p in range(1,11) for t in range(rk_features.shape[1]//100)]
    
    # REPLACE original component properties with fraction-weighted scores
    # Instead of keeping individual component properties, use weighted versions
    for c in range(1, 6):  # Components 1-5
        for p in range(1, 11):  # Properties 1-10
            col_name = f"Component{c}_Property{p}"
            # Replace with fraction-weighted property: fraction * property
            df[col_name] = df[f"Component{c}_fraction"] * df[col_name]

    # Add range each property across components
    # for p in range(1, 11):  # Properties 1-10
    #     # Extract property p for all components
    #     prop_cols = [f"Component{c}_Property{p}" for c in range(1, 6)]
        
    #     # Calculate max and min for each property
    #     # df[f"max_prop{p}"] = df[prop_cols].max(axis=1)
    #     # df[f"min_prop{p}"] = df[prop_cols].min(axis=1)
        
    #     # Calculate range (max-min) for each property
    #     df[f"range_prop{p}"] = df[prop_cols].max(axis=1) - df[prop_cols].min(axis=1)

    # Add Centered Log Ratio (CLR) transformation of component fractions
    # CLR helps handle compositional data by transforming it to be unconstrained
    # Formula: clr(x) = [log(x1/g(x)), log(x2/g(x)), ..., log(xn/g(x))]
    # where g(x) is the geometric mean of the components
    
    # Extract fraction columns
    fractions = df[frac_cols].values
    
    # Calculate geometric mean for each row (avoiding zeros with small epsilon)
    epsilon = 1e-10
    fractions_safe = np.maximum(fractions, epsilon)  # Avoid log(0)
    geom_mean = np.exp(np.mean(np.log(fractions_safe), axis=1, keepdims=True))
    
    # Calculate CLR transformation
    clr_values = np.log(fractions_safe / geom_mean)
    
    # Add CLR features to dataframe
    # doesn't help target 6
    for i, col in enumerate(frac_cols):
        df[f"clr_{col}"] = clr_values[:, i]

    # Add entropy as a blend-diversity feature
    # Formula: Entropy = -Σx ln(x) where x are the component fractions
    # Higher entropy indicates more diverse blends
    
    # Extract fraction columns and ensure no zeros (use epsilon to avoid log(0))
    fractions = df[frac_cols].values
    fractions_safe = np.maximum(fractions, epsilon)
    
    # Calculate entropy for each row: -Σx ln(x)
    entropy = -np.sum(fractions_safe * np.log(fractions_safe), axis=1)
    
    # # Add entropy feature to dataframe
    # df["blend_entropy"] = entropy

    rk_df = pd.DataFrame(rk_features, columns=rk_columns, index=df.index)
    df = pd.concat([df, rk_df], axis=1)

    # Add max, min, and range of component fractions
    # These features capture the extremes and spread of component fractions
    # df['max_frac'] = df[frac_cols].max(axis=1)
    # df['min_frac'] = df[frac_cols].min(axis=1)
    # df['range_frac'] = df[frac_cols].max(axis=1) - df[frac_cols].min(axis=1)
 
    # Add product terms for component fractions (fi * fj)
    # These capture interaction effects between component fractions
    # for i in range(5):
    #     for j in range(i+1, 5):
    #         col_i = f"Component{i+1}_fraction"
    #         col_j = f"Component{j+1}_fraction"
    #         df[f"frac_prod_{i+1}_{j+1}"] = df[col_i] * df[col_j]
    
    # # Add squared fraction terms
    # for i in range(5):
    #     col = f"Component{i+1}_fraction"
    #     df[f"frac_sq_{i+1}"] = df[col] ** 2

    # Add to feature engineering
    # df['high_comp4'] = (df['Component4_fraction'] > 0.4).astype(int)
    # df['high_comp2'] = (df['Component2_fraction'] > 0.4).astype(int) 
    # df['high_comp3'] = (df['Component3_fraction'] > 0.4).astype(int)

    return df
train_df_orig = train_df.copy()
test_feats_orig  = test_feats.copy()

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
                if c.startswith(("wmean_", "wvar_", "wssquares_", "wlse_", "wrms_", "whmean_", "spread_", "rk_", "clr_", "max_", "min_", "range_", "blend_entropy", "high_comp", "max_frac", "min_frac", "range_frac", "frac_prod_", "frac_sq_"))]
all_cols     = list(feature_cols) + (extra_cols if add_physics_feats else [])
index_original = 55
try:
    firsindex_of_rk_cols = all_cols.index("rk_pair0_1_prop1_term0")
except Exception as e:
    firsindex_of_rk_cols = -1



# --- SYNTHETIC BLENDS PREDICTION ---
print("\nProcessing synthetic_blends.csv for ensemble predictions...")
syn_df = pd.read_csv(SYNTHETIC_PATH)
# Feature engineering (same as for test)
syn_feats = add_phys_feats(syn_df.copy())
# Use the same feature columns as for test
syn_X = syn_feats[all_cols].to_numpy()
syn_y = syn_df[blend_cols].to_numpy()

X      = train_df[all_cols].to_numpy()
X_orig = train_df_orig.to_numpy()
y      = train_df[blend_cols].to_numpy()

if use_syn_to_train:
    # Sample 20% of synthetic data
    np.random.seed(SEED)
    sample_size = int(0.02 * syn_X.shape[0])
    sample_indices = np.random.choice(syn_X.shape[0], size=sample_size, replace=False)
    syn_X = syn_X[sample_indices]
    syn_y = syn_y[sample_indices]
    print(f"Sampled {sample_size} rows ({sample_size/syn_df.shape[0]:.1%}) from synthetic data")
    X = np.concatenate([X, syn_X], axis=0)
    y = np.concatenate([y, syn_y], axis=0)

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")

X_test = test_feats[all_cols].to_numpy()
X_test_orig = test_feats_orig.to_numpy()
n_tgt   = y.shape[1]
n_train, n_test = X.shape[0], X_test.shape[0]

# ───────── CV PREP WITH DISTRIBUTION-AWARE CV ─────────
# Replace the standard KFold with distribution-aware CV
kf = DistributionAwareCV(n_splits=N_SPLITS, test_data=X_test, stratify_col='Component5_fraction', random_state=SEED)
print("Using distribution-aware CV that considers test distribution similarity")

if use_xgb:
    oof_xgb = np.zeros((n_train, n_tgt))
    test_xgb = np.zeros((n_test, n_tgt))
    syn_xgb = np.zeros((syn_X.shape[0], n_tgt))
if use_lgbm:
    oof_lgb = np.zeros((n_train, n_tgt))
    test_lgb = np.zeros((n_test, n_tgt))
    syn_lgb = np.zeros((syn_X.shape[0], n_tgt))
if use_cat:
    oof_cat = np.zeros((n_train, n_tgt))
    test_cat = np.zeros((n_test, n_tgt))
    syn_cat = np.zeros((syn_X.shape[0], n_tgt))
if use_rf:
    oof_rf = np.zeros((n_train, n_tgt))
    test_rf = np.zeros((n_test, n_tgt))
    syn_rf = np.zeros((syn_X.shape[0], n_tgt))
if use_et:
    oof_et = np.zeros((n_train, n_tgt))
    test_et = np.zeros((n_test, n_tgt))
    syn_et = np.zeros((syn_X.shape[0], n_tgt))
if use_svr:
    oof_svr = np.zeros((n_train, n_tgt))
    test_svr = np.zeros((n_test, n_tgt))
    syn_svr = np.zeros((syn_X.shape[0], n_tgt))
if is_mlp_enabled:
    oof_mlp  = np.zeros((n_train, n_tgt))
    test_mlp = np.zeros((n_test,  n_tgt))
    syn_mlp = np.zeros((syn_X.shape[0], n_tgt))
if use_pfn_transformer:
    oof_pfn = np.zeros((n_train, n_tgt))
    test_pfn = np.zeros((n_test,  n_tgt))
    syn_pfn = np.zeros((syn_X.shape[0], n_tgt))
if use_independent_mlp:
    oof_mlp_ind = np.zeros((n_train, n_tgt))
    test_mlp_ind = np.zeros((n_test,  n_tgt))
    syn_mlp_ind = np.zeros((syn_X.shape[0], n_tgt))
if use_autogluon:
    oof_autogluon = np.zeros((n_train, n_tgt))
    test_autogluon = np.zeros((n_test,  n_tgt))
    syn_autogluon = np.zeros((syn_X.shape[0], n_tgt))

# ───────── CV LOOP ─────────
for fold, (tr_idx, val_idx) in tqdm(enumerate(kf.split(X, y, train_df), 1),
# for fold, (tr_idx, val_idx) in tqdm(enumerate(kf.split(X), 1),
                                    total=N_SPLITS, desc="Outer CV"):
    # if fold not in [2]:
    #     continue
    
    X_tr, X_val = X[tr_idx], X[val_idx]
    X_tr_orig, X_val_orig = X_orig[tr_idx], X_orig[val_idx]
    
    y_tr, y_val = y[tr_idx], y[val_idx]

    
    
    # Print distribution info for Component5_fraction
    comp5_train = train_df.iloc[tr_idx]['Component5_fraction']
    comp5_val = train_df.iloc[val_idx]['Component5_fraction']
    comp5_test = test_feats['Component5_fraction']
    print(f"Component5_fraction means - Train: {comp5_train.mean():.4f}, Val: {comp5_val.mean():.4f}, Test: {comp5_test.mean():.4f}")

    for t in tqdm(range(n_tgt), total=n_tgt, desc="Targets", leave=False):

        # if t in [0,1,3,4]:
        # # if t in [1,3,4]:
        #     X_tr = X_tr[:,:firsindex_of_rk_cols]
        #     X_val = X_val[:,:firsindex_of_rk_cols]
        # else:
        #     firsindex_of_rk_cols=9999999
        
        
        # 6, 7, 8, 2, 4
        # if t not in [4, ]:
        #     continue

        
        monotone_constraints = "(0,0,0,1,0)"
        # if t in [6]:
        #     monotone_constraints = "(0,0,1,0,0)"
        if t in [8,2,0]:
            monotone_constraints = "(0,0,0,0,1)"

        # Find indices where y_val is less than 1e-3
        small_val_indices = np.where(np.abs(y_val[:,t]) < 1e-3)[0]
        # if len(small_val_indices) > 0:
        #     print(f"Found {len(small_val_indices)} validation samples with values < 1e-3")
        #     print(f"Indices: {small_val_indices}")
        #     print(f"Values: {y_val[small_val_indices,t]}")
        # else:
        #     print("No validation samples with values < 1e-3")
        
        small_tr_indices = np.where(np.abs(y_tr[:,t]) < 1e-3)[0]
        # if len(small_tr_indices) > 0:
        #     print(f"Found {len(small_tr_indices)} training samples with values < 1e-3")
        #     print(f"Values: {y_tr[small_tr_indices,t]}")
        # else:
        #     print("No training samples with values < 1e-3")
        #     print(f"\nFold {fold}")


        # XGBoost
        if use_xgb:
            # Select custom objective based on use_weights_in_loss flag
            custom_obj = weighted_mse_objective if use_weights_in_loss else mse_objective
            
            xgb = XGBRegressor(
                n_estimators=50000, learning_rate=0.014881912802950682, max_depth=3,
                # subsample=0.6115574105380578, colsample_bytree=0.6897830657781135,
                # min_child_weight=9, reg_alpha=0.002812276197308406, reg_lambda=0.39354102377910793, 
                early_stopping_rounds=5000,
                device=("cuda" if is_gpu else "cpu"),
                objective=custom_obj,  # Use custom objective for weighted MSE or standard MSE
                eval_metric="mape",  # Use RMSE as evaluation metric for MSE-based objectives
                random_state=SEED, 
                monotone_constraints=monotone_constraints,
                # reg_lambda=1,
            )
            
            xgb.fit(X_tr, y_tr[:, t],
                    eval_set=[(X_val, y_val[:, t])],
                    verbose=False)
            oof_xgb[val_idx, t] = xgb.predict(X_val)
            # syn_xgb[:, t]     += xgb.predict(syn_X) / N_SPLITS

            print("CALCULATING MAPE AGAIN XGB")
            print(mean_absolute_percentage_error(y_val[:, t], oof_xgb[val_idx, t]))

            # import pdb;pdb.set_trace()

            test_xgb[:, t]     += xgb.predict(X_test) / N_SPLITS




        # LightGBM
        if use_lgbm:
            # Calculate sample weights for weighted MSE
            if True:
                sample_weights = 1.0 / (np.abs(y_tr[:, t]) + 1e-8)
                sample_weights = sample_weights / sample_weights.mean()  # Normalize
            else:
                sample_weights = None
                
            lgb = LGBMRegressor(
                n_estimators=1000, 
                learning_rate=0.03, 
                # max_depth=-1,
                # num_leaves=128,
                # feature_pre_filter=False, 
                # min_data_in_leaf=1, 
                # subsample=0.8,
                # colsample_bytree=0.8, 
                random_state=SEED,
                device=("gpu" if is_gpu else "cpu"),
                objective="regression",  # Use standard MSE objective
                metric = "mape",
                verbose=-1)           # Use RMSE metric
            lgb.fit(X_tr, y_tr[:, t],
                    eval_set=[(X_val, y_val[:, t])],
                    # eval_metric="mape",
                    eval_metric=lgbm_mape,
                    sample_weight=sample_weights,
                    # callbacks=[log_evaluation(period=1)]
                    )
            oof_lgb[val_idx, t] = lgb.predict(X_val)
            test_lgb[:, t]     += lgb.predict(X_test) / N_SPLITS
            # syn_lgb[:, t]     += lgb.predict(syn_X) / N_SPLITS

            print("CALCULATING MAPE AGAIN LGBM")
            print(mean_absolute_percentage_error(y_val[:, t], oof_lgb[val_idx, t]))

            # import pdb;pdb.set_trace()

        # CatBoost
        if use_cat:
            # Calculate sample weights for weighted MSE
            if use_weights_in_loss:
                # sample_weights = 1.0 / (np.abs(y_tr[:, t]) + 1e-8)
                # sample_weights = sample_weights / sample_weights.mean()  # Normalize
                # Give weight 10 to samples where abs(y) is less than 1e-3 and weight 1 to others
                # sample_weights = np.ones(len(y_tr[:, t]))
                # small_values_mask = np.abs(y_tr[:, t]) < 1e-3
                # sample_weights[small_values_mask] = 100.0
                # # Mean normalize the weights
                # sample_weights = sample_weights / sample_weights.mean()

                # Calculate sample weights using -log(|y_true| + epsilon) formula
                epsilon = 1e-8
                sample_weights = -np.log(np.abs(y_tr[:, t]) + epsilon)
                
                # Normalize weights to have mean 1.0
                sample_weights = sample_weights / sample_weights.mean()
                
                # Clip extremely large weights to avoid numerical instability
                max_weight = 100.0
                sample_weights = np.clip(sample_weights, 0, max_weight)
            else:
                sample_weights = None
                


            # if t in [0, 1, 3, 5, 8]:
            #     monotone_constraints = "(0,0,0,1,1)"
            # elif t in [2, 6, 7, 4]:
            #     monotone_constraints = "(0,-1,0,1,0)"
            # elif t in [9]:
            #     monotone_constraints = "(0,0,0,1,0)"
            # else:
            #     raise Exception()

            # Create log filename with fold and target information
            log_filename = f"logs/catboost_logs_fold{fold}_target{t}.log"
            # depth 6 seems to help target 6
            cat = CatBoostRegressor(
                    iterations=10000, learning_rate=0.03169715332510228, depth=4,
                    l2_leaf_reg=1.3737612982972793, early_stopping_rounds=20000,
                    loss_function="RMSE",  # Use standard MSE objective
                    eval_metric=MAPEMetric(),    # Use RMSE metric
                    random_seed=SEED, task_type=("GPU" if is_gpu else "CPU"),
                    od_type="Iter", verbose=False, 
                    monotone_constraints=monotone_constraints,
                )
            
            cat.fit(X_tr, y_tr[:, t], 
                    eval_set=(X_val, y_val[:, t]),
                    sample_weight=sample_weights, use_best_model=True,
                    # log_cout=open(log_filename,'w')       # Redirect console output to file
                    )
            
            oof_cat[val_idx, t] = cat.predict(X_val)
            # Clamp predictions close to zero to exactly zero
            
            cat_preds = oof_cat[val_idx, t]
            cat_preds[np.abs(cat_preds) < local_preds_clamper] = 0
            oof_cat[val_idx, t] = cat_preds

            print(f"CALCULATING MAPE AGAIN CAT: {t}")
            print(mean_absolute_percentage_error(y_val[:, t], oof_cat[val_idx, t]))
            # num_y_small = (np.abs(y_val[:, t]) < 1e-3).sum()
            # print(f"Number of y values less than 1e-3: {num_y_small}")
            # pd.set_option('display.max_rows', 1000)
            # cat.set_feature_names(all_cols[:firsindex_of_rk_cols])
            # print(cat.get_feature_importance(prettified=True))
            # import pdb; pdb.set_trace()
            test_cat[:, t]     += cat.predict(X_test) / N_SPLITS
            # syn_cat[:, t]     += cat.predict(syn_X) / N_SPLITS
            # import pdb;pdb.set_trace()
        # Random Forest
        if use_rf:
            # Calculate sample weights for weighted MSE
            if use_weights_in_loss:
                sample_weights = 1.0 / (np.abs(y_tr[:, t]) + 1e-8)
                sample_weights = sample_weights / sample_weights.mean()  # Normalize
            else:
                sample_weights = None
                
            rf = RandomForestRegressor(
                n_estimators=1000, 
                max_depth=4, 
                min_samples_split=14,
                min_samples_leaf=9,
                  max_features="log2", random_state=SEED, n_jobs=-1, verbose=False,oob_score=lgbm_mape)
            rf.fit(X_tr, y_tr[:, t], sample_weight=sample_weights)
            oof_rf[val_idx, t] = rf.predict(X_val)
            test_rf[:, t]     += rf.predict(X_test) / N_SPLITS
            # syn_rf[:, t]     += rf.predict(syn_X) / N_SPLITS
            # print("CALCULATING MAPE AGAIN")
            # print(mean_absolute_percentage_error(y_val[:, t], oof_rf[val_idx, t]))
        # Extra Trees
        if use_et:
            # Calculate sample weights for weighted MSE
            if use_weights_in_loss:
                sample_weights = 1.0 / (np.abs(y_tr[:, t]) + 1e-8)
                sample_weights = sample_weights / sample_weights.mean()  # Normalize
            else:
                sample_weights = None
                
            et = ExtraTreesRegressor(
                n_estimators=600, max_depth=5, min_samples_split=13,
                min_samples_leaf=3, max_features="log2", random_state=SEED, n_jobs=-1)
            et.fit(X_tr, y_tr[:, t], sample_weight=sample_weights)
            oof_et[val_idx, t] = et.predict(X_val)
            test_et[:, t]     += et.predict(X_test) / N_SPLITS
            # syn_et[:, t]     += et.predict(syn_X) / N_SPLITS
        # SVR
        if use_svr:
            # For SVR, we need to scale the features first
            scaler = StandardScaler()
            # X_tr_scaled = scaler.fit_transform(X_tr)
            # X_val_scaled = scaler.transform(X_val)
            # X_test_scaled = scaler.transform(X_test)
            X_tr_scaled = X_tr
            X_val_scaled = X_val
            X_test_scaled = X_test
            
            # Calculate sample weights for weighted MSE
            if True:
                sample_weights = 1.0 / (np.abs(y_tr[:, t]) + 1e-8)
                sample_weights = sample_weights / sample_weights.mean()  # Normalize
            else:
                sample_weights = None
                
            svr = SVR(kernel='rbf', C=2.3739231398275433, gamma='scale', epsilon=0.13598959187943926, verbose=False)
            svr.fit(X_tr_scaled, y_tr[:, t], sample_weight=sample_weights)
            oof_svr[val_idx, t] = svr.predict(X_val_scaled)
            test_svr[:, t]     += svr.predict(X_test_scaled) / N_SPLITS
            # syn_svr[:, t]     += svr.predict(syn_X) / N_SPLITS
            print("CALCULATING MAPE AGAIN SVR")
            print(mean_absolute_percentage_error(y_val[:, t], oof_svr[val_idx, t]))
            # import pdb;pdb.set_trace()

            # single MLP per fold with custom loss (weighted MSE or standard MSE)
        if use_independent_mlp:
            og_default_params = {
                'hidden_sizes':[64,],
                'dropout':0.1,
                'lr':0.0002,
                'weight_decay':1e-5,
                'use_weights_in_loss':False
            }
            
            # best_params = {
            #     # 0:{
            #     #     'hidden_sizes':[64,],
            #     #     'dropout':0.1,
            #     #     'lr':0.0001,
            #     #     'weight_decay':1e-5,
            #     #     'use_weights_in_loss':True
            #     # },
            #     0:og_default_params,
            #     # 1:{
            #     #     'hidden_sizes':[128],
            #     #     'dropout':0.1,
            #     #     'lr':0.0002,
            #     #     'weight_decay':1e-5,
            #     #     'use_weights_in_loss':True
            #     # },
            #     1:og_default_params,
            #     2:{
            #         'hidden_sizes':[64,32],
            #         'dropout':0.2,
            #         'lr':0.0004,
            #         'weight_decay':1e-4,
            #         'use_weights_in_loss':False
            #     },
            #     3:{
            #         'hidden_sizes':[128],
            #         'dropout':0.1,
            #         'lr':0.0001,
            #         'weight_decay':1e-5,
            #         'use_weights_in_loss':False
            #     },
            #     4:{
            #         'hidden_sizes':[64,32],
            #         'dropout':0.1,
            #         'lr':0.0002,
            #         'weight_decay':1e-5,
            #         'use_weights_in_loss':False
            #     },
            #     5:{
            #         'hidden_sizes':[64,],
            #         'dropout':0.1,
            #         'lr':0.0001,
            #         'weight_decay':1e-5,
            #         'use_weights_in_loss':True
            #     },
            #     6:{
            #         'hidden_sizes':[64,32],
            #         'dropout':0.2,
            #         'lr':0.0004,
            #         'weight_decay':1e-4,
            #         'use_weights_in_loss':False
            #     },
            #     7:{
            #         'hidden_sizes':[128],
            #         'dropout':0.2,
            #         'lr':0.0004,
            #         'weight_decay':1e-4,
            #         'use_weights_in_loss':False
            #     },
            #     8:{
            #         'hidden_sizes':[64,32],
            #         'dropout':0.2,
            #         'lr':0.0002,
            #         'weight_decay':1e-4,
            #         'use_weights_in_loss':True
            #     },
            #     # 9:{
            #     #     'hidden_sizes':[128],
            #     #     'dropout':0.2,
            #     #     'lr':0.0001,
            #     #     'weight_decay':1e-5,
            #     #     'use_weights_in_loss':True
            #     # },
            #     9:og_default_params,
            # }

            best_params_ = og_default_params
            # Train custom MLP with appropriate loss function
            X_tr_mlp = X_tr[:,:index_original]
            X_val_mlp = X_val[:,:index_original]
            model = train_custom_mlp(X_tr_mlp, y_tr[:, t], X_val_mlp, y_val[:, t], device='cpu', verbose=False, 
                                 hidden_sizes=best_params_['hidden_sizes'], 
                                 dropout=best_params_['dropout'], 
                                 lr=best_params_['lr'], 
                                 weight_decay=best_params_['weight_decay'], 
                                 use_weights_in_loss=best_params_['use_weights_in_loss']
                            )
            
            # Make predictions
            model.eval()
            with torch.no_grad():
                # OOF predictions
                # X_val_scaled = scaler.transform(X_val)
                X_val_tensor = torch.FloatTensor(X_val_mlp)
                oof_mlp_ind[val_idx, t] = model(X_val_tensor).squeeze(1).numpy()
                
                # Test predictions
                # X_test_scaled = scaler.transform(X_test)
                X_test_tensor = torch.FloatTensor(X_test[:,:index_original])
                test_mlp_ind[:, t] += model(X_test_tensor).squeeze(1).numpy() / N_SPLITS
                # syn_mlp[:, :] += model(torch.FloatTensor(scaler.transform(syn_X))).numpy() / N_SPLITS
            print()
            print(f"CALCULATING MAPE AGAIN ind mlp: {mean_absolute_percentage_error(y_val[:, t], oof_mlp_ind[val_idx, t]):.4f}")
        if use_pfn_transformer:
            if t==-1: # never
                X_tr_pfn = X_tr_orig[:,:index_original]
                X_val_pfn = X_val_orig[:,:index_original]
            else:
                X_tr_pfn = X_tr[:,:index_original]
                X_val_pfn = X_val[:,:index_original]
            from tabpfn import TabPFNRegressor
            model = TabPFNRegressor(random_state=SEED,)
            model.fit(X_tr_pfn, y_tr[:, t])
            oof_pfn[val_idx, t] = model.predict(X_val_pfn)
            if t==-1: # never
                test_pfn[:, t]     += model.predict(X_test_orig[:,:index_original]) / N_SPLITS
            else:
                test_pfn[:, t]     += model.predict(X_test[:,:index_original]) / N_SPLITS
            # syn_pfn[:, t]     += model.predict(syn_X) / N_SPLITS
            print(f"CALCULATING MAPE AGAIN PFN: {mean_absolute_percentage_error(y_val[:, t], oof_pfn[val_idx, t]):.4f}")
            # import pdb;pdb.set_trace()
        if use_autogluon:
            time_to_run = 600
            # # time_to_run = 10
            # if t in [6,7,8,2,4]:
            #     time_to_run = 3600
            #     # time_to_run = 10

            X_tr_autogluon = X_tr[:,:index_original]
            X_val_autogluon = X_val[:,:index_original]
            X_test_autogluon = X_test[:,:index_original]
            y_tr_autogluon = y_tr[:, t]
            y_val_autogluon = y_val[:, t]

            train_df_target = pd.DataFrame(X_tr_autogluon)
            val_df_target = pd.DataFrame(X_val_autogluon)
            test_df_target = pd.DataFrame(X_test_autogluon)

            # # Add target column
            train_df_target['target'] = y_tr_autogluon
            val_df_target['target'] = y_val_autogluon
            val_df_without_target = val_df_target.drop(columns=['target'])
            from autogluon.tabular import TabularDataset, TabularPredictor
            from autogluon.core.metrics import Scorer, make_scorer
            mape_scorer = make_scorer(
                "mape", 
                mean_absolute_percentage_error,
                optimum=0,
                greater_is_better=False,
                needs_proba=False,
                needs_pred=True,
                needs_quantile=False,
                needs_class=False,
                needs_threshold=False,
                needs_pos_label=False,
            )

            
            # # Convert to TabularDataset for AutoGluon
            train_data = TabularDataset(train_df_target)
            val_data = TabularDataset(val_df_target)
            test_data = TabularDataset(test_df_target)
            
            # predictor = TabularPredictor(   
            #     label='target',
            #     eval_metric=mape_scorer,
            #     # eval_metric="mean_absolute_percentage_error",
            #     verbosity=0
            # ).fit(
            #     train_data=train_data,
            #     tuning_data=val_data,
            #     presets="best_quality",
            #     use_bag_holdout=True,
            #     # time_limit = 60
            #     time_limit = time_to_run
            # )
            predictor = TabularPredictor(   
                label='target',
                eval_metric=mape_scorer,
                # eval_metric="mean_absolute_percentage_error",
                verbosity=0
            ).fit(
                train_data=train_data,
                tuning_data=val_data,
                presets="best_quality",
                use_bag_holdout=True,
                time_limit = time_to_run,
                # hyperparameters={'NN_TORCH': {}},  # Only use TabularNeuralNetTorchModel
                excluded_model_types=['XGB','GBM', 'CAT', 'RF', 'XT', 'KNN', 'LR', 'FASTAI'],
                num_gpus=1
            )
            preds = predictor.predict(val_df_without_target)
            oof_autogluon[val_idx, t] = preds.to_numpy()
            test_autogluon[:, t] += predictor.predict(test_df_target).to_numpy() / N_SPLITS
            print(f"CALCULATING MAPE AGAIN AUTOGLUON: {mean_absolute_percentage_error(y_val[:, t], oof_autogluon[val_idx, t]):.4f}")
            # import pdb;pdb.set_trace()

    # single MLP per fold with custom loss (weighted MSE or standard MSE)
    if is_mlp_enabled:
        # Train custom MLP with appropriate loss function
        X_tr_mlp = X_tr[:,:index_original]
        X_val_mlp = X_val[:,:index_original]

        og_default_params = {
            'hidden_sizes':[64,],
            'dropout':0.1,
            'lr':0.0002,
            'weight_decay':1e-5,
            'use_weights_in_loss':False
        }
        

        best_params_ = og_default_params

        model = train_custom_mlp(X_tr_mlp, y_tr, X_val_mlp, y_val, device='cpu', verbose=False, 
                                 hidden_sizes=best_params_['hidden_sizes'], 
                                 dropout=best_params_['dropout'], 
                                 lr=best_params_['lr'], 
                                 weight_decay=best_params_['weight_decay'], 
                                 use_weights_in_loss=best_params_['use_weights_in_loss']
                            )
        
        # Make predictions
        model.eval()
        with torch.no_grad():
            # OOF predictions
            # X_val_scaled = scaler.transform(X_val)
            X_val_tensor = torch.FloatTensor(X_val_mlp)
            oof_mlp[val_idx, :] = model(X_val_tensor).numpy()
            
            # Test predictions
            # X_test_scaled = scaler.transform(X_test)
            X_test_tensor = torch.FloatTensor(X_test[:,:index_original])
            test_mlp[:, :] += model(X_test_tensor).numpy() / N_SPLITS
            # syn_mlp[:, :] += model(torch.FloatTensor(scaler.transform(syn_X))).numpy() / N_SPLITS
        print()
        print(f"Fold {fold} MLP MAPE: {mean_absolute_percentage_error(y_val, oof_mlp[val_idx, :]):.4f}")
        # import pdb;pdb.set_trace()
    if use_independent_mlp:
        print(f"Fold {fold} ind MLP MAPE: {mean_absolute_percentage_error(y_val, oof_mlp_ind[val_idx, :]):.4f}")
    if use_pfn_transformer:
        print(f"Fold {fold} PFN MAPE: {mean_absolute_percentage_error(y_val, oof_pfn[val_idx, :]):.4f}")
    if use_autogluon:
        print(f"Fold {fold} AUTOGLUON MAPE: {mean_absolute_percentage_error(y_val, oof_autogluon[val_idx, :]):.4f}")
    if use_xgb:
        print(f"Fold {fold} XGB MAPE: {mean_absolute_percentage_error(y_val, oof_xgb[val_idx, :]):.4f}")
    if use_lgbm:
        print(f"Fold {fold} LGB MAPE: {mean_absolute_percentage_error(y_val, oof_lgb[val_idx, :]):.4f}")
    if use_cat:
        print(f"Fold {fold} CAT MAPE: {mean_absolute_percentage_error(y_val, oof_cat[val_idx, :]):.4f}")
    if use_rf:
        print(f"Fold {fold} RF MAPE: {mean_absolute_percentage_error(y_val, oof_rf[val_idx, :]):.4f}")
    if use_et:
        print(f"Fold {fold} ET MAPE: {mean_absolute_percentage_error(y_val, oof_et[val_idx, :]):.4f}")
    if use_svr:
        print(f"Fold {fold} SVR MAPE: {mean_absolute_percentage_error(y_val, oof_svr[val_idx, :]):.4f}")

# ───────── CV METRICS ─────────
print("\nOOF MAPE")
if use_xgb:
    print(" XGB :", mean_absolute_percentage_error(y, oof_xgb))
if use_lgbm:
    print(" LGB :", mean_absolute_percentage_error(y, oof_lgb))
if use_cat:
    print(" CAT :", mean_absolute_percentage_error(y, oof_cat))
if use_rf:
    print(" RF  :", mean_absolute_percentage_error(y, oof_rf))
if use_et:
    print(" ET  :", mean_absolute_percentage_error(y, oof_et))
if use_svr:
    print(" SVR :", mean_absolute_percentage_error(y, oof_svr))
if is_mlp_enabled:
    print(" MLP :", mean_absolute_percentage_error(y, oof_mlp))
if use_independent_mlp:
    print(" ind MLP :", mean_absolute_percentage_error(y, oof_mlp_ind))
if use_pfn_transformer:
    print(" PFN :", mean_absolute_percentage_error(y, oof_pfn))
if use_autogluon:
    print(" AUTOGLUON :", mean_absolute_percentage_error(y, oof_autogluon))

# ───────── STACKING ─────────
final_pred = np.zeros((n_test, n_tgt))
syn_preds = np.zeros((syn_X.shape[0], n_tgt))

oof_ensemble = np.zeros((n_train, n_tgt))  # for ensemble MAPE calculation

# save to pickle file
data = {}
for t in range(n_tgt):
    if use_xgb:
        data[f"oof_xgb_{t}"] = oof_xgb[:, t]
        data[f"test_xgb_{t}"] = test_xgb[:, t]
    if use_lgbm:
        data[f"oof_lgb_{t}"] = oof_lgb[:, t]
        data[f"test_lgb_{t}"] = test_lgb[:, t]
    if use_cat:
        data[f"oof_cat_{t}"] = oof_cat[:, t]
        data[f"test_cat_{t}"] = test_cat[:, t]
    if use_rf:
        data[f"oof_rf_{t}"] = oof_rf[:, t]
        data[f"test_rf_{t}"] = test_rf[:, t]
    if use_et:
        data[f"oof_et_{t}"] = oof_et[:, t]
        data[f"test_et_{t}"] = test_et[:, t]
    if use_svr:
        data[f"oof_svr_{t}"] = oof_svr[:, t]
        data[f"test_svr_{t}"] = test_svr[:, t]
    if is_mlp_enabled:
        data[f"oof_mlp_{t}"] = oof_mlp[:, t]
        data[f"test_mlp_{t}"] = test_mlp[:, t]
    if use_independent_mlp:
        data[f"oof_mlp_ind_{t}"] = oof_mlp_ind[:, t]
        data[f"test_mlp_ind_{t}"] = test_mlp_ind[:, t]
    if use_pfn_transformer:
        data[f"oof_pfn_{t}"] = oof_pfn[:, t]
        data[f"test_pfn_{t}"] = test_pfn[:, t]
    if use_autogluon:
        data[f"oof_autogluon_{t}"] = oof_autogluon[:, t]
        data[f"test_autogluon_{t}"] = test_autogluon[:, t]
    pickle.dump(data, open("data.pkl", "wb"))

# cat_data = pickle.load(open("data_good_cat.pkl", "rb"))
for t in range(n_tgt):
    features_train = []
    features_test = []
    features_syn = []
    
    if use_xgb:
        features_train.append(oof_xgb[:, t])
        features_test.append(test_xgb[:, t])
        features_syn.append(syn_xgb[:, t])
    if use_lgbm:
        features_train.append(oof_lgb[:, t])
        features_test.append(test_lgb[:, t])
        features_syn.append(syn_lgb[:, t])
    if use_cat:
        features_train.append(oof_cat[:, t])
        features_test.append(test_cat[:, t])
        features_syn.append(syn_cat[:, t])
    # if cat_data:
    #     features_train.append(cat_data[f"oof_cat_{t}"])
    #     features_test.append(cat_data[f"test_cat_{t}"])
        
    if use_rf:
        features_train.append(oof_rf[:, t])
        features_test.append(test_rf[:, t])
        features_syn.append(syn_rf[:, t])
    if use_et:
        features_train.append(oof_et[:, t])
        features_test.append(test_et[:, t])
        features_syn.append(syn_et[:, t])
    if use_svr:
        features_train.append(oof_svr[:, t])
        features_test.append(test_svr[:, t])
        features_syn.append(syn_svr[:, t])
    if is_mlp_enabled:
        features_train.append(oof_mlp[:, t])
        features_test.append(test_mlp[:, t])
        features_syn.append(syn_mlp[:, t])

    if use_independent_mlp:
        features_train.append(oof_mlp_ind[:, t])
        features_test.append(test_mlp_ind[:, t])
        features_syn.append(syn_mlp_ind[:, t])

    if use_pfn_transformer:
        features_train.append(oof_pfn[:, t])
        features_test.append(test_pfn[:, t])
        features_syn.append(syn_pfn[:, t])
    if use_autogluon:
        features_train.append(oof_autogluon[:, t])
        features_test.append(test_autogluon[:, t])
        features_syn.append(syn_autogluon[:, t])
    meta_train = np.column_stack(features_train)
    meta_test  = np.column_stack(features_test)
    meta_syn   = np.column_stack(features_syn)
    final_ridge_model = Ridge(alpha=ridge_alpha).fit(meta_train, y[:, t])
    final_pred[:, t] = final_ridge_model.predict(meta_test)
    oof_ensemble[:, t] = final_ridge_model.predict(meta_train)  # ensemble OOF predictions
    syn_preds[:, t] = final_ridge_model.predict(meta_syn)
    

# ───────── CATBOOST PREDICTIONS ─────────
# if use_cat:
#     # Store CatBoost predictions in the requested variable
#     cat_boost_preds = test_cat.copy()
    
#     # Apply clamping to CatBoost predictions if enabled
#     if is_clamp != -1:
#         mask_cat = np.abs(cat_boost_preds) < is_clamp
#         cat_boost_preds[mask_cat] = 0
#         print(f"Clamped {mask_cat.sum()} CatBoost values with absolute value < {is_clamp} to zero")
    
#     # Save CatBoost-only submission
#     cat_submission_df = pd.DataFrame(cat_boost_preds,
#                                    columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)])
#     cat_submission_df['ID'] = test_ids
#     cat_submission_df.to_csv('submission_cat.csv', index=False)
#     print(f"\nSaved CatBoost predictions to 'submission_cat.csv'")
#     print(f"CatBoost submission shape: {cat_submission_df.shape}")
#     print("Sample CatBoost predictions:")
#     print(cat_submission_df.head())

# if is_mlp_enabled:
#     # Store MLP predictions in the requested variable
#     mlp_boost_preds = test_mlp.copy()
    
#     # Apply clamping to MLP predictions if enabled
#     if is_clamp != -1:
#         mask_mlp = np.abs(mlp_boost_preds) < is_clamp
#         mlp_boost_preds[mask_mlp] = 0
#         print(f"Clamped {mask_mlp.sum()} MLP values with absolute value < {is_clamp} to zero")
    
#     # Save MLP-only submission
#     mlp_submission_df = pd.DataFrame(mlp_boost_preds,
#                                    columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)])
#     mlp_submission_df['ID'] = test_ids
#     mlp_submission_df.to_csv('submission_mlp.csv', index=False)
#     print(f"\nSaved MLP predictions to 'submission_mlp.csv'")
#     print(f"MLP submission shape: {mlp_submission_df.shape}")
#     print("Sample MLP predictions:")
#     print(mlp_submission_df.head())
    
# Calculate ensemble MAPE/MAE before optimization
ensemble_metric_before = mean_absolute_percentage_error(y, oof_ensemble)
print(f"\nENSEMBLE MAPE: {ensemble_metric_before:.4f}")

# Apply clamping if is_clamp is not -1
if is_clamp != -1:
    # Create a mask for values with absolute value less than is_clamp
    mask = np.abs(final_pred) < is_clamp
    # Set those values to 0
    final_pred[mask] = 0
    print(f"Clamped {mask.sum()} values with absolute value < {is_clamp} to zero")

fname = "submission_robust_cv.csv"
pd.DataFrame(final_pred,
             columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)]
            ).assign(ID=test_ids).to_csv(fname, index=False)
print(f"\nSaved {fname} (pre-optimized)")
print(pd.read_csv(fname).head())

# import pdb; pdb.set_trace()
# --- SYNTHETIC BLENDS PREDICTION ---
if predict_syn:
    print("\nWriting syn preds to synthetic_blends.csv for ensemble predictions...")
    for i, col in enumerate(blend_cols):
        syn_df[col] = syn_preds[:, i]
    syn_df.to_csv(SYNTHETIC_PATH, index=False)
    print(f"Synthetic blend predictions written to {SYNTHETIC_PATH}") 

if use_xgb:
    fname = "subs/oof/xgb.csv"
    pd.DataFrame(oof_xgb,
                columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)]
                ).to_csv(fname, index=False)
    fname = "subs/test/xgb.csv"
    pd.DataFrame(test_xgb,
                columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)]
                ).assign(ID=test_ids).to_csv(fname, index=False)
if use_lgbm:
    fname = "subs/oof/lgb.csv"
    pd.DataFrame(oof_lgb,
                columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)]
                ).to_csv(fname, index=False)
    fname = "subs/test/lgb.csv"
    pd.DataFrame(test_lgb,
                columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)]
                ).assign(ID=test_ids).to_csv(fname, index=False)
if use_cat:
    fname = "subs/oof/cat.csv"
    pd.DataFrame(oof_cat,
                columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)]
                ).to_csv(fname, index=False)
    fname = "subs/test/cat.csv"
    pd.DataFrame(test_cat,
                columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)]
                ).assign(ID=test_ids).to_csv(fname, index=False)
if use_rf:
    fname = "subs/oof/rf.csv"
    pd.DataFrame(oof_rf,
                columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)]
                ).to_csv(fname, index=False)
    fname = "subs/test/rf.csv"
    pd.DataFrame(test_rf,
                columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)]
                ).assign(ID=test_ids).to_csv(fname, index=False)
if use_et:
    fname = "subs/oof/et.csv"
    pd.DataFrame(oof_et,
                columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)]
                ).to_csv(fname, index=False)
    fname = "subs/test/et.csv"
    pd.DataFrame(test_et,
                columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)]
                ).assign(ID=test_ids).to_csv(fname, index=False)
if use_svr:
    fname = "subs/oof/svr.csv"
    pd.DataFrame(oof_svr,
                columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)]
                ).to_csv(fname, index=False)
    fname = "subs/test/svr.csv"
    pd.DataFrame(test_svr,
                columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)]
                ).assign(ID=test_ids).to_csv(fname, index=False)
if is_mlp_enabled:
    fname = "subs/oof/mlp.csv"
    pd.DataFrame(oof_mlp,
                columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)]
                ).to_csv(fname, index=False)
    fname = "subs/test/mlp.csv"
    pd.DataFrame(test_mlp,
                columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)]
                ).assign(ID=test_ids).to_csv(fname, index=False)
    
if use_independent_mlp:
    fname = "subs/oof/mlp_ind.csv"
    pd.DataFrame(oof_mlp_ind,
                columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)]
                ).to_csv(fname, index=False)
    fname = "subs/test/mlp_ind.csv"
    pd.DataFrame(test_mlp_ind,
                columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)]
                ).assign(ID=test_ids).to_csv(fname, index=False)
if use_pfn_transformer:
    fname = "subs/oof/pfn.csv"
    pd.DataFrame(oof_pfn,
                columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)]
                ).to_csv(fname, index=False)
    fname = "subs/test/pfn.csv"
    pd.DataFrame(test_pfn,
                columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)]
                ).assign(ID=test_ids).to_csv(fname, index=False)
if use_autogluon:
    fname = "subs/oof/autogluon.csv"
    pd.DataFrame(oof_autogluon,
                columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)]
                ).to_csv(fname, index=False)
    fname = "subs/test/autogluon.csv"
    pd.DataFrame(test_autogluon,
                columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)]
                ).assign(ID=test_ids).to_csv(fname, index=False)