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
from catboost import CatBoostRegressor, CatBoostClassifier
from tqdm import tqdm
from scipy.optimize import minimize
import torch
from utils import train_custom_mlp, optimize_predictions_for_mape, weighted_mse_objective, mse_objective
# Set torch to use single thread to avoid segmentation faults
SYNTHETIC_PATH = "synthetic_blends.csv"
torch.set_num_threads(1)

is_gpu            = False     # True → GPU trees & CatBoost
use_lgbm          = False      # include LightGBM?
use_cat           = True      # include CatBoost?
is_mlp_enabled    = False      # include MLP branch?
use_weights_in_loss = False    # True → weighted MSE (1/|y| weights), False → standard MSE
remove_anomalies  = False
add_physics_feats = True      # weighted-mean/var + spread features
drop_frac_cols    = False     # drop fraction columns from dataframe

# ───────── TWO-STAGE FLAGS ─────────
use_two_stage     = True      # Enable two-stage approach
THRESHOLD         = 1e-3      # Threshold for considering target as zero
stage1_binary_classifier = True  # Use binary classifier for Stage 1
stage2_selective_training = True  # Train Stage 2 only on predicted non-zeros
gate_threshold    = 0.5       # Probability threshold for zero/non-zero decision

# ───────── FLAGS ─────────
use_syn_to_train  = False
predict_syn       = False
use_xgb           = False      # include XGBoost?
use_rf            = False      # include Random Forest?
use_et            = False      # include Extra Trees?
use_svr           = False      # include SVR?
N_SPLITS, SEED    = 5, 42
ridge_alpha       = 0.01 if use_xgb and use_rf and use_et and use_svr else 1.0
is_clamp          = -1 if use_xgb and use_rf and use_et and use_svr else -1
local_preds_clamper = 1e-10
print(f"ridge_alpha: {ridge_alpha}")
print(f"is_clamp: {is_clamp}")
print(f"Two-stage approach: {use_two_stage}")
print(f"Gate threshold: {gate_threshold}")

# ───────── LOAD DATA ─────────
# train_df = pd.read_csv("train_head.csv")
train_df = pd.read_csv("train.csv")
test_df  = pd.read_csv("test.csv")

# ───────── TWO-STAGE TRANSFORMATION FUNCTIONS ─────────
def create_binary_labels(y, threshold=THRESHOLD):
    """Create binary labels: 1 if |y| < threshold, 0 otherwise"""
    return (np.abs(y) < threshold).astype(int)

def filter_non_zero_samples(X, y, zero_probs, threshold=gate_threshold):
    """Filter samples predicted as non-zero by binary classifier"""
    non_zero_mask = zero_probs <= threshold
    return X[non_zero_mask], y[non_zero_mask], non_zero_mask

class BinaryClassificationMetric:
    """Metric for binary classification in Stage 1"""
    def is_max_optimal(self):
        return False 

    def evaluate(self, approxes, target, weight):            
        assert len(approxes) == 1
        assert len(target) == len(approxes[0])
        
        # For binary classification, use log loss
        approx = approxes[0]
        # Clip predictions to avoid log(0)
        approx_clipped = np.clip(approx, 1e-15, 1 - 1e-15)
        
        # Binary cross-entropy loss
        loss = -np.mean(target * np.log(approx_clipped) + (1 - target) * np.log(1 - approx_clipped))
        return loss, 1

    def get_final_error(self, error, weight):
        return error

class MAPEMetric:
    # def get_profit(self, y_true, y_pred):
    #     return mean_absolute_percentage_error(y_true, y_pred)
    
    def is_max_optimal(self):
        return False 

    def evaluate(self, approxes, target, weight):            
        assert len(approxes) == 1
        assert len(target) == len(approxes[0])
        
        epsilon = 2.220446049250313e-16
        y_true_abs = np.abs(target)
        approx = approxes[0]
        score = np.mean(np.abs(approx - target) / (np.maximum(y_true_abs, epsilon)))
        # score = mean_absolute_percentage_error(target,approxes[0] )
        return score, 1

    def get_final_error(self, error, weight):
        return error

class MSEMetric:
    """Simple MSE metric for Stage 1 (log-transformed targets)"""
    def is_max_optimal(self):
        return False 

    def evaluate(self, approxes, target, weight):            
        assert len(approxes) == 1
        assert len(target) == len(approxes[0])
        
        approx = approxes[0]
        mse = np.mean((approx - target) ** 2)
        return mse, 1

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
    
    def split(self, X, y=None, df=None):
        """Create distribution-aware splits"""
        n_samples = X.shape[0]
        
        if self.stratify_col is not None and df is not None:
            # Stratify based on Component5_fraction to better match test distribution
            stratify_values = df[self.stratify_col].values
            
            # Create bins for stratification
            bins = np.percentile(stratify_values, np.linspace(0, 100, 6))
            bin_indices = np.digitize(stratify_values, bins) - 1
            bin_indices = np.clip(bin_indices, 0, 4)  # Ensure 5 bins
            
            # Create stratified folds
            skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
            
            for train_idx, val_idx in skf.split(X, bin_indices):
                yield train_idx, val_idx
        else:
            # Fallback to regular KFold
            kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
            for train_idx, val_idx in kf.split(X):
                yield train_idx, val_idx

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
    
    # Harmonic mean (weighted)
    epsilon = 1e-10  # To avoid division by zero
    whmean = 1.0 / ((F / (P + epsilon)).sum(axis=1) + epsilon)
    
    # Log-sum-exp (weighted)
    wlse = np.log(np.sum(F * np.exp(P), axis=1) + epsilon)
    
    # Weighted Root Mean Square
    wrms = np.sqrt(wssquares)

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
n_tgt   = y.shape[1]
n_train, n_test = X.shape[0], X_test.shape[0]

# ───────── CV PREP WITH DISTRIBUTION-AWARE CV ─────────
# Replace the standard KFold with distribution-aware CV
kf = DistributionAwareCV(n_splits=N_SPLITS, test_data=X_test, stratify_col='Component5_fraction', random_state=SEED)
print("Using distribution-aware CV that considers test distribution similarity")

# ───────── TWO-STAGE ARRAYS ─────────
if use_two_stage and use_cat:
    # Stage 1: Binary classifier predictions
    oof_cat_stage1 = np.zeros((n_train, n_tgt))
    test_cat_stage1 = np.zeros((n_test, n_tgt))
    syn_cat_stage1 = np.zeros((syn_X.shape[0], n_tgt))
    
    # Stage 2: Selective regression predictions
    oof_cat_stage2 = np.zeros((n_train, n_tgt))
    test_cat_stage2 = np.zeros((n_test, n_tgt))
    syn_cat_stage2 = np.zeros((syn_X.shape[0], n_tgt))
    
    # Final combined predictions
    oof_cat = np.zeros((n_train, n_tgt))
    test_cat = np.zeros((n_test, n_tgt))
    syn_cat = np.zeros((syn_X.shape[0], n_tgt))

if use_xgb:
    oof_xgb = np.zeros((n_train, n_tgt))
    test_xgb = np.zeros((n_test, n_tgt))
    syn_xgb = np.zeros((syn_X.shape[0], n_tgt))
if use_lgbm:
    oof_lgb = np.zeros((n_train, n_tgt))
    test_lgb = np.zeros((n_test, n_tgt))
    syn_lgb = np.zeros((syn_X.shape[0], n_tgt))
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

# ───────── CV LOOP ─────────
for fold, (tr_idx, val_idx) in tqdm(enumerate(kf.split(X, y, train_df), 1),
                                    total=N_SPLITS, desc="Outer CV"):
    # if fold not in [5]:
    #     continue
    
    X_tr, X_val = X[tr_idx], X[val_idx]
    y_tr, y_val = y[tr_idx], y[val_idx]
    print(f"\nFold {fold}")
    
    # Print distribution info for Component5_fraction
    comp5_train = train_df.iloc[tr_idx]['Component5_fraction']
    comp5_val = train_df.iloc[val_idx]['Component5_fraction']
    comp5_test = test_feats['Component5_fraction']
    print(f"Component5_fraction means - Train: {comp5_train.mean():.4f}, Val: {comp5_val.mean():.4f}, Test: {comp5_test.mean():.4f}")

    for t in tqdm(range(n_tgt), total=n_tgt, desc="Targets", leave=False):

        if t in [0,1,3,4,6]:
            X_tr = X_tr[:,:firsindex_of_rk_cols]
            X_val = X_val[:,:firsindex_of_rk_cols]
        
        if t not in [6]:
            continue

        monotone_constraints = "(0,0,0,1,0)"
        # if t in [22]:
        #     monotone_constraints = "(0,-1,0,0,0)"
        if t in [8,2,0]:
            monotone_constraints = "(0,0,0,0,1)"

        # ───────── TWO-STAGE CATBOOST - APPROACH 4 ─────────
        if use_two_stage and use_cat:
            print(f"\n=== Two-Stage CatBoost (Approach 4) for Target {t} ===")
            
            # ═══ STAGE 1: BINARY CLASSIFIER ═══
            print("Stage 1: Training binary classifier for zero detection...")
            
            # Create binary labels for Stage 1
            y_tr_binary = create_binary_labels(y_tr[:, t], THRESHOLD)
            y_val_binary = create_binary_labels(y_val[:, t], THRESHOLD)
            
            print(f"Zero ratio - Train: {y_tr_binary.mean():.4f}, Val: {y_val_binary.mean():.4f}")
            
            # Calculate sample weights for Stage 1 if needed
            if use_weights_in_loss:
                # Balance the classes
                pos_weight = len(y_tr_binary) / (2 * np.sum(y_tr_binary))
                neg_weight = len(y_tr_binary) / (2 * (len(y_tr_binary) - np.sum(y_tr_binary)))
                sample_weights_stage1 = np.where(y_tr_binary == 1, pos_weight, neg_weight)
            else:
                sample_weights_stage1 = None
            
            # Stage 1 CatBoost - binary classifier
            cat_stage1 = CatBoostClassifier(
                iterations=10000, learning_rate=0.03169715332510228, depth=4,
                l2_leaf_reg=1.3737612982972793, early_stopping_rounds=20000,
                loss_function="Logloss",  # Binary classification
                eval_metric="AUC",  # Use AUC for binary classification
                random_seed=SEED, task_type=("GPU" if is_gpu else "CPU"),
                od_type="Iter", verbose=True,
            )
            
            cat_stage1.fit(X_tr, y_tr_binary, 
                          eval_set=(X_val, y_val_binary),
                          sample_weight=sample_weights_stage1, use_best_model=True)
            
            # Stage 1 predictions (probability of being zero)
            stage1_pred_tr_prob = cat_stage1.predict_proba(X_tr)[:, 1]  # Probability of class 1 (zero)
            stage1_pred_val_prob = cat_stage1.predict_proba(X_val)[:, 1]
            stage1_pred_test_prob = cat_stage1.predict_proba(X_test)[:, 1]
            
            # Store Stage 1 predictions
            oof_cat_stage1[val_idx, t] = stage1_pred_val_prob
            test_cat_stage1[:, t] += stage1_pred_test_prob / N_SPLITS
            
            print(f"Stage 1 AUC: {cat_stage1.get_best_score()['validation']['AUC']:.4f}")
            print(f"Zero prediction accuracy: {np.mean((stage1_pred_val_prob > gate_threshold) == y_val_binary):.4f}")
            
            # ═══ STAGE 2: SELECTIVE REGRESSION ═══
            print("Stage 2: Training regression only on predicted non-zeros...")
            
            # Filter training data to include only predicted non-zeros
            X_tr_filtered, y_tr_filtered, train_mask = filter_non_zero_samples(
                X_tr, y_tr[:, t], stage1_pred_tr_prob, gate_threshold
            )
            
            # Filter validation data for evaluation (but keep all for final predictions)
            X_val_filtered, y_val_filtered, val_mask = filter_non_zero_samples(
                X_val, y_val[:, t], stage1_pred_val_prob, gate_threshold
            )
            
            print(f"Filtered samples - Train: {len(X_tr_filtered)}/{len(X_tr)} ({len(X_tr_filtered)/len(X_tr):.2%})")
            print(f"Filtered samples - Val: {len(X_val_filtered)}/{len(X_val)} ({len(X_val_filtered)/len(X_val):.2%})")
            
            if len(X_tr_filtered) > 0 and len(X_val_filtered) > 0:
                # Calculate sample weights for Stage 2 if needed
                if use_weights_in_loss:
                    epsilon = 1e-8
                    sample_weights_stage2 = -np.log(np.abs(y_tr_filtered) + epsilon)
                    sample_weights_stage2 = sample_weights_stage2 / sample_weights_stage2.mean()
                    max_weight = 100.0
                    sample_weights_stage2 = np.clip(sample_weights_stage2, 0, max_weight)
                else:
                    sample_weights_stage2 = None
                
                # Stage 2 CatBoost - regression on filtered data
                cat_stage2 = CatBoostRegressor(
                    iterations=10000, learning_rate=0.03169715332510228, depth=4,
                    l2_leaf_reg=1.3737612982972793, early_stopping_rounds=20000,
                    loss_function="RMSE",  # Use MSE for regression
                    eval_metric=MAPEMetric(),  # Use MAPE for evaluation
                    random_seed=SEED, task_type=("GPU" if is_gpu else "CPU"),
                    od_type="Iter", verbose=True, 
                    monotone_constraints=monotone_constraints,
                )
                
                cat_stage2.fit(X_tr_filtered, y_tr_filtered, 
                              eval_set=(X_val_filtered, y_val_filtered),
                              sample_weight=sample_weights_stage2, use_best_model=True)
                
                # Stage 2 predictions on ALL data (including zeros)
                stage2_pred_tr_all = cat_stage2.predict(X_tr)
                stage2_pred_val_all = cat_stage2.predict(X_val)
                stage2_pred_test_all = cat_stage2.predict(X_test)
                
                print(f"Stage 2 MAPE (on filtered data): {mean_absolute_percentage_error(y_val_filtered, cat_stage2.predict(X_val_filtered)):.4f}")
            else:
                print("Warning: No non-zero samples to train Stage 2 regressor. Using zeros.")
                stage2_pred_tr_all = np.zeros(len(X_tr))
                stage2_pred_val_all = np.zeros(len(X_val))
                stage2_pred_test_all = np.zeros(len(X_test))
            
            # Store Stage 2 predictions
            oof_cat_stage2[val_idx, t] = stage2_pred_val_all
            test_cat_stage2[:, t] += stage2_pred_test_all / N_SPLITS
            
            # ═══ COMBINE STAGES ═══
            # Final prediction: Use Stage 1 to decide between 0 and Stage 2 regression
            final_pred_val = np.where(
                stage1_pred_val_prob > gate_threshold,  # If predicted as zero
                0.0,  # Predict zero
                stage2_pred_val_all  # Use regression prediction
            )
            
            final_pred_test = np.where(
                stage1_pred_test_prob > gate_threshold,
                0.0,
                stage2_pred_test_all
            )
            
            # Store final combined predictions
            oof_cat[val_idx, t] = final_pred_val
            test_cat[:, t] += final_pred_test / N_SPLITS
            
            # Apply clamping if needed
            cat_preds = oof_cat[val_idx, t]
            cat_preds[np.abs(cat_preds) < local_preds_clamper] = 0
            oof_cat[val_idx, t] = cat_preds

            print(f"Final Two-Stage MAPE: {mean_absolute_percentage_error(y_val[:, t], final_pred_val):.4f}")
            
            # Show breakdown of predictions
            zero_predictions = np.sum(stage1_pred_val_prob > gate_threshold)
            non_zero_predictions = len(stage1_pred_val_prob) - zero_predictions
            print(f"Prediction breakdown - Zeros: {zero_predictions}, Non-zeros: {non_zero_predictions}")
            
            if len(X_val_filtered) > 0:
                regression_only_mape = mean_absolute_percentage_error(y_val[:, t], stage2_pred_val_all)
                print(f"Regression-only MAPE: {regression_only_mape:.4f}")
            
            import pdb; pdb.set_trace()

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
            test_xgb[:, t]     += xgb.predict(X_test) / N_SPLITS
            # syn_xgb[:, t]     += xgb.predict(syn_X) / N_SPLITS

            print("CALCULATING MAPE AGAIN XGB")
            print(mean_absolute_percentage_error(y_val[:, t], oof_xgb[val_idx, t]))

            # import pdb;pdb.set_trace()

        # LightGBM
        if use_lgbm:
            # Calculate sample weights for weighted MSE
            if use_weights_in_loss:
                sample_weights = 1.0 / (np.abs(y_tr[:, t]) + 1e-8)
                sample_weights = sample_weights / sample_weights.mean()  # Normalize
            else:
                sample_weights = None
                
            lgb = LGBMRegressor(
                # n_estimators=1000, 
                learning_rate=0.03, 
                max_depth=-1,
                # num_leaves=128,
                # feature_pre_filter=False, min_data_in_leaf=1, subsample=0.8,
                # colsample_bytree=0.8, 
                random_state=SEED,
                device=("gpu" if is_gpu else "cpu"),
                objective="regression",  # Use standard MSE objective
                metric = "mape",
                verbose=0)           # Use RMSE metric
            lgb.fit(X_tr, y_tr[:, t],
                    eval_set=[(X_val, y_val[:, t])],
                    # eval_metric="mape",
                    eval_metric=lgbm_mape,
                    sample_weight=sample_weights,
                    callbacks=[log_evaluation(period=10)])
            oof_lgb[val_idx, t] = lgb.predict(X_val)
            test_lgb[:, t]     += lgb.predict(X_test) / N_SPLITS
            # syn_lgb[:, t]     += lgb.predict(syn_X) / N_SPLITS

            print("CALCULATING MAPE AGAIN LGBM")
            print(mean_absolute_percentage_error(y_val[:, t], oof_lgb[val_idx, t]))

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
            X_tr_scaled = scaler.fit_transform(X_tr)
            X_val_scaled = scaler.transform(X_val)
            X_test_scaled = scaler.transform(X_test)
            
            # Calculate sample weights for weighted MSE
            if use_weights_in_loss:
                sample_weights = 1.0 / (np.abs(y_tr[:, t]) + 1e-8)
                sample_weights = sample_weights / sample_weights.mean()  # Normalize
            else:
                sample_weights = None
                
            svr = SVR(kernel='rbf', C=2.3739231398275433, gamma='scale', epsilon=0.13598959187943926)
            svr.fit(X_tr_scaled, y_tr[:, t], sample_weight=sample_weights)
            oof_svr[val_idx, t] = svr.predict(X_val_scaled)
            test_svr[:, t]     += svr.predict(X_test_scaled) / N_SPLITS
            # syn_svr[:, t]     += svr.predict(syn_X) / N_SPLITS

    # single MLP per fold with custom loss (weighted MSE or standard MSE)
    if is_mlp_enabled:
        # Train custom MLP with appropriate loss function
        model, scaler = train_custom_mlp(X_tr, y_tr, X_val, y_val, use_weights_in_loss=use_weights_in_loss, device='cpu')
        
        # Make predictions
        model.eval()
        with torch.no_grad():
            # OOF predictions
            X_val_scaled = scaler.transform(X_val)
            X_val_tensor = torch.FloatTensor(X_val_scaled)
            oof_mlp[val_idx, :] = model(X_val_tensor).numpy()
            
            # Test predictions
            X_test_scaled = scaler.transform(X_test)
            X_test_tensor = torch.FloatTensor(X_test_scaled)
            test_mlp[:, :] += model(X_test_tensor).numpy() / N_SPLITS
            # syn_mlp[:, :] += model(torch.FloatTensor(scaler.transform(syn_X))).numpy() / N_SPLITS
        print()
        print(f"Fold {fold} MLP MAPE: {mean_absolute_percentage_error(y_val, oof_mlp[val_idx, :]):.4f}")
    
    if use_xgb:
        print(f"Fold {fold} XGB MAPE: {mean_absolute_percentage_error(y_val, oof_xgb[val_idx, :]):.4f}")
    if use_lgbm:
        print(f"Fold {fold} LGB MAPE: {mean_absolute_percentage_error(y_val, oof_lgb[val_idx, :]):.4f}")
    if use_cat:
        print(f"Fold {fold} CAT Two-Stage MAPE: {mean_absolute_percentage_error(y_val, oof_cat[val_idx, :]):.4f}")
        print(f"Fold {fold} CAT Stage 1 AUC: {cat_stage1.get_best_score()['validation']['AUC']:.4f}")
        if len(X_val_filtered) > 0:
            print(f"Fold {fold} CAT Stage 2 Filtered MAPE: {mean_absolute_percentage_error(y_val_filtered, cat_stage2.predict(X_val_filtered)):.4f}")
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
    print(" CAT Two-Stage (Approach 4):", mean_absolute_percentage_error(y, oof_cat))
    print(" CAT Stage 1 (Zero Detection):", np.mean([cat_stage1.get_best_score()['validation']['AUC']]))
    if len(X_val_filtered) > 0:
        stage2_contribution = np.mean(np.abs(oof_cat_stage2))
        print(f" CAT Stage 2 Avg Contribution: {stage2_contribution:.6f}")
if use_rf:
    print(" RF  :", mean_absolute_percentage_error(y, oof_rf))
if use_et:
    print(" ET  :", mean_absolute_percentage_error(y, oof_et))
if use_svr:
    print(" SVR :", mean_absolute_percentage_error(y, oof_svr))
if is_mlp_enabled:
    print(" MLP :", mean_absolute_percentage_error(y, oof_mlp))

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
        data[f"oof_cat_stage1_{t}"] = oof_cat_stage1[:, t]
        data[f"test_cat_stage1_{t}"] = test_cat_stage1[:, t]
        data[f"oof_cat_stage2_{t}"] = oof_cat_stage2[:, t]
        data[f"test_cat_stage2_{t}"] = test_cat_stage2[:, t]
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
    pickle.dump(data, open("data_two_stage_approach4.pkl", "wb"))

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

    meta_train = np.column_stack(features_train)
    meta_test  = np.column_stack(features_test)
    meta_syn   = np.column_stack(features_syn)
    final_ridge_model = Ridge(alpha=ridge_alpha).fit(meta_train, y[:, t])
    final_pred[:, t] = final_ridge_model.predict(meta_test)
    oof_ensemble[:, t] = final_ridge_model.predict(meta_train)  # ensemble OOF predictions
    syn_preds[:, t] = final_ridge_model.predict(meta_syn)
    

# ───────── CATBOOST PREDICTIONS ─────────
if use_cat:
    # Store CatBoost predictions in the requested variable
    cat_boost_preds = test_cat.copy()
    
    # Apply clamping to CatBoost predictions if enabled
    if is_clamp != -1:
        mask_cat = np.abs(cat_boost_preds) < is_clamp
        cat_boost_preds[mask_cat] = 0
        print(f"Clamped {mask_cat.sum()} CatBoost values with absolute value < {is_clamp} to zero")
    
    # Save CatBoost-only submission
    cat_submission_df = pd.DataFrame(cat_boost_preds,
                                   columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)])
    cat_submission_df['ID'] = test_ids
    cat_submission_df.to_csv('submission_cat_two_stage_approach4.csv', index=False)
    print(f"\nSaved Two-Stage Approach 4 CatBoost predictions to 'submission_cat_two_stage_approach4.csv'")
    print(f"CatBoost submission shape: {cat_submission_df.shape}")
    print("Sample CatBoost predictions:")
    print(cat_submission_df.head())

if is_mlp_enabled:
    # Store MLP predictions in the requested variable
    mlp_boost_preds = test_mlp.copy()
    
    # Apply clamping to MLP predictions if enabled
    if is_clamp != -1:
        mask_mlp = np.abs(mlp_boost_preds) < is_clamp
        mlp_boost_preds[mask_mlp] = 0
        print(f"Clamped {mask_mlp.sum()} MLP values with absolute value < {is_clamp} to zero")
    
    # Save MLP-only submission
    mlp_submission_df = pd.DataFrame(mlp_boost_preds,
                                   columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)])
    mlp_submission_df['ID'] = test_ids
    mlp_submission_df.to_csv('submission_mlp.csv', index=False)
    print(f"\nSaved MLP predictions to 'submission_mlp.csv'")
    print(f"MLP submission shape: {mlp_submission_df.shape}")
    print("Sample MLP predictions:")
    print(mlp_submission_df.head())
    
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

fname = "submission_two_stage_approach4.csv"
pd.DataFrame(final_pred,
             columns=[f"BlendProperty{i}" for i in range(1, n_tgt+1)]
            ).assign(ID=test_ids).to_csv(fname, index=False)
print(f"\nSaved {fname} (two-stage approach 4)")
print(pd.read_csv(fname).head())

# --- SYNTHETIC BLENDS PREDICTION ---
if predict_syn:
    print("\nWriting syn preds to synthetic_blends.csv for ensemble predictions...")
    for i, col in enumerate(blend_cols):
        syn_df[col] = syn_preds[:, i]
    syn_df.to_csv(SYNTHETIC_PATH, index=False)
    print(f"Synthetic blend predictions written to {SYNTHETIC_PATH}") 

print("\n=== Two-Stage Approach 4 Summary ===")
if use_cat:
    print(f"Stage 1 (Binary Classifier) AUC: {cat_stage1.get_best_score()['validation']['AUC']:.4f}")
    print(f"Final Two-Stage MAPE: {mean_absolute_percentage_error(y, oof_cat):.4f}")
    
    # Calculate zero prediction statistics
    all_zero_probs = oof_cat_stage1.flatten()
    zero_predictions = np.sum(all_zero_probs > gate_threshold)
    total_predictions = len(all_zero_probs)
    print(f"Zero predictions: {zero_predictions}/{total_predictions} ({zero_predictions/total_predictions:.2%})") 