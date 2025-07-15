import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_percentage_error
from catboost import CatBoostRegressor
from tqdm import tqdm
import os

# Create logs directory if it doesn't exist
os.makedirs("logs", exist_ok=True)

# ───────── CONFIGURATION ─────────
is_gpu            = False     # True → GPU trees & CatBoost
use_weights_in_loss = False    # True → weighted MSE (1/|y| weights), False → standard MSE
add_physics_feats = True      # weighted-mean/var + spread features
SEED              = 42

# ───────── LOAD DATA ─────────
train_df = pd.read_csv("train.csv")
test_df  = pd.read_csv("test.csv")

# detach test features from ID immediately
test_ids   = test_df.pop("ID").values
test_feats = test_df.copy()          # keep a feature-only frame

# ───────── CUSTOM MAPE METRIC ─────────
class MAPEMetric:
    def is_max_optimal(self):
        return False 

    def evaluate(self, approxes, target, weight):            
        assert len(approxes) == 1
        assert len(target) == len(approxes[0])
        epsilon = 2.220446049250313e-16
        y_true_abs = np.abs(target)
        approx = approxes[0]
        score = np.mean(np.abs(approx - target) / (np.maximum(y_true_abs, epsilon)))
        return score, 1

    def get_final_error(self, error, weight):
        return error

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
                excess_1 = xi*pi - xj*pj
                rk_features.extend([excess_0, excess_1])
    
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

    # Add Redlich-Kister interaction features
    rk_features = add_redlich_kister_features(df)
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

    rk_df = pd.DataFrame(rk_features, columns=rk_columns, index=df.index)
    df = pd.concat([df, rk_df], axis=1)

    return df

# Apply feature engineering
if add_physics_feats:
    print("Adding physics features...")
    train_df = add_phys_feats(train_df.copy())
    test_feats = add_phys_feats(test_feats.copy())

# ───────── SPLIT FEATURES/TARGETS ─────────
feature_cols = train_df.columns[:55]
blend_cols   = [c for c in train_df.columns if c.startswith("BlendProperty")]
extra_cols   = [c for c in train_df.columns
                if c.startswith(("wmean_", "wvar_", "wssquares_", "wlse_", "wrms_", "whmean_", "spread_", "rk_", "clr_"))]
all_cols     = list(feature_cols) + (extra_cols if add_physics_feats else [])

X = train_df[all_cols].to_numpy()
y = train_df[blend_cols].to_numpy()
X_test = test_feats[all_cols].to_numpy()
n_tgt = y.shape[1]

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")
print(f"X_test shape: {X_test.shape}")

# ───────── TRAIN/VAL SPLIT ─────────
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=SEED)
print(f"Training set: {X_train.shape[0]} samples")
print(f"Validation set: {X_val.shape[0]} samples")

# ───────── TRAINING ─────────
test_preds = np.zeros((X_test.shape[0], n_tgt))

print("\nTraining CatBoost models for each target...")
for t in tqdm(range(n_tgt), desc="Targets"):
    # Calculate sample weights for weighted MSE if needed
    if use_weights_in_loss:
        sample_weights = 1.0 / (np.abs(y_train[:, t]) + 1e-8)
        sample_weights = sample_weights / sample_weights.mean()  # Normalize
    else:
        sample_weights = None
    
    # Create log filename
    log_filename = f"logs/catboost_target{t}.log"
    
    # Train CatBoost model
    cat = CatBoostRegressor(
        iterations=8000, 
        learning_rate=0.03169715332510228, 
        depth=4,
        l2_leaf_reg=1.3737612982972793, 
        loss_function="RMSE",  
        eval_metric=MAPEMetric(),
        random_seed=SEED, 
        task_type=("GPU" if is_gpu else "CPU"),
        od_type="Iter", 
        verbose=True,  # Less verbose output
        monotone_constraints="(0,0,0,1,0)", 
        use_best_model=True,
        early_stopping_rounds=20000,

    )
    
    # Fit the model
    cat.fit(
        X_train, y_train[:, t],
        eval_set=(X_val, y_val[:, t]),
        sample_weight=sample_weights, 
        use_best_model=True,
    )
    
    # Calculate validation MAPE
    val_preds = cat.predict(X_val)
    val_mape = mean_absolute_percentage_error(y_val[:, t], val_preds)
    print(f"Target {t} validation MAPE: {val_mape:.4f}")
    
    # Make predictions on test set
    test_preds[:, t] = cat.predict(X_test)

# ───────── SUBMISSION ─────────
print("\nCreating submission file...")
submission = pd.DataFrame({'ID': test_ids})
for i, col in enumerate(blend_cols):
    submission[col] = test_preds[:, i]

submission.to_csv('submission_catboost.csv', index=False)
print("Submission saved to 'submission_catboost.csv'") 