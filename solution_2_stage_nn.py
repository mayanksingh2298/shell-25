import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import pickle
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor, log_evaluation
from catboost import CatBoostRegressor
from tqdm import tqdm
from scipy.optimize import minimize
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn import functional as F
from utils import train_custom_mlp, optimize_predictions_for_mape, weighted_mse_objective, mse_objective

# Set torch to use single thread to avoid segmentation faults
SYNTHETIC_PATH = "synthetic_blends.csv"
torch.set_num_threads(1)

# ───────── FLAGS & SETTINGS ─────────
use_2stage = True             # Use 2-stage NN approach
use_weights_in_loss = False   # Use weighted loss in both stages
add_physics_feats = True      # Add physics features
remove_anomalies = False      # Remove anomalies
drop_frac_cols = False        # Drop fraction columns
use_syn_to_train = False      # Use synthetic data for training
predict_syn = False           # Predict synthetic data

N_SPLITS, SEED = 5, 42
ridge_alpha = 0.01
is_clamp = -1
local_preds_clamper = 1e-10

print(f"ridge_alpha: {ridge_alpha}")
print(f"is_clamp: {is_clamp}")
print(f"use_2stage: {use_2stage}")

# ───────── STAGE 2 NN ARCHITECTURE ─────────
class Stage2NN(nn.Module):
    def __init__(self, input_size, output_size=1, dropout=0.3, hidden_sizes=[128, 64]):
        super(Stage2NN, self).__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, output_size))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)

# ───────── STAGE 2 TRAINING FUNCTION ─────────
class WeightedMSELoss(nn.Module):
    def __init__(self, epsilon=1e-8):
        super(WeightedMSELoss, self).__init__()
        self.epsilon = epsilon
    
    def forward(self, y_pred, y_true):
        # Calculate weights as 1/|y_true|
        weights = 1.0 / (torch.abs(y_true) + self.epsilon)
        # Weighted MSE: w * (y_true - y_pred)^2
        weighted_mse = torch.mean(weights * (y_true - y_pred) ** 2)
        return weighted_mse

def train_stage2_model(X_train, y_train, X_val, y_val, use_weights_in_loss=False, device='cpu', 
                      epochs=3000, patience=500, verbose=True):
    """
    Train Stage 2 neural network with original features + Stage 1 meta-feature
    """
    device = 'cpu'  # Ensure CPU usage
    
    # Set random seed
    torch.manual_seed(42)
    if torch.cuda.is_available():
        device = 'cuda'
    
    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train)
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.FloatTensor(y_val)
    
    # Create model
    model = Stage2NN(
        input_size=X_train.shape[1], 
        output_size=1,
        hidden_sizes=[64,32],
        dropout=0.2
    ).to(device)
    
    # Create optimizer
    optimizer = optim.Adam(
        model.parameters(), 
        lr=0.002, 
        weight_decay=1e-5
    )
    
    # Select loss function
    if use_weights_in_loss:
        criterion = WeightedMSELoss()
    else:
        criterion = nn.MSELoss()
    
    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    best_epoch = -1
    
    for epoch in range(epochs):
        # Training
        model.train()
        batch_size = 64
        n_samples = X_train_tensor.shape[0]
        indices = torch.randperm(n_samples)
        total_train_loss = 0
        
        for start_idx in range(0, n_samples, batch_size):
            end_idx = min(start_idx + batch_size, n_samples)
            batch_indices = indices[start_idx:end_idx]
            
            X_batch = X_train_tensor[batch_indices].to(device)
            y_batch = y_train_tensor[batch_indices].to(device)
            
            optimizer.zero_grad()
            batch_pred = model(X_batch)
            # If y_batch is one-dimensional, add another dimension
            if len(y_batch.shape) == 1:
                y_batch = y_batch.unsqueeze(1)
            batch_loss = criterion(batch_pred, y_batch)
            batch_loss.backward()
            optimizer.step()
            
            total_train_loss += batch_loss.item() * len(batch_indices)
        
        train_loss = total_train_loss / n_samples
        
        # Validation
        model.eval()
        with torch.no_grad():
            # Also process validation in batches to handle large datasets
            n_val_samples = X_val_tensor.shape[0]
            val_preds = []
            
            for start_idx in range(0, n_val_samples, batch_size):
                end_idx = min(start_idx + batch_size, n_val_samples)
                val_batch = X_val_tensor[start_idx:end_idx].to(device)
                batch_pred = model(val_batch)
                val_preds.append(batch_pred)
            
            train_mape = mean_absolute_percentage_error(y_train_tensor, model(X_train_tensor.to(device)).to("cpu"))
            
            val_pred = torch.cat(val_preds, dim=0)
            if val_pred.shape[1] == 1:
                val_pred = val_pred.squeeze(1)
            val_loss = mean_absolute_percentage_error(y_val_tensor, val_pred.to("cpu"))
            if epoch % 50 == 0 and verbose:
                print(f"Epoch: {epoch} (Best: {best_epoch}), train_loss: {train_loss}, train_mape: {train_mape}, val_mape: {val_loss}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Create a deep copy of the model state to avoid reference issues
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    model.eval()
    
    return model

# ───────── DISTRIBUTION-AWARE CV CLASS ─────────
class DistributionAwareCV:
    def __init__(self, n_splits=5, test_data=None, stratify_col=None, random_state=42):
        self.n_splits = n_splits
        self.test_data = test_data
        self.stratify_col = stratify_col
        self.random_state = random_state
    
    def split(self, X, y, df):
        np.random.seed(self.random_state)
        n_samples = X.shape[0]
        
        if self.stratify_col and self.stratify_col in df.columns:
            # Create bins for stratification based on the column
            col_values = df[self.stratify_col].values
            n_bins = min(10, len(np.unique(col_values)))
            bins = np.percentile(col_values, np.linspace(0, 100, n_bins + 1))
            bins[-1] += 1e-8  # Ensure the last value is included
            stratify_labels = np.digitize(col_values, bins) - 1
            
            # Use StratifiedKFold
            skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
            for train_idx, val_idx in skf.split(X, stratify_labels):
                yield train_idx, val_idx
        else:
            # Use regular KFold
            kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
            for train_idx, val_idx in kf.split(X, y):
                yield train_idx, val_idx

# ───────── DATA LOADING & FEATURE ENGINEERING ─────────
print("Loading training and test data...")
train_df = pd.read_csv("train.csv", )
test_feats = pd.read_csv("test.csv", )

print(f"Train shape: {train_df.shape}")
print(f"Test shape:  {test_feats.shape}")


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
                excess_1 = xi * pi - xj*pj # A₁ term  
                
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

    # df[[f"wmean_prop{i+1}" for i in range(10)]] = wmean
    # df[[f"wssquares_prop{i+1}" for i in range(10)]] = wssquares
    # df[[f"wvar_prop{i+1}"  for i in range(10)]] = wvar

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
    # for i, col in enumerate(frac_cols):
    #     df[f"clr_{col}"] = clr_values[:, i]

    rk_df = pd.DataFrame(rk_features, columns=rk_columns, index=df.index)
    # df = pd.concat([df, rk_df], axis=1)

    return df
if add_physics_feats:
    train_df = add_phys_feats(train_df.copy())
    test_feats = add_phys_feats(test_feats.copy())

if remove_anomalies:
    from detect_anomalies import get_anomaly_indices
    train_df = train_df.drop(get_anomaly_indices(train_df))

# ───────── SPLIT FEATURES/TARGETS ─────────
feature_cols = train_df.columns[:55]
blend_cols = [c for c in train_df.columns if c.startswith("BlendProperty")]
extra_cols = [c for c in train_df.columns
              if c.startswith(("wmean_", "wvar_", "wssquares_", "wlse_", "wrms_", "whmean_", "spread_", "rk_", "clr_", "max_", "min_", "range_", "blend_entropy", "high_comp", "max_frac", "min_frac", "range_frac", "frac_prod_", "frac_sq_"))]
all_cols = list(feature_cols) + (extra_cols if add_physics_feats else [])
original_feature_cols = list(feature_cols)  # Store original 55 features for Stage 1

print(f"Original features: {len(original_feature_cols)}")
print(f"Total features: {len(all_cols)}")

# Handle synthetic data if needed
if use_syn_to_train or predict_syn:
    print("\nProcessing synthetic_blends.csv for ensemble predictions...")
    syn_df = pd.read_csv(SYNTHETIC_PATH)
    syn_feats = add_phys_feats(syn_df.copy())
    syn_X = syn_feats[all_cols].to_numpy()
    syn_y = syn_df[blend_cols].to_numpy()

X = train_df[all_cols].to_numpy()
y = train_df[blend_cols].to_numpy()
X_original = train_df[original_feature_cols].to_numpy()  # Original 55 features for Stage 1

if use_syn_to_train:
    np.random.seed(SEED)
    sample_size = int(0.02 * syn_X.shape[0])
    sample_indices = np.random.choice(syn_X.shape[0], size=sample_size, replace=False)
    syn_X = syn_X[sample_indices]
    syn_y = syn_y[sample_indices]
    syn_X_original = syn_feats.iloc[sample_indices][original_feature_cols].to_numpy()
    print(f"Sampled {sample_size} rows ({sample_size/syn_df.shape[0]:.1%}) from synthetic data")
    X = np.concatenate([X, syn_X], axis=0)
    y = np.concatenate([y, syn_y], axis=0)
    X_original = np.concatenate([X_original, syn_X_original], axis=0)

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")
print(f"X_original shape: {X_original.shape}")

X_test = test_feats[all_cols].to_numpy()
X_test_original = test_feats[original_feature_cols].to_numpy()
n_tgt = y.shape[1]
n_train, n_test = X.shape[0], X_test.shape[0]

# ───────── CV PREPARATION ─────────
kf = DistributionAwareCV(n_splits=N_SPLITS, test_data=X_test, stratify_col='Component5_fraction', random_state=SEED)
print("Using distribution-aware CV that considers test distribution similarity")

# Initialize prediction arrays
if use_2stage:
    oof_2stage = np.zeros((n_train, n_tgt))
    test_2stage = np.zeros((n_test, n_tgt))

# ───────── CV LOOP ─────────
for fold, (tr_idx, val_idx) in tqdm(enumerate(kf.split(X, y, train_df), 1), 
                                   total=N_SPLITS, desc="Outer CV"):
    
    X_tr, X_val = X[tr_idx], X[val_idx]
    X_tr_orig, X_val_orig = X_original[tr_idx], X_original[val_idx]
    y_tr, y_val = y[tr_idx], y[val_idx]
    
    # Print distribution info
    comp5_train = train_df.iloc[tr_idx]['Component5_fraction']
    comp5_val = train_df.iloc[val_idx]['Component5_fraction']
    comp5_test = test_feats['Component5_fraction']
    print(f"Component5_fraction means - Train: {comp5_train.mean():.4f}, Val: {comp5_val.mean():.4f}, Test: {comp5_test.mean():.4f}")
    
    # Train each target separately
    for t in tqdm(range(n_tgt), total=n_tgt, desc="Targets", leave=False):
        
        # Skip certain targets for testing (same as original)
        if t not in [8]:
            continue
        
        # 2-Stage NN Training
        if use_2stage:
            print(f"Training 2-Stage NN for fold {fold}, target {t}")
            
            # ═══ STAGE 1: Train MLP on original features ═══
            print(f"  Stage 1: Training MLP on original {X_tr_orig.shape[1]} features")
            
            # Train Stage 1 MLP using utils function
            stage1_model = train_custom_mlp(
                X_tr_orig, y_tr[:, t:t+1], X_val_orig, y_val[:, t:t+1],
                use_weights_in_loss=use_weights_in_loss,
                device='cpu',
                epochs=3000,
                patience=500,
                verbose=True
            )
            
            # Get Stage 1 predictions
            stage1_model.eval()
            with torch.no_grad():
                # Validation predictions (for Stage 2 training)
                X_val_tensor = torch.FloatTensor(X_val_orig)
                stage1_val_pred = stage1_model(X_val_tensor).squeeze().numpy()
                
                # Training predictions (for Stage 2 training) 
                X_tr_tensor = torch.FloatTensor(X_tr_orig)
                stage1_tr_pred = stage1_model(X_tr_tensor).squeeze().numpy()
                
                # Test predictions (for Stage 2 final prediction)
                X_test_tensor = torch.FloatTensor(X_test_original)
                stage1_test_pred = stage1_model(X_test_tensor).squeeze().numpy()
            
            print(f"  Stage 1 MAPE: {mean_absolute_percentage_error(y_val[:, t], stage1_val_pred):.4f}")
            
            # ═══ STAGE 2: Train NN with original features + Stage 1 meta-feature ═══
            print(f"  Stage 2: Training NN with {X_tr.shape[1]} features + 1 meta-feature")
            
            # Create augmented features: original features + Stage 1 prediction
            X_tr_stage2 = np.column_stack([X_tr, stage1_tr_pred])
            X_val_stage2 = np.column_stack([X_val, stage1_val_pred])
            X_test_stage2 = np.column_stack([X_test, stage1_test_pred])
            
            # Train Stage 2 NN
            stage2_model = train_stage2_model(
                X_tr_stage2, y_tr[:, t], X_val_stage2, y_val[:, t],
                use_weights_in_loss=use_weights_in_loss,
                device='cpu',
                epochs=10000,
                patience=5000,
                verbose=True
            )
            
            # Make final predictions using Stage 2
            stage2_model.eval()
            with torch.no_grad():
                # OOF predictions
                X_val_stage2_tensor = torch.FloatTensor(X_val_stage2)
                val_pred = stage2_model(X_val_stage2_tensor).squeeze().numpy()
                oof_2stage[val_idx, t] = val_pred
                
                # Test predictions
                X_test_stage2_tensor = torch.FloatTensor(X_test_stage2)
                test_pred = stage2_model(X_test_stage2_tensor).squeeze().numpy()
                test_2stage[:, t] += test_pred / N_SPLITS
            
            stage2_mape = mean_absolute_percentage_error(y_val[:, t], oof_2stage[val_idx, t])
            print(f"  Stage 2 MAPE: {stage2_mape:.4f}")
            print(f"  Improvement: {mean_absolute_percentage_error(y_val[:, t], stage1_val_pred) - stage2_mape:.4f}")
    
    # Print fold results
    if use_2stage:
        print(f"Fold {fold} 2-Stage MAPE: {mean_absolute_percentage_error(y_val, oof_2stage[val_idx, :]):.4f}")

# ───────── CV METRICS ─────────
print("\nOOF MAPE Results:")
if use_2stage:
    print(" 2-Stage NN:", mean_absolute_percentage_error(y, oof_2stage))

# ───────── SAVE PREDICTIONS ─────────
data = {}
for t in range(n_tgt):
    if use_2stage:
        data[f"oof_2stage_{t}"] = oof_2stage[:, t]
        data[f"test_2stage_{t}"] = test_2stage[:, t]

pickle.dump(data, open("data_2stage_nn.pkl", "wb"))

# ───────── CREATE SUBMISSION ─────────
if use_2stage:
    final_pred = test_2stage.copy()
    
    # Apply clamping if specified
    if is_clamp > 0:
        final_pred = np.clip(final_pred, is_clamp, None)
    elif is_clamp == -1:
        final_pred = np.maximum(final_pred, local_preds_clamper)
    
    # Create submission
    submission_df = pd.DataFrame({
        'ID': test_feats.index,
        **{f'BlendProperty{i+1}': final_pred[:, i] for i in range(n_tgt)}
    })
    
    submission_df.to_csv('submission.csv', index=False)
    print(f"✅ Saved submission to submission.csv")
    print(f"Submission shape: {submission_df.shape}")
    print(f"Prediction range: [{final_pred.min():.6f}, {final_pred.max():.6f}]")

print("\n🎯 2-Stage NN Training Complete!")
print("Stage 1: MLP on original 55 features")
print("Stage 2: NN on all features + Stage 1 meta-feature") 