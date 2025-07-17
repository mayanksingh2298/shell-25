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
from utils import optimize_predictions_for_mape, weighted_mse_objective, mse_objective

# Set torch to use single thread to avoid segmentation faults
SYNTHETIC_PATH = "synthetic_blends.csv"
torch.set_num_threads(1)

# ───────── CNN ARCHITECTURE ─────────
class TabularCNN(nn.Module):
    def __init__(self, input_size, output_size=1, dropout=0.3, num_conv_blocks=3, use_pre_nn=False, use_conv2d=True):
        super(TabularCNN, self).__init__()
        
        # Store configuration
        self.input_size = input_size
        self.num_conv_blocks = num_conv_blocks
        self.use_pre_nn = use_pre_nn
        self.dropout_rate = dropout
        self.use_conv2d = use_conv2d
        
        # Optional neural net layer before conv blocks
        if self.use_pre_nn:
            conv_input_size = 64

            self.pre_nn = nn.Linear(input_size, conv_input_size)
            self.pre_nn_bn = nn.BatchNorm1d(conv_input_size)
            self.pre_nn_dropout = nn.Dropout(dropout)
        else:
            conv_input_size = input_size
        
        # Dynamic creation of convolutional blocks
        self.conv_blocks = nn.ModuleList()
        self.bn_blocks = nn.ModuleList()
        self.pool_blocks = nn.ModuleList()
        
        # Channel progression: start with 1 input channel, then 64, 128, 256, 512, ...
        in_channels = 1
        base_channels = 16
        
        for i in range(num_conv_blocks):
            out_channels = base_channels * (2 ** (i))  # 64, 128, 256, 512, ...
            
            if use_conv2d:
                # Using Conv2d
                conv = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=(3, 3), padding=(1, 1))
                bn = nn.BatchNorm2d(out_channels)
                pool = nn.MaxPool2d(kernel_size=(2, 2), padding=(1, 1))
            else:
                # Using Conv1d
                conv = nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1)
                bn = nn.BatchNorm1d(out_channels)
                pool = nn.MaxPool1d(kernel_size=2, padding=1)
            
            self.conv_blocks.append(conv)
            self.bn_blocks.append(bn)
            self.pool_blocks.append(pool)
            
            in_channels = out_channels
        
        # Calculate the size after convolutions
        conv_output_size = self._get_conv_output_size(conv_input_size)
        print(f"conv_output_size: {conv_output_size}")
        
        # Dynamic fully connected layers based on conv output
        fc_layers = []
        bn_layers = []
        
        # Determine FC layer sizes based on conv output
        fc_sizes = [conv_output_size, output_size]
        # if conv_output_size > 2048:
        #     fc_sizes = [conv_output_size, 1024, 512, 256, 128, output_size]
        # elif conv_output_size > 1024:
        #     fc_sizes = [conv_output_size, 512, 256, 128, output_size]
        # elif conv_output_size > 512:
        #     fc_sizes = [conv_output_size, 256, 128, output_size]
        # elif conv_output_size > 256:
        #     fc_sizes = [conv_output_size, 128, 64, output_size]
        # else:
        #     fc_sizes = [conv_output_size, max(64, conv_output_size//2), output_size]
        
        # Create FC layers
        for i in range(len(fc_sizes) - 1):
            fc_layers.append(nn.Linear(fc_sizes[i], fc_sizes[i+1]))
            if i < len(fc_sizes) - 2:  # Don't add BN after the last layer
                bn_layers.append(nn.BatchNorm1d(fc_sizes[i+1]))
        
        self.fc_layers = nn.ModuleList(fc_layers)
        self.bn_fc_layers = nn.ModuleList(bn_layers)
        self.dropout = nn.Dropout(dropout)
        
    def _get_conv_output_size(self, conv_input_size):
        # Create a dummy input to calculate the output size
        if self.use_pre_nn:
            # If using pre-NN, start with original input size and pass through pre-NN
            x = torch.randn(1, conv_input_size)  # After pre-NN it becomes size 64
        else:
            x = torch.randn(1, conv_input_size)
        
        if self.use_conv2d:
            # Reshape for conv2d layers: (batch_size, features) -> (batch_size, 1, height, width)
            # For tabular data, we'll reshape to a square-like grid
            side_length = int(np.ceil(np.sqrt(conv_input_size)))
            # Pad with zeros to make it a perfect square
            padded_length = side_length * side_length
            if x.shape[1] < padded_length:
                padding = torch.zeros(x.shape[0], padded_length - x.shape[1])
                x = torch.cat([x, padding], dim=1)
            
            x = x.view(x.shape[0], 1, side_length, side_length)
        else:
            # Reshape for conv1d layers: (batch_size, features) -> (batch_size, 1, features)
            x = x.unsqueeze(1)
        
        # Pass through all conv blocks
        for i in range(self.num_conv_blocks):
            x = self.conv_blocks[i](x)
            x = self.bn_blocks[i](x)
            x = F.relu(x)
            x = self.pool_blocks[i](x)
        
        return x.view(1, -1).size(1)
    
    def forward(self, x):
        # Optional pre-neural net layer
        if self.use_pre_nn:
            x = self.pre_nn(x)
            x = self.pre_nn_bn(x)
            x = F.relu(x)
            x = self.pre_nn_dropout(x)
        
        if self.use_conv2d:
            # Reshape for conv2d layers: (batch_size, features) -> (batch_size, 1, height, width)
            # For tabular data, we'll reshape to a square-like grid
            side_length = int(np.ceil(np.sqrt(x.shape[1])))
            # Pad with zeros to make it a perfect square
            padded_length = side_length * side_length
            if x.shape[1] < padded_length:
                padding = torch.zeros(x.shape[0], padded_length - x.shape[1], device=x.device)
                x = torch.cat([x, padding], dim=1)
            
            x = x.view(x.shape[0], 1, side_length, side_length)
        else:
            # Reshape for conv1d layers: (batch_size, features) -> (batch_size, 1, features)
            x = x.unsqueeze(1)
        
        # Pass through all conv blocks
        for i in range(self.num_conv_blocks):
            x = self.conv_blocks[i](x)
            x = self.bn_blocks[i](x)
            x = F.relu(x)
            x = self.pool_blocks[i](x)
        
        # Flatten for fully connected layers
        x = x.view(x.size(0), -1)
        
        # Pass through all FC layers
        for i, fc_layer in enumerate(self.fc_layers):
            x = fc_layer(x)
            
            # Apply batch norm and activation for all layers except the last one
            if i < len(self.fc_layers) - 1:
                x = self.bn_fc_layers[i](x)
                x = F.relu(x)
                x = self.dropout(x)
        
        return x

# ───────── CNN TRAINING FUNCTION ─────────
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

def train_cnn_model(X_train, y_train, X_val, y_val, use_weights_in_loss=False, device='cpu', 
                   epochs=5000, patience=1000, verbose=True, num_conv_blocks=3, use_pre_nn=False):
    """
    Train a CNN model for a single target
    
    Args:
        X_train, y_train: Training data
        X_val, y_val: Validation data
        use_weights_in_loss: Whether to use weighted MSE loss
        device: Device to use ('cpu' or 'cuda')
        epochs: Maximum number of epochs
        patience: Early stopping patience
        verbose: Whether to print training progress
        num_conv_blocks: Number of convolutional blocks to use (1-5)
        use_pre_nn: Whether to use optional neural net layer before conv blocks
    """
    # Ensure we're using CPU to avoid segmentation faults
    device = 'cpu'
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        device = 'cuda'
    
    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1) if len(y_train.shape) == 1 else torch.FloatTensor(y_train)
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.FloatTensor(y_val).unsqueeze(1) if len(y_val.shape) == 1 else torch.FloatTensor(y_val)
    
    # Create model
    model = TabularCNN(
        input_size=X_train.shape[1], 
        output_size=1,
        dropout=0,
        num_conv_blocks=1,
        use_pre_nn=True
    )
    
    model.to(device)
    
    # Create optimizer
    optimizer = optim.Adam(
        model.parameters(), 
        lr=0.001, 
        weight_decay=1e-4
    )
    
    # Learning rate scheduler
    # scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    #     optimizer, mode='min', factor=0.5, patience=200, verbose=False
    # )
    
    # Select loss function based on use_weights_in_loss flag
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
            batch_loss = criterion(batch_pred, y_batch)
            batch_loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            total_train_loss += batch_loss.item() * len(batch_indices)
        
        train_loss = total_train_loss / n_samples
        # Validation
        model.eval()
        with torch.no_grad():
            # Process validation in batches
            n_val_samples = X_val_tensor.shape[0]
            val_preds = []
            
            for start_idx in range(0, n_val_samples, batch_size):
                end_idx = min(start_idx + batch_size, n_val_samples)
                val_batch = X_val_tensor[start_idx:end_idx].to(device)
                batch_pred = model(val_batch)
                val_preds.append(batch_pred)
            
            val_pred = torch.cat(val_preds, dim=0)
            val_pred = val_pred.squeeze(1).to("cpu")

            train_mape = mean_absolute_percentage_error(y_train_tensor.squeeze().to("cpu"), model(X_train_tensor.to(device)).to("cpu") )
            
            # Calculate MAPE for validation
            val_loss = mean_absolute_percentage_error(y_val_tensor.squeeze().to("cpu"), val_pred)
            
            if epoch % 20 == 0 and verbose:
                print(f"Epoch: {epoch} (Best: {best_epoch}), train_loss: {train_loss:.6f}, train_mape: {train_mape:.6f}, val_mape: {val_loss:.6f}")
        
        # Learning rate scheduling
        # scheduler.step(val_loss)
        
        # Early stopping check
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

# ───────── FLAGS AND CONFIGURATION ─────────
is_gpu            = False     # True → GPU trees & CatBoost
use_cnn           = True      # include CNN?
use_weights_in_loss = False   # True → weighted MSE (1/|y| weights), False → standard MSE
remove_anomalies  = False
add_physics_feats = True      # weighted-mean/var + spread features
drop_frac_cols    = False     # drop fraction columns from dataframe

# ───────── FLAGS ─────────
use_syn_to_train  = False
predict_syn       = False
N_SPLITS, SEED    = 5, 42
local_preds_clamper = 1e-10

# ───────── LOAD DATA ─────────
train_df = pd.read_csv("train.csv")
test_df  = pd.read_csv("test.csv")

class MAPEMetric:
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
# index_original = 9999999999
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

# Initialize prediction arrays
if use_cnn:
    oof_cnn = np.zeros((n_train, n_tgt))
    test_cnn = np.zeros((n_test, n_tgt))

# ───────── CV LOOP ─────────
for fold, (tr_idx, val_idx) in tqdm(enumerate(kf.split(X, y, train_df), 1),
                                    total=N_SPLITS, desc="Outer CV"):
    
    
    X_tr, X_val = X[tr_idx], X[val_idx]
    y_tr, y_val = y[tr_idx], y[val_idx]
    
    # Print distribution info for Component5_fraction
    comp5_train = train_df.iloc[tr_idx]['Component5_fraction']
    comp5_val = train_df.iloc[val_idx]['Component5_fraction']
    comp5_test = test_feats['Component5_fraction']
    print(f"Component5_fraction means - Train: {comp5_train.mean():.4f}, Val: {comp5_val.mean():.4f}, Test: {comp5_test.mean():.4f}")

    for t in tqdm(range(n_tgt), total=n_tgt, desc="Targets", leave=False):
        
        monotone_constraints = "(0,0,0,1,0)"
        if t in [8,2,0]:
            monotone_constraints = "(0,0,0,0,1)"

        if t not in [1]:
            continue

        # CNN Training (one model per target)
        if use_cnn:
            print(f"Training CNN for fold {fold}, target {t}")
            
            # Use only the first 55 features for CNN (original features)
            X_tr_cnn = X_tr[:, :index_original]
            X_val_cnn = X_val[:, :index_original]
            
            # Train CNN model
            cnn_model = train_cnn_model(
                X_tr_cnn, y_tr[:, t], X_val_cnn, y_val[:, t], 
                use_weights_in_loss=False, 
                device='cpu', 
                verbose=True,
            )
            
            # Make predictions
            cnn_model.eval()
            with torch.no_grad():
                # OOF predictions
                X_val_tensor = torch.FloatTensor(X_val_cnn)
                val_pred = cnn_model(X_val_tensor).squeeze().numpy()
                oof_cnn[val_idx, t] = val_pred
                
                # Test predictions
                X_test_tensor = torch.FloatTensor(X_test[:, :index_original])
                test_pred = cnn_model(X_test_tensor).squeeze().numpy()
                test_cnn[:, t] += test_pred / N_SPLITS
            
            print(f"CNN MAPE for fold {fold}, target {t}: {mean_absolute_percentage_error(y_val[:, t], oof_cnn[val_idx, t]):.4f}")


    # Print fold results
    if use_cnn:
        print(f"Fold {fold} CNN MAPE: {mean_absolute_percentage_error(y_val, oof_cnn[val_idx, :]):.4f}")

# ───────── CV METRICS ─────────
print("\nOOF MAPE")
if use_cnn:
    print(" CNN :", mean_absolute_percentage_error(y, oof_cnn))

# ───────── STACKING ─────────
final_pred = np.zeros((n_test, n_tgt))
oof_ensemble = np.zeros((n_train, n_tgt))  # for ensemble MAPE calculation

# save to pickle file
data = {}
for t in range(n_tgt):
    if use_cnn:
        data[f"oof_cnn_{t}"] = oof_cnn[:, t]
        data[f"test_cnn_{t}"] = test_cnn[:, t]
    
pickle.dump(data, open("data_cnn.pkl", "wb"))
