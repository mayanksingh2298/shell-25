import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pickle
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import warnings
warnings.filterwarnings('ignore')
# from tabm import TabM
from tab_transformer_pytorch import FTTransformer
# Try to import rtdl for FT Transformer
# try:
#     import rtdl
#     HAS_RTDL = True
#     print("✅ RTDL library found - using official FT Transformer")
# except ImportError:
#     HAS_RTDL = False
#     print("⚠️  RTDL library not found - using custom FT Transformer implementation")
from pytorch_tabnet.tab_model import TabNetClassifier, TabNetRegressor
from pytorch_tabnet.metrics import Metric
from utils import optimize_predictions_for_mape
from tabpfn import TabPFNRegressor
from sklearn.model_selection import StratifiedKFold
from tabpfn.config import ModelInterfaceConfig
from tabpfn.model.config import ModelConfig
from tabpfn_extensions.post_hoc_ensembles.sklearn_interface import AutoTabPFNRegressor
# from hypertab import HyperTabClassifier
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

class MAPEMetric(Metric):
    """
    MAPE.
    """

    def __init__(self):
        self._name = "mape"
        self._maximize = False

    def __call__(self, y_true, y_score):
        """
        Compute AUC of predictions.

        Parameters
        ----------
        y_true : np.ndarray
            Target matrix or vector
        y_score : np.ndarray
            Score matrix or vector

        Returns
        -------
        float
            AUC of predictions vs targets.
        """
        # print(y_true)
        # print(y_score)
        return mean_absolute_percentage_error(y_true, y_score)

# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

# Set torch to use single thread to avoid segmentation faults
torch.set_num_threads(1)

# Model configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# Training parameters
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
MAX_EPOCHS = 1000
PATIENCE = 1000
N_SPLITS = 5
import os
CV_COL = int(os.environ.get('CV_COL', 5))  # 1,2,3,4,5
SEED = 42 * (2**(5-CV_COL))

# FT Transformer parameters
D_TOKEN = 64  # Token dimension
N_BLOCKS = 3   # Number of transformer blocks
ATTENTION_DROPOUT = 0.2
FFN_DROPOUT = 0.1
RESIDUAL_DROPOUT = 0.0

# Feature engineering flags
add_physics_feats = True
remove_anomalies = False
drop_frac_cols = False

# 2-stage training configuration
drop_stage1_same_target = False  # Set to True to exclude Stage 1 prediction of current target in Stage 2

print("="*80)
print("FT TRANSFORMER SOLUTION FOR BLEND PROPERTY PREDICTION")
print("="*80)
print(f"Batch size: {BATCH_SIZE}")
print(f"Learning rate: {LEARNING_RATE}")
print(f"Max epochs: {MAX_EPOCHS}")
print(f"Cross-validation: {N_SPLITS}-fold")
print(f"Random seed: {SEED}")

# ═══════════════════════════════════════════════════════════════════════════
# CUSTOM FT TRANSFORMER IMPLEMENTATION (FALLBACK)
# ═══════════════════════════════════════════════════════════════════════════

class MultiheadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, d_model)
        
    def forward(self, x):
        batch_size, seq_len, d_model = x.shape
        
        # Linear transformations and split into heads
        q = self.q_linear(x).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_linear(x).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_linear(x).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(self.d_head)
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        
        return self.out(attn_output)

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()
        
    def forward(self, x):
        return self.linear2(self.dropout(self.activation(self.linear1(x))))

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, attention_dropout=0.1, ffn_dropout=0.1, residual_dropout=0.0):
        super().__init__()
        self.attention = MultiheadAttention(d_model, n_heads, attention_dropout)
        self.feed_forward = FeedForward(d_model, d_ff, ffn_dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(residual_dropout)
        
    def forward(self, x):
        # Self-attention with residual connection
        attn_output = self.attention(x)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Feed-forward with residual connection
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x

def create_ft_transformer(n_features, n_targets, is_tuning = False):
    """Create FT Transformer model using rtdl if available, otherwise custom implementation"""
    # from hypertab import HyperTabClassifier
    # DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

    # clf = HyperTabClassifier(0.5, device=DEVICE, test_nodes=100, epochs=10, hidden_dims=5,)
    # return clf
        
    
    
    # from tabpfn import TabPFNRegressor
    # tabpfn_config = ModelInterfaceConfig()
    # # tabpfn_config.POLYNOMIAL_FEATURES = "all"
    # # model_config = ModelConfig(emsize=100)
    
    n_estimators = 8
    if not is_tuning:
        model = TabPFNRegressor(random_state=SEED, n_estimators=n_estimators)
    else:
    
        model = AutoTabPFNRegressor(
            max_time=300,
            # n_estimators=16,
            random_state=42,
            ignore_pretraining_limits=True,
            # n_jobs=1,
            # n_jobs_inference=1,
        )
    # from tabpfn_extensions.hpo import TunedTabPFNRegressor
    # model = TunedTabPFNRegressor(
    #     random_state=42,
    #     # ignore_pretraining_limits=True,
    #     # n_jobs=1,
    #     # n_jobs_inference=1,
    # )
    
    return model


    # model = TabNetRegressor(optimizer_fn=torch.optim.Adam,
    # optimizer_params=dict(lr=1e-3))
    # return model
    
    model = FTTransformer(
        # categories = (10, 5, 6, 5, 8),      # tuple containing the number of unique values within each category
        categories = (),
        num_continuous = 55,                # number of continuous values
        dim = 32,                           # dimension, paper set at 32
        dim_out = 1,                        # binary prediction, but could be anything
        depth = 3,                          # depth, paper recommended 6
        heads = 6,                          # heads, paper recommends 8
        attn_dropout = 0.1,                 # post-attention dropout
        ff_dropout = 0.1,                    # feed forward dropout
    )
    
    # print("using tabm")
    # model = TabM.make(
    #     n_num_features=n_features,
    #     d_out=n_targets,
    #     d_block=D_TOKEN,
    #     dropout=ATTENTION_DROPOUT
    # )
    
    
    # if HAS_RTDL:
    #     # Use official rtdl implementation
    #     model = rtdl.FTTransformer.make_default(
    #         n_num_features=n_features,
    #         cat_cardinalities=None,  # No categorical features
    #         d_token=D_TOKEN,
    #         n_blocks=N_BLOCKS,
    #         attention_dropout=ATTENTION_DROPOUT,
    #         ffn_dropout=FFN_DROPOUT,
    #         residual_dropout=RESIDUAL_DROPOUT,
    #         d_out=n_targets,
    #     )
    # else:
    #     # Use custom implementation
    #     model = CustomFTTransformer(
    #         n_features=n_features,
    #         n_targets=n_targets,
    #         d_token=D_TOKEN,
    #         n_blocks=N_BLOCKS,
    #         attention_dropout=ATTENTION_DROPOUT,
    #         ffn_dropout=FFN_DROPOUT,
    #         residual_dropout=RESIDUAL_DROPOUT
    #     )
    
    return model.to(DEVICE)

# ═══════════════════════════════════════════════════════════════════════════
# FEATURE ENGINEERING FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def add_redlich_kister_features(df):
    """Add Redlich-Kister interaction features"""
    fractions = df[['Component1_fraction', 'Component2_fraction', 
                   'Component3_fraction', 'Component4_fraction', 'Component5_fraction']].values
    
    properties = df[[f"Component{c}_Property{p}" for p in range(1,11) for c in range(1,6)]]
    properties = properties.values.reshape(-1, 10, 5).transpose(0, 2, 1)

    rk_features = []
    
    for i in range(5):
        for j in range(i+1, 5):
            xi, xj = fractions[:, i], fractions[:, j]
            
            for p in range(10):
                pi, pj = properties[:, i, p], properties[:, j, p]
                
                excess_0 = xi * xj * (pi - pj)
                excess_1 = xi * pi - xj * pj
                
                rk_features.extend([excess_0, excess_1])
    
    return np.column_stack(rk_features)

def add_phys_feats(df: pd.DataFrame) -> pd.DataFrame:
    """Add physics-based features"""
    df = df.copy()
    
    frac_cols = df.columns[:5]
    prop_cols = [f"Component{c}_Property{p}" for p in range(1, 11) for c in range(1, 6)]

    P = df[prop_cols].to_numpy().reshape(-1, 10, 5).transpose(0, 2, 1)
    F = df[frac_cols].to_numpy()[..., None]

    # Weighted statistics
    wmean = (F * P).sum(axis=1)
    wssquares = (F * P**2).sum(axis=1)
    wvar = (F * (P - wmean[:, None, :])**2).sum(axis=1)
    
    epsilon = 1e-10
    whmean = 1.0 / ((F / (P + epsilon)).sum(axis=1) + epsilon)
    wlse = np.log(np.sum(F * np.exp(P), axis=1) + epsilon)
    wrms = np.sqrt(wssquares)

    df[[f"wmean_prop{i+1}" for i in range(10)]] = wmean
    df[[f"wssquares_prop{i+1}" for i in range(10)]] = wssquares
    df[[f"wvar_prop{i+1}" for i in range(10)]] = wvar

    # Replace original component properties with fraction-weighted scores
    for c in range(1, 6):
        for p in range(1, 11):
            col_name = f"Component{c}_Property{p}"
            df[col_name] = df[f"Component{c}_fraction"] * df[col_name]

    # Add CLR transformation of component fractions
    fractions = df[frac_cols].values
    fractions_safe = np.maximum(fractions, epsilon)
    geom_mean = np.exp(np.mean(np.log(fractions_safe), axis=1, keepdims=True))
    clr_values = np.log(fractions_safe / geom_mean)
    
    # for i, col in enumerate(frac_cols):
    #     df[f"clr_{col}"] = clr_values[:, i]

    # Add Redlich-Kister features
    rk_features = add_redlich_kister_features(df)
    rk_columns = [f"rk_pair{i}_{j}_prop{p}_term{t}" 
                  for i in range(5) for j in range(i+1,5) 
                  for p in range(1,11) for t in range(rk_features.shape[1]//100)]
    
    rk_df = pd.DataFrame(rk_features, columns=rk_columns, index=df.index)
    # df = pd.concat([df, rk_df], axis=1)

    return df

# ═══════════════════════════════════════════════════════════════════════════
# TRAINING FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def mape_loss(y_pred, y_true):
    """MAPE loss function for PyTorch"""
    epsilon = 1e-8
    return torch.mean(torch.abs((y_true - y_pred) / (torch.abs(y_true) + epsilon)))

def rmse_loss(y_pred, y_true):
    """RMSE loss function for PyTorch"""
    return torch.sqrt(torch.mean((y_pred - y_true) ** 2))

def weighted_mse_loss(y_pred, y_true):
    """Weighted RMSE loss function for PyTorch"""
    weights = 1.0 / (torch.abs(y_true) + 1e-8)
    return torch.mean(weights * (y_pred - y_true) ** 2)

def train_ft_transformer(model, train_loader, val_loader, epochs=MAX_EPOCHS, patience=PATIENCE):
    """Train FT Transformer with early stopping"""
    # model.fit(
    #     X_train, Y_train,
    #     eval_set=[(X_valid, y_valid)]
    # )
    
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)
    # scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.8, patience=10)
    
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    
    train_losses = []
    val_losses = []
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        n_batches = 0

        tmp_y = []
        tmp_preds = []
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(np.array([]), batch_x)
            tmp_y.append(batch_y)
            tmp_preds.append(outputs)
            # loss = weighted_mse_loss(outputs, batch_y)
            loss = rmse_loss(outputs, batch_y)
            # loss = mape_loss(outputs, batch_y)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            n_batches += 1
        
        avg_train_loss = train_loss / n_batches
        tmp_y = torch.cat(tmp_y, dim=0)
        tmp_preds = torch.cat(tmp_preds, dim=0)
        # import pdb;pdb.set_trace()
        train_mape = mean_absolute_percentage_error(tmp_y.to("cpu"), tmp_preds.detach().to("cpu"))
        
        # Validation
        model.eval()
        val_loss = 0.0
        n_val_batches = 0
        val_preds = []
        y_vals = []
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
                outputs = model(np.array([]), batch_x)
                val_preds.append(outputs)
                y_vals.append(batch_y)
                # loss = mape_loss(outputs, batch_y)
                # val_loss += loss.item()
                n_val_batches += 1
        val_pred = torch.cat(val_preds, dim=0)
        y_vals = torch.cat(y_vals, dim=0)
        val_loss = mean_absolute_percentage_error(y_vals.to("cpu"), val_pred.to("cpu"))
        print(f"Epoch: {epoch}, train_loss: {avg_train_loss}, train_mape: {train_mape}, val_mape: {val_loss}")
        # if epoch%100==0:
        #     import pdb;pdb.set_trace()
        # avg_val_loss = val_loss / n_val_batches
        
        train_losses.append(avg_train_loss)
        # val_losses.append(avg_val_loss)
        
        # scheduler.step(avg_val_loss)
        
        # Early stopping
        # if avg_val_loss < best_val_loss:
        #     best_val_loss = avg_val_loss
        #     patience_counter = 0
        #     best_model_state = model.state_dict().copy()
        # else:
        #     patience_counter += 1
        
        # if epoch % 5 == 0:
        #     print(f"  Epoch {epoch:4d}: Train RMSE Loss = {avg_train_loss:.6f}, Val MAPE Loss = {avg_val_loss:.6f}")
        
        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch}")
            break
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model, train_losses, val_losses

# ═══════════════════════════════════════════════════════════════════════════
# DATA LOADING AND PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════

print("\n1. LOADING AND PREPROCESSING DATA...")
print("-" * 50)

# Load data
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")
train_df_original = train_df.copy()

print(f"Train shape: {train_df.shape}")
print(f"Test shape: {test_df.shape}")

# Extract test IDs
test_ids = test_df.pop("ID").values
test_feats = test_df.copy()
test_feats_original = test_feats.copy()

# Add physics features
if add_physics_feats:
    print("Adding physics features...")
    train_df = add_phys_feats(train_df.copy())
    test_feats = add_phys_feats(test_feats.copy())

# Define columns
feature_cols = [col for col in train_df.columns if not col.startswith("BlendProperty")]
blend_cols = [col for col in train_df.columns if col.startswith("BlendProperty")]
feature_cols_og = [col for col in train_df_original.columns if not col.startswith("BlendProperty")]

cols_to_drop = ["Component1_Property1","Component2_Property1","Component3_Property1","Component4_Property1","Component5_Property1"]

print(f"Features: {len(feature_cols)}")
print(f"Targets: {len(blend_cols)}")
index_original = 55
# Extract matrices
X = train_df[feature_cols].values.astype(np.float32)
X_org = train_df_original[feature_cols_og].values.astype(np.float32)
X_dropped = train_df[feature_cols_og].drop(cols_to_drop, axis=1).values.astype(np.float32)

y = train_df[blend_cols].values.astype(np.float32)
X_test = test_feats[feature_cols].values.astype(np.float32)
X_test_dropped = test_feats[feature_cols_og].drop(cols_to_drop, axis=1).values.astype(np.float32)
X_test_org = test_feats_original[feature_cols_og].values.astype(np.float32)

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")
print(f"X_test shape: {X_test.shape}")

n_train, n_features = X.shape
n_targets = y.shape[1]

# ═══════════════════════════════════════════════════════════════════════════
# CROSS-VALIDATION TRAINING
# ═══════════════════════════════════════════════════════════════════════════

print(f"\n2. TRAINING FT TRANSFORMER WITH {N_SPLITS}-FOLD CV (2-STAGE)...")
print("-" * 50)

# Initialize arrays for OOF predictions and test predictions
oof_preds = np.zeros_like(y)
test_preds = np.zeros((X_test.shape[0], n_targets))

# Cross-validation
# kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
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

kf = DistributionAwareCV(n_splits=N_SPLITS, test_data=X_test, stratify_col=f'Component{CV_COL}_fraction', random_state=SEED)

fold_results = []

for fold, (train_idx, val_idx) in enumerate(tqdm(kf.split(X, y, train_df), desc="Cross-Validation", total=N_SPLITS)):
# for fold, (train_idx, val_idx) in enumerate(tqdm(kf.split(X), desc="Cross-Validation")):
    print(f"\n🔄 Fold {fold + 1}/{N_SPLITS}")
    
    # Split data
    X_train_fold, X_val_fold = X[train_idx], X[val_idx]
    y_train_fold, y_val_fold = y[train_idx], y[val_idx]

    X_train_og_fold, X_val_og_fold = X_org[train_idx], X_org[val_idx]

    X_train_dropped_fold, X_val_dropped_fold = X_dropped[train_idx], X_dropped[val_idx]
    
    # ========================================
    # STAGE 1: Train models for each target
    # ========================================
    print(f"  📊 Stage 1: Training individual target models...")
    
    # Arrays to store Stage 1 predictions
    stage1_train_preds = np.zeros((X_train_fold.shape[0], n_targets))
    stage1_val_preds = np.zeros((X_val_fold.shape[0], n_targets))
    stage1_test_preds = np.zeros((X_test.shape[0], n_targets))
    
    for target in range(n_targets):
        # if target not in [2,6,7,8]:
        #     continue
        print(f"    Target {target + 1}/{n_targets}")
        
        # Prepare target data
        y_train_fold_target = y_train_fold[:, target].reshape(-1, 1)
        y_val_fold_target = y_val_fold[:, target].reshape(-1, 1)

        
        # X_train_fold_resampled = X_train_fold
        # y_train_fold_target_resampled = y_train_fold_target

        ### RESAMPLINGGGGG
        # resampling_strategy = (1/np.abs(y_train_fold_target)).squeeze().astype(int).tolist()
        # resampling_strategy_logged = []
        # for x in resampling_strategy:
        #     if x==0:
        #         resampling_strategy_logged.append(1)
        #     else:
        #         resampling_strategy_logged.append(max(1,int(np.log(x)/np.log(20))))

        # # Resample data based on the resampling strategy
        # X_train_resampled = []
        # y_train_resampled = []
        
        # for i in range(len(X_train_fold)):
        #     # Add each sample according to its resampling weight
        #     repeats = resampling_strategy_logged[i]
        #     for _ in range(repeats):
        #         X_train_resampled.append(X_train_fold[i])
        #         y_train_resampled.append(y_train_fold_target[i])
        
        # # Convert lists back to numpy arrays
        # X_train_fold_resampled = np.array(X_train_resampled)
        # y_train_fold_target_resampled = np.array(y_train_resampled)

        ### RESAMPLINGGGGG
    
        
        # Stage 1 model training
        is_tuning = target in [2,6,7,8]
        # is_tuning = False
        stage1_model = create_ft_transformer(n_features, 1, is_tuning)


        if target == 4:
            stage1_model.fit(X_train_og_fold, y_train_fold_target)
            # Stage 1 predictions
            stage1_train_preds[:, target] = stage1_model.predict(X_train_og_fold).flatten()
            stage1_val_preds[:, target] = stage1_model.predict(X_val_og_fold).flatten()
            stage1_test_preds[:, target] = stage1_model.predict(X_test_org).flatten()
        elif target in [0,1,3,5,9]:
            stage1_model.fit(X_train_fold, y_train_fold_target)
            # Stage 1 predictions
            stage1_train_preds[:, target] = stage1_model.predict(X_train_fold).flatten()
            stage1_val_preds[:, target] = stage1_model.predict(X_val_fold).flatten()
            stage1_test_preds[:, target] = stage1_model.predict(X_test).flatten()
        # elif target in [2]:
        elif False:
            stage1_model.fit(X_train_dropped_fold, y_train_fold_target)
            # Stage 1 predictions
            stage1_train_preds[:, target] = stage1_model.predict(X_train_dropped_fold).flatten()
            stage1_val_preds[:, target] = stage1_model.predict(X_val_dropped_fold).flatten()
            stage1_test_preds[:, target] = stage1_model.predict(X_test_dropped).flatten()
        else:
            stage1_model.fit(X_train_fold[:,:index_original], y_train_fold_target)
            # Stage 1 predictions
            stage1_train_preds[:, target] = stage1_model.predict(X_train_fold[:,:index_original]).flatten()
            stage1_val_preds[:, target] = stage1_model.predict(X_val_fold[:,:index_original]).flatten()
            stage1_test_preds[:, target] = stage1_model.predict(X_test[:,:index_original]).flatten()

        # if target != 4:
        #     stage1_model.fit(X_train_fold, y_train_fold_target)
        #     # Stage 1 predictions
        #     stage1_train_preds[:, target] = stage1_model.predict(X_train_fold).flatten()
        #     stage1_val_preds[:, target] = stage1_model.predict(X_val_fold).flatten()
        #     stage1_test_preds[:, target] = stage1_model.predict(X_test).flatten()
        # else:
        #     stage1_model.fit(X_train_og_fold, y_train_fold_target)
        #     # Stage 1 predictions
        #     stage1_train_preds[:, target] = stage1_model.predict(X_train_og_fold).flatten()
        #     stage1_val_preds[:, target] = stage1_model.predict(X_val_og_fold).flatten()
        #     stage1_test_preds[:, target] = stage1_model.predict(X_test_org).flatten()
        
        # Calculate Stage 1 validation score
        stage1_val_score = mean_absolute_percentage_error(y_val_fold_target.squeeze(), stage1_val_preds[:, target])
        print(f"      Stage 1 Val MAPE: {stage1_val_score:.6f}")
    
    # ========================================
    # STAGE 2: Train models with Stage 1 predictions as features
    # ========================================
    print(f"  🚀 Stage 2: Training models with Stage 1 predictions...")

    # preds_to_pick = [2,6]

    # stage1_train_preds = stage1_train_preds[:, preds_to_pick]
    # stage1_val_preds = stage1_val_preds[:, preds_to_pick]
    # stage1_test_preds = stage1_test_preds[:, preds_to_pick]
    
    # Create Stage 2 features: original features + Stage 1 predictions
    X_train_stage2 = np.concatenate([X_train_fold, stage1_train_preds], axis=1)
    X_val_stage2 = np.concatenate([X_val_fold, stage1_val_preds], axis=1)
    X_test_stage2 = np.concatenate([X_test, stage1_test_preds], axis=1)

    X_train_stage2_not_extra_cols = np.concatenate([X_train_fold[:,:index_original], stage1_train_preds], axis=1)
    X_val_stage2_not_extra_cols = np.concatenate([X_val_fold[:,:index_original], stage1_val_preds], axis=1)
    X_test_stage2_not_extra_cols = np.concatenate([X_test[:,:index_original], stage1_test_preds], axis=1)

    X_train_stage2_og = np.concatenate([X_train_og_fold, stage1_train_preds], axis=1)
    X_val_stage2_og = np.concatenate([X_val_og_fold, stage1_val_preds], axis=1)
    X_test_stage2_og = np.concatenate([X_test_org, stage1_test_preds], axis=1)

    X_train_stage2_dropped = np.concatenate([X_train_dropped_fold, stage1_train_preds], axis=1)
    X_val_stage2_dropped = np.concatenate([X_val_dropped_fold, stage1_val_preds], axis=1)
    X_test_stage2_dropped = np.concatenate([X_test_dropped, stage1_test_preds], axis=1)

    # X_train_stage2 = np.concatenate([stage1_train_preds], axis=1)
    # X_val_stage2 = np.concatenate([stage1_val_preds], axis=1)
    # X_test_stage2 = np.concatenate([stage1_test_preds], axis=1)
    
    n_features_stage2 = X_train_stage2.shape[1]
    print(f"    Stage 2 features: {n_features} (original) + {n_targets} (Stage 1 preds) = {n_features_stage2}")
    
    # Train Stage 2 models for each target
    for target in range(n_targets):
        # if target not in [2,6,7,8]:
        #     continue
        print(f"    Target {target + 1}/{n_targets}")
        
        # Prepare target data
        y_train_fold_target = y_train_fold[:, target].reshape(-1, 1)
        y_val_fold_target = y_val_fold[:, target].reshape(-1, 1)
        
        # Create Stage 2 features for this target
        if drop_stage1_same_target:
            raise Exception("not coming here")
            # Exclude Stage 1 prediction of current target
            stage1_train_preds_other = np.delete(stage1_train_preds, target, axis=1)
            stage1_val_preds_other = np.delete(stage1_val_preds, target, axis=1)
            stage1_test_preds_other = np.delete(stage1_test_preds, target, axis=1)
            
            X_train_stage2_target = np.concatenate([X_train_fold, stage1_train_preds_other], axis=1)
            X_val_stage2_target = np.concatenate([X_val_fold, stage1_val_preds_other], axis=1)
            X_test_stage2_target = np.concatenate([X_test, stage1_test_preds_other], axis=1)
            
            n_features_stage2_target = X_train_stage2_target.shape[1]
            print(f"      Stage 2 features: {n_features} (original) + {n_targets-1} (other Stage 1 preds) = {n_features_stage2_target}")
        else:
            n_features_stage2_target = n_features_stage2

            # Include all Stage 1 predictions
            if target==4:
                X_train_stage2_target = X_train_stage2_og
                X_val_stage2_target = X_val_stage2_og
                X_test_stage2_target = X_test_stage2_og
            elif target in [0,1,3,5,9]:
                X_train_stage2_target = X_train_stage2
                X_val_stage2_target = X_val_stage2
                X_test_stage2_target = X_test_stage2
            # elif target in [2]:
            elif False:
                X_train_stage2_target = X_train_stage2_dropped
                X_val_stage2_target = X_val_stage2_dropped
                X_test_stage2_target = X_test_stage2_dropped
            else:
                X_train_stage2_target = X_train_stage2_not_extra_cols
                X_val_stage2_target = X_val_stage2_not_extra_cols
                X_test_stage2_target = X_test_stage2_not_extra_cols


            # if target!=4:
            #     X_train_stage2_target = X_train_stage2
            #     X_val_stage2_target = X_val_stage2
            #     X_test_stage2_target = X_test_stage2
            # else:
            #     X_train_stage2_target = X_train_stage2_og
            #     X_val_stage2_target = X_val_stage2_og
            #     X_test_stage2_target = X_test_stage2_og
            print(f"      Stage 2 features: {n_features} (original) + {n_targets} (all Stage 1 preds) = {n_features_stage2_target}")
        
        # Stage 2 model training
        # is_tuning = target in [2,6,7,8]
        is_tuning = False
        stage2_model = create_ft_transformer(n_features_stage2_target, 1, is_tuning)
        stage2_model.fit(X_train_stage2_target, y_train_fold_target)
        
        # Stage 2 predictions
        stage2_val_preds = stage2_model.predict(X_val_stage2_target).flatten()
        stage2_test_preds = stage2_model.predict(X_test_stage2_target).flatten()
        
        # Store predictions
        oof_preds[val_idx, target] = stage2_val_preds
        test_preds[:, target] += stage2_test_preds / N_SPLITS
        
        # Calculate Stage 2 validation score
        stage2_val_score = mean_absolute_percentage_error(y_val_fold_target.squeeze(), stage2_val_preds)
        print(f"      Stage 2 Val MAPE: {stage2_val_score:.6f}")
    
    # Calculate fold MAPE for all targets
    fold_mape = mean_absolute_percentage_error(y_val_fold.flatten(), oof_preds[val_idx].flatten())
    fold_results.append(fold_mape)
    
    print(f"  Fold {fold + 1} Overall MAPE: {fold_mape:.6f}")
    
    # Clean up memory
    del stage1_train_preds, stage1_val_preds, stage1_test_preds
    del X_train_stage2, X_val_stage2, X_test_stage2

# ═══════════════════════════════════════════════════════════════════════════
# RESULTS AND SUBMISSION
# ═══════════════════════════════════════════════════════════════════════════

print(f"\n3. CROSS-VALIDATION RESULTS...")
print("-" * 50)

# Overall CV performance
cv_mape = mean_absolute_percentage_error(y.flatten(), oof_preds.flatten())
cv_std = np.std(fold_results)

print(f"Overall CV MAPE: {cv_mape:.6f} ± {cv_std:.6f}")
print(f"Fold results: {[f'{x:.6f}' for x in fold_results]}")

# Per-target performance
print(f"\nPer-target CV MAPE:")
for i, col in enumerate(blend_cols):
    target_mape = mean_absolute_percentage_error(y[:, i], oof_preds[:, i])
    print(f"  {col}: {target_mape:.6f}")

# ═══════════════════════════════════════════════════════════════════════════
# SAVE PREDICTIONS
# ═══════════════════════════════════════════════════════════════════════════

print(f"\n4. SAVING PREDICTIONS...")
print("-" * 50)

# Save OOF predictions for analysis
oof_df = pd.DataFrame(oof_preds, columns=blend_cols)
oof_df.to_csv(f'oof_ft_transformer_{CV_COL}.csv', index=False)

# Create submission
submission_df = pd.DataFrame(test_preds, columns=blend_cols)
submission_df['ID'] = test_ids
submission_df = submission_df[['ID'] + blend_cols]  # Reorder columns

# Save raw FT Transformer predictions
submission_df.to_csv(f'submission_ft_transformer_{CV_COL}.csv', index=False)
print(f"✅ Saved FT Transformer predictions to 'submission_ft_transformer_{CV_COL}.csv'")

# Apply post-processing optimization
print("\n5. OPTIMIZING PREDICTIONS...")
print("-" * 50)

try:
    optimized_preds = optimize_predictions_for_mape(oof_preds, y, test_preds)
    
    # Save optimized submission
    optimized_df = pd.DataFrame(optimized_preds, columns=blend_cols)
    optimized_df['ID'] = test_ids
    optimized_df = optimized_df[['ID'] + blend_cols]
    optimized_df.to_csv(f'submission_ft_transformer_optimized_{CV_COL}.csv', index=False)
    
    print(f"✅ Saved optimized predictions to 'submission_ft_transformer_optimized_{CV_COL}.csv'")
    
except Exception as e:
    print(f"⚠️  Optimization failed: {e}")
    print("Using raw FT Transformer predictions for final submission")

# ═══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════════════════════

print(f"\n6. SUMMARY...")
print("="*80)

print(f"🎯 2-Stage FT Transformer Training Complete!")
print(f"📊 Cross-validation MAPE: {cv_mape:.6f} ± {cv_std:.6f}")
print(f"🔧 Model: TabPFN (both stages)")
print(f"⚙️  Stage 1: {n_features} features")
if drop_stage1_same_target:
    print(f"⚙️  Stage 2: {n_features} + {n_targets-1} features (original + other Stage 1 predictions)")
else:
    print(f"⚙️  Stage 2: {n_features} + {n_targets} features (original + all Stage 1 predictions)")
print(f"🔧 Stage 2 config: {'Exclude same target' if drop_stage1_same_target else 'Include all targets'}")
print(f"📁 Files saved:")
print(f"   • oof_ft_transformer.csv (OOF predictions)")
print(f"   • submission_ft_transformer.csv (raw predictions)")
if 'optimized_df' in locals():
    print(f"   • submission_ft_transformer_optimized.csv (optimized)")

print("\n🎉 2-Stage FT Transformer solution complete!")
print("="*80) 