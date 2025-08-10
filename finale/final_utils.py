import numpy as np
from tabpfn import TabPFNRegressor
from tabpfn_extensions.post_hoc_ensembles.sklearn_interface import AutoTabPFNRegressor
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold
import torch
import torch.nn as nn
from tqdm import tqdm
import torch.optim as optim
from sklearn.metrics import mean_absolute_percentage_error
# ───────── CUSTOM MAPE MLP ─────────
class WeightedMSELoss(nn.Module):
    def __init__(self, epsilon=1e-8):
        super(WeightedMSELoss, self).__init__()
        self.epsilon = epsilon
    
    def forward(self, y_pred, y_true):
        # Calculate weights as 1/|y_true|
        weights = 1.0 / (torch.abs(y_true) + self.epsilon)
        # Calculate weights using logarithmic scaling
        # This gives higher weight to smaller values while avoiding extreme weights
        # weights = 1.0 / torch.log(torch.abs(y_true) + torch.exp(torch.tensor(1.0)) + self.epsilon)
        # Weighted MSE: w * (y_true - y_pred)^2
        weighted_mse = torch.mean(weights * (y_true - y_pred) ** 2)
        return weighted_mse
    
class CustomMLP(nn.Module):
    def __init__(self, input_size, hidden_sizes=[256, 256], output_size=10, dropout=0.46):
        super(CustomMLP, self).__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, output_size))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)

def clamp(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply fixed clamping to specific rows in specific columns based on a predefined configuration.
    
    Args:
        df (pd.DataFrame): Input dataframe with predictions
        
    Returns:
        pd.DataFrame: Dataframe with clamped values
    """
    CLAMPING_CONFIG = {
        'BlendProperty1': 0.05,
        'BlendProperty2': 0.02,
        'BlendProperty3': 0.02,
        'BlendProperty4': 0.055,
        'BlendProperty5': 0.025,
        'BlendProperty6': 0,
        'BlendProperty7': 0.09,
        'BlendProperty8': 0.08,
        'BlendProperty9': 0.12,
        'BlendProperty10': 0,
    }
    
    # Create a copy of the dataframe to avoid modifying the original
    df_clamped = df.copy()
    
    # Apply clamping to each column based on the config
    for col, threshold in CLAMPING_CONFIG.items():
        if threshold > 0 and col in df_clamped.columns:
            # Apply clamping - set values with absolute value less than threshold to 0
            df_clamped[col] = np.where(np.abs(df_clamped[col]) < threshold, 0.0, df_clamped[col])
    
    return df_clamped
   

def create_ft_transformer(is_tuning = False):
    """Create FT Transformer model using rtdl if available, otherwise custom implementation"""
    SEED = 42
    n_estimators = 8
    if not is_tuning:
        model = TabPFNRegressor(random_state=SEED, n_estimators=n_estimators)
    else:
    
        model = AutoTabPFNRegressor(
            max_time=300,
            random_state=42,
            ignore_pretraining_limits=True,
        )
    
    return model


def add_phys_feats_ft(df: pd.DataFrame) -> pd.DataFrame:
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
    # whmean = 1.0 / ((F / (P + epsilon)).sum(axis=1) + epsilon)
    # wlse = np.log(np.sum(F * np.exp(P), axis=1) + epsilon)
    # wrms = np.sqrt(wssquares)

    df[[f"wmean_prop{i+1}" for i in range(10)]] = wmean
    df[[f"wssquares_prop{i+1}" for i in range(10)]] = wssquares
    df[[f"wvar_prop{i+1}" for i in range(10)]] = wvar

    # Replace original component properties with fraction-weighted scores
    for c in range(1, 6):
        for p in range(1, 11):
            col_name = f"Component{c}_Property{p}"
            df[col_name] = df[f"Component{c}_fraction"] * df[col_name]

    # Add CLR transformation of component fractions
    # fractions = df[frac_cols].values
    # fractions_safe = np.maximum(fractions, epsilon)
    # geom_mean = np.exp(np.mean(np.log(fractions_safe), axis=1, keepdims=True))
    # clr_values = np.log(fractions_safe / geom_mean)
    
    # for i, col in enumerate(frac_cols):
    #     df[f"clr_{col}"] = clr_values[:, i]

    # Add Redlich-Kister features
    # rk_features = add_redlich_kister_features(df)
    # rk_columns = [f"rk_pair{i}_{j}_prop{p}_term{t}" 
    #               for i in range(5) for j in range(i+1,5) 
    #               for p in range(1,11) for t in range(rk_features.shape[1]//100)]
    
    # rk_df = pd.DataFrame(rk_features, columns=rk_columns, index=df.index)
    # df = pd.concat([df, rk_df], axis=1)

    return df


class DistributionAwareCV:
    """
    Cross-validation that creates validation sets more similar to test distribution
    """
    def __init__(self, n_splits=5, stratify_col=None, random_state=42):
        self.n_splits = n_splits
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


def train_custom_mlp(
    X_train,
    y_train,
    X_val,
    y_val,
    use_weights_in_loss=True,
    device='cpu',
    epochs=10000,
    patience=5000,
    verbose=False,
    hidden_sizes=None,
    dropout=None,
    lr=None,
    weight_decay=None,
    epoch_progress_cb=None,
    epoch_progress_every: int = 200,
):
    if hidden_sizes==None:
        hidden_sizes = [64,]
    if dropout==None:
        dropout = 0.1
    if lr==None:
        lr = 0.0002
    if weight_decay==None:
        weight_decay = 1e-5

    # Ensure we're using CPU to avoid segmentation faults
    device = 'cpu'
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        # device = 'cuda'
    
    # Use RobustScaler for better handling of distribution shift
    # scaler = RobustScaler()
    # X_train_scaled = scaler.fit_transform(X_train)
    # X_val_scaled = scaler.transform(X_val)
    
    # # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train)
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.FloatTensor(y_val)




    # # Create model
    # model = CustomMLP(
    #     input_size=X_train.shape[1], 
    #     hidden_sizes=[256], 
    #     output_size=y_train.shape[1],
    #     dropout=0.3679797781109376
    # )
    
    # # Create optimizer, directly use parameters from config
    # optimizer = optim.Adam(
    #     model.parameters(), 
    #     lr=0.0008996091675128807, 
    #     weight_decay=3.088901781108087e-06
    # )


    # Create model
    try:
        output_size = y_train.shape[1]
    except:
        output_size = 1
    model = CustomMLP(
        input_size=X_train.shape[1], 
        output_size=output_size,
        hidden_sizes=hidden_sizes,
        dropout=dropout
    )
    # helpful for difficult t6 even f1t4; 
    # hidden_sizes=[64,32,],
    #     dropout=0.2
    # sometimes [128]

    model.to(device)
    
    # Create optimizer, directly use parameters from config
    optimizer = optim.Adam(
        model.parameters(), 
        lr=lr, 
        weight_decay=weight_decay  # L2 regularization
    )
    # Select loss function based on use_weights_in_loss flag
    if use_weights_in_loss:
        criterion = WeightedMSELoss()
    else:
        criterion = nn.MSELoss()  # Standard MSE loss
        # criterion = MAPELoss()  # Standard MSE loss
        # criterion = WeightedMSELoss()  # Standard MSE loss
    # weighted loss helps target 4 (with 64,32)
    
    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    best_epoch = -1
    
    for epoch in tqdm(range(epochs), desc="Training MLP epochs"):
    # for epoch in range(epochs):
        # Training
        model.train()
        batch_size = 64  # Define batch size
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
            
            train_mape = mean_absolute_percentage_error(y_train_tensor, model(X_train_tensor.to(device)).to("cpu") )
            
            val_pred = torch.cat(val_preds, dim=0)
            if val_pred.shape[1] == 1:
                val_pred = val_pred.squeeze(1)
            val_loss = mean_absolute_percentage_error(y_val_tensor, val_pred.to("cpu"))
            if epoch%50==0 and verbose:
                print(f"Epoch: {epoch} (Best: {best_epoch}), train_loss: {train_loss}, train_mape: {train_mape}, val_mape: {val_loss}")
        # Progress callback every epoch_progress_every epochs and on last epoch
        try:
            if epoch_progress_cb is not None and (epoch % max(1, epoch_progress_every) == (max(1, epoch_progress_every) - 1) or epoch == epochs - 1):
                # Report 1-indexed epoch in progress
                epoch_progress_cb(int(epoch + 1), int(epochs), float(train_loss), float(val_loss))
        except Exception:
            pass
        
        if val_loss < best_val_loss:
            # import pdb;pdb.set_trace()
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