import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_percentage_error
from scipy.optimize import minimize
from sklearn.preprocessing import RobustScaler
from tqdm import tqdm
# Set multiprocessing start method to avoid segmentation faults
import multiprocessing
try:
    multiprocessing.set_start_method('spawn', force=True)
except RuntimeError:
    pass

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

class MAPELoss(nn.Module):
    def __init__(self, epsilon=1e-8):
        super(MAPELoss, self).__init__()
        self.epsilon = epsilon
    
    def forward(self, y_pred, y_true):
        """MAPE loss function for PyTorch"""
        epsilon = self.epsilon
        return torch.mean(torch.abs((y_true - y_pred) / (torch.abs(y_true) + epsilon)))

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



def train_custom_mlp(X_train, y_train, X_val, y_val, use_weights_in_loss=True, device='cpu', epochs=10000, patience=5000, verbose=False, hidden_sizes=None, dropout=None, lr=None, weight_decay=None):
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
    
    # for epoch in tqdm(range(epochs), desc="Training MLP epochs"):
    for epoch in range(epochs):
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

# ───────── CUSTOM XGBOOST OBJECTIVES ─────────
def weighted_mse_objective(y_true, y_pred):
    """
    Custom weighted MSE objective for XGBoost.
    Weights by 1/|y_true| to simulate MAPE-like behavior.
    
    Args:
        y_true: True labels
        y_pred: Predictions
        
    Returns:
        grad: First order gradient
        hess: Second order gradient
    """
    # Add small epsilon to avoid division by zero
    epsilon = 1e-8
    weights = 1.0 / (np.abs(y_true) + epsilon)
    
    # Gradient: d(w * (y_true - y_pred)^2) / d(y_pred) = -2 * w * (y_true - y_pred)
    grad = -2 * weights * (y_true - y_pred)
    
    # Hessian: d^2(w * (y_true - y_pred)^2) / d(y_pred)^2 = 2 * w
    hess = 2 * weights
    
    return grad, hess

def mse_objective(y_true, y_pred):
    """
    Custom standard MSE objective for XGBoost.
    
    Args:
        y_true: True labels
        y_pred: Predictions
        
    Returns:
        grad: First order gradient
        hess: Second order gradient
    """
    # Gradient: d((y_true - y_pred)^2) / d(y_pred) = -2 * (y_true - y_pred)
    grad = -2 * (y_true - y_pred)
    
    # Hessian: d^2((y_true - y_pred)^2) / d(y_pred)^2 = 2
    hess = 2 * np.ones_like(y_true)
    
    return grad, hess

# ───────── POST-PROCESSING OPTIMIZATION ─────────
def optimize_predictions_for_mape(predictions, actuals):
    """Optimize predictions by finding the best scaling factor to minimize MAPE"""
    def objective(scale):
        scaled_preds = predictions * scale[0]
        # Add small epsilon to avoid division by zero
        epsilon = 1e-8
        safe_actuals = np.where(np.abs(actuals) < epsilon, epsilon, actuals)
        mape = np.mean(np.abs((safe_actuals - scaled_preds) / safe_actuals)) * 100
        return mape
    
    # Find optimal scaling factor
    result = minimize(objective, x0=[1.0], method='Nelder-Mead', 
                     options={'xatol': 1e-8, 'fatol': 1e-8})
    return result.x[0]