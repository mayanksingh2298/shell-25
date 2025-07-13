import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_percentage_error
from scipy.optimize import minimize
import xgboost as xgb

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

def train_custom_mlp(X_train, y_train, X_val, y_val, use_weights_in_loss=True, device='cpu', epochs=500, patience=20):
    # Ensure we're using CPU to avoid segmentation faults
    device = 'cpu'
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train_scaled)
    y_train_tensor = torch.FloatTensor(y_train)
    X_val_tensor = torch.FloatTensor(X_val_scaled)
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
    model = CustomMLP(
        input_size=X_train.shape[1], 
        output_size=y_train.shape[1],
    )
    
    # Create optimizer, directly use parameters from config
    optimizer = optim.Adam(
        model.parameters(), 
        lr=0.001867988633725838, 
        weight_decay=7.584569626908949e-05
    )
    # Select loss function based on use_weights_in_loss flag
    if use_weights_in_loss:
        criterion = WeightedMSELoss()
    else:
        criterion = nn.MSELoss()  # Standard MSE loss
    
    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(epochs):
        # Training
        model.train()
        optimizer.zero_grad()
        train_pred = model(X_train_tensor)
        train_loss = criterion(train_pred, y_train_tensor)
        train_loss.backward()
        optimizer.step()
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_tensor)
            val_loss = criterion(val_pred, y_val_tensor)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    model.eval()
    
    return model, scaler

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