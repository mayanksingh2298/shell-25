import numpy as np
import pandas as pd
import optuna
import json
import os
import logging
import datetime
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold
from sklearn.metrics import mean_absolute_percentage_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import warnings
from optuna.integration import CatBoostPruningCallback
from utils import CustomMLP, WeightedMSELoss
# Suppress warnings
warnings.filterwarnings('ignore')

# Constants
SEED = 42
N_FOLDS = 5  # Number of folds for cross-validation
N_TRIALS = 100  # Number of trials for each model optimization
PARAMS_DIR = "params"
LOGS_DIR = "logs"

# Create params and logs directories if they don't exist
os.makedirs(PARAMS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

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

# Setup logging
def setup_logger(model_name, use_weights_in_loss=True):
    """Set up a logger for the specified model."""
    weights_suffix = "_weighted" if use_weights_in_loss else ""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(LOGS_DIR, f"{model_name}{weights_suffix}_{timestamp}.log")
    
    # Configure logger
    logger = logging.getLogger(f"optuna_{model_name}")
    logger.setLevel(logging.DEBUG)
    
    # Clear any existing handlers
    if logger.handlers:
        logger.handlers.clear()
    
    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG)
    
    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Add handlers
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    logger.info(f"Starting optimization for {model_name} with use_weights_in_loss={use_weights_in_loss}")
    return logger

# Load and prepare data
def load_data():
    print("Loading data...")
    train_df = pd.read_csv("train.csv")
    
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
                    # excess_1 = xi * xj * (xi - xj) * (pi - pj)  # A₁ term  
                    # excess_2 = xi * xj * (xi - xj)**2 * (pi - pj)  # A₂ term
                    
                    # rk_features.extend([excess_0, excess_1, excess_2])
                    rk_features.extend([excess_0])

        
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
                    for p in range(1,11) for t in range(1)]
        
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
        # fractions = df[frac_cols].values
        # fractions_safe = np.maximum(fractions, epsilon)
        
        # # Calculate entropy for each row: -Σx ln(x)
        # entropy = -np.sum(fractions_safe * np.log(fractions_safe), axis=1)
        
        # # Add entropy feature to dataframe
        # df["blend_entropy"] = entropy

        rk_df = pd.DataFrame(rk_features, columns=rk_columns, index=df.index)
        df = pd.concat([df, rk_df], axis=1)

        # Add max, min, and range of component fractions
        # These features capture the extremes and spread of component fractions
        df['max_frac'] = df[frac_cols].max(axis=1)
        df['min_frac'] = df[frac_cols].min(axis=1)
        df['range_frac'] = df['max_frac'] - df['min_frac']
    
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
    
    train_df = add_phys_feats(train_df.copy())
    
    # Split features/targets
    feature_cols = train_df.columns[:55]
    blend_cols   = [c for c in train_df.columns if c.startswith("BlendProperty")]
    extra_cols   =   [c for c in train_df.columns
                if c.startswith(("wmean_", "wvar_", "wssquares_", "wlse_", "wrms_", "whmean_", "spread_", "rk_", "clr_", "max_", "min_", "range_", "blend_entropy", "high_comp", "max_frac", "min_frac", "range_frac"))]
    all_cols = list(feature_cols) + extra_cols
    
    X = train_df[all_cols].to_numpy()
    y = train_df[blend_cols].to_numpy()
    
    print(f"Full dataset: X shape={X.shape}, y shape={y.shape}")
    print(f"Will use {N_FOLDS}-fold cross-validation for hyperparameter optimization")
    
    return X, y, train_df

# Save parameters to JSON
def save_params(filename, params, logger=None):
    filepath = os.path.join(PARAMS_DIR, filename)
    with open(filepath, 'w') as f:
        json.dump(params, f, indent=4)
    log_msg = f"Saved parameters to {filepath}"
    if logger:
        logger.info(log_msg)
    else:
        print(log_msg)


        
# Save Optuna study to file
# def save_study(study, model_name, use_weights_in_loss=True, logger=None):
#     """Save Optuna study to file for later analysis."""
#     weights_suffix = "_weighted" if use_weights_in_loss else ""
#     timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
#     study_file = os.path.join(LOGS_DIR, f"{model_name}{weights_suffix}_study_{timestamp}.pkl")
    
#     # Save study
#     optuna.save_study(study=study, file_name=study_file)
    
#     log_msg = f"Saved study to {study_file}"
#     if logger:
#         logger.info(log_msg)
#     else:
#         print(log_msg)
        
# Optuna callback to log trial results
def log_trial_callback(study, trial, logger):
    """Callback to log trial results."""
    logger.info(f"Trial {trial.number} finished with value: {trial.value}")
    logger.info(f"Parameters: {trial.params}")
    
    # Log best trial so far
    if study.best_trial == trial:
        logger.info(f"New best trial! Trial {trial.number} with value: {trial.value}")
    
    return

# XGBoost optimization
def optimize_xgb(X, y, use_weights_in_loss=True):
    # Setup logger
    logger = setup_logger("xgb", use_weights_in_loss)
    logger.info("Optimizing XGBoost...")
    
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 500, 2000, step=100),
            'max_depth': trial.suggest_int('max_depth', 4, 12),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 1.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 1.0, log=True),
            'random_state': SEED,
            'monotone_constraints':"(0,0,0,1,0)",
            'early_stopping_rounds': trial.suggest_int('early_stopping_rounds', 50, 200, step=50),
        }
        
        logger.info(f"Trial {trial.number}: Testing parameters {params}")
        
        # 5-fold cross-validation
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        cv_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold, y_val_fold = y[train_idx], y[val_idx]
            
            # Train and evaluate for each target
            fold_target_scores = []
            for t in range(y.shape[1]):
                # Create model
                model = XGBRegressor(**params)
                
                # Sample weights for weighted MSE if enabled
                if use_weights_in_loss:
                    sample_weights = 1.0 / (np.abs(y_train_fold[:, t]) + 1e-8)
                    sample_weights = sample_weights / sample_weights.mean()
                else:
                    sample_weights = None
                
                # Fit model
                model.fit(
                    X_train_fold, y_train_fold[:, t],
                    sample_weight=sample_weights,
                    eval_set=[(X_val_fold, y_val_fold[:, t])],
                    verbose=False
                )
                
                # Predict and evaluate
                y_pred = model.predict(X_val_fold)
                mape = mean_absolute_percentage_error(y_val_fold[:, t], y_pred)
                fold_target_scores.append(mape)
            
            # Average MAPE across targets for this fold
            fold_avg_mape = np.mean(fold_target_scores)
            cv_scores.append(fold_avg_mape)
            logger.debug(f"Fold {fold+1} average MAPE: {fold_avg_mape:.4f}")
        
        # Return average MAPE across all folds
        avg_cv_mape = np.mean(cv_scores)
        logger.info(f"Trial {trial.number} CV average MAPE: {avg_cv_mape:.4f}")
        return avg_cv_mape
    
    # Create and run study
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=N_TRIALS, callbacks=[lambda study, trial: log_trial_callback(study, trial, logger)])
    
    # Get best parameters
    best_params = study.best_params
    best_params['device'] = 'cpu'  # Add device parameter
    
    logger.info(f"Best XGBoost parameters: {best_params}")
    logger.info(f"Best MAPE: {study.best_value:.4f}")
    
    # Save study for later analysis
    # save_study(study, "xgb", use_weights_in_loss, logger)
    
    return best_params

# LightGBM optimization
def optimize_lgbm(X, y, use_weights_in_loss=True):
    # Setup logger
    logger = setup_logger("lgbm", use_weights_in_loss)
    logger.info("Optimizing LightGBM...")
    
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 500, 3000, step=100),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 31, 255),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 1, 50),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'random_state': SEED,
            'objective': 'regression',
            'metric': 'rmse',
            'feature_pre_filter': False
        }
        
        # 5-fold cross-validation
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        cv_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold, y_val_fold = y[train_idx], y[val_idx]
            
            # Train and evaluate for each target
            fold_target_scores = []
            for t in range(y.shape[1]):
                # Create model
                model = LGBMRegressor(**params)
                
                # Sample weights for weighted MSE if enabled
                if use_weights_in_loss:
                    sample_weights = 1.0 / (np.abs(y_train_fold[:, t]) + 1e-8)
                    sample_weights = sample_weights / sample_weights.mean()
                else:
                    sample_weights = None
                
                # Fit model
                model.fit(
                    X_train_fold, y_train_fold[:, t],
                    sample_weight=sample_weights,
                    eval_set=[(X_val_fold, y_val_fold[:, t])],
                    early_stopping_rounds=50,
                    verbose=False
                )
                
                # Predict and evaluate
                y_pred = model.predict(X_val_fold)
                mape = mean_absolute_percentage_error(y_val_fold[:, t], y_pred)
                fold_target_scores.append(mape)
            
            # Average MAPE across targets for this fold
            fold_avg_mape = np.mean(fold_target_scores)
            cv_scores.append(fold_avg_mape)
        
        # Return average MAPE across all folds
        avg_cv_mape = np.mean(cv_scores)
        logger.info(f"Trial {trial.number} CV average MAPE: {avg_cv_mape:.4f}")
        return avg_cv_mape
    
    # Create and run study
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=N_TRIALS, callbacks=[lambda study, trial: log_trial_callback(study, trial, logger)])
    
    # Get best parameters
    best_params = study.best_params
    best_params['device'] = 'cpu'  # Add device parameter
    
    logger.info(f"Best LightGBM parameters: {best_params}")
    logger.info(f"Best MAPE: {study.best_value:.4f}")
    
    return best_params

# CatBoost optimization
def optimize_catboost(X, y, use_weights_in_loss=True):
    # Setup logger
    logger = setup_logger("catboost", use_weights_in_loss)
    logger.info("Optimizing CatBoost...")
    
    def objective(trial: optuna.Trial):
        params = {
            # 'iterations': trial.suggest_int('iterations', 500, 2000, step=100),
            'iterations': 2000,
            # 'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
            'learning_rate': 0.03169715332510228,
            # 'colsample_bylevel': trial.suggest_float("colsample_bylevel", 0, 1, step=0.1),
            # 'depth': trial.suggest_int('depth', 4, 10),
            'depth': 4,
            # 'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1, 10),
            'l2_leaf_reg': 1.3737612982972793,
            'random_seed': SEED,
            'loss_function': 'RMSE',
            'eval_metric': 'MAPE',
            'task_type': 'CPU',
            'od_type': 'Iter',
            'verbose': False,
            'monotone_constraints': "(0,0,0,1,0)",
            # 'early_stopping_rounds': trial.suggest_int('early_stopping_rounds', 50, 200, step=50),
            'early_stopping_rounds': 150,
            "boosting_type": trial.suggest_categorical("boosting_type", ["Ordered", "Plain"]),
            "bootstrap_type": trial.suggest_categorical(
                "bootstrap_type", ["Bayesian", "Bernoulli", "MVS", "Poisson"]
            ),
        }
        if params["bootstrap_type"] == "Bayesian":
            params["bagging_temperature"] = trial.suggest_float("bagging_temperature", 0, 1)
        elif params["bootstrap_type"] == "Bernoulli" or params["bootstrap_type"] == "Poisson":
            params["subsample"] = trial.suggest_float("subsample", 0.1, 1, log=True)
        
        logger.info(f"Trial {trial.number}: Testing parameters {params}")
        
        # 5-fold cross-validation
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        cv_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold, y_val_fold = y[train_idx], y[val_idx]
            
            # Train and evaluate for each target
            fold_target_scores = []
            for t in range(y.shape[1]):
                # Create model
                model = CatBoostRegressor(**params)
                
                # Sample weights for weighted MSE if enabled
                if use_weights_in_loss:
                    sample_weights = 1.0 / (np.abs(y_train_fold[:, t]) + 1e-8)
                    sample_weights = sample_weights / sample_weights.mean()
                else:
                    sample_weights = None
                
                pruning_callback = CatBoostPruningCallback(trial, "MAPE")
                # Fit model
                model.fit(
                    X_train_fold, y_train_fold[:, t],
                    sample_weight=sample_weights,
                    eval_set=(X_val_fold, y_val_fold[:, t]),
                    verbose=False,
                    # callbacks=[pruning_callback],
                )
                # evoke pruning manually.
                pruning_callback.check_pruned()
                
                # Predict and evaluate
                y_pred = model.predict(X_val_fold)
                mape = mean_absolute_percentage_error(y_val_fold[:, t], y_pred)
                fold_target_scores.append(mape)
            
            # Average MAPE across targets for this fold
            fold_avg_mape = np.mean(fold_target_scores)
            cv_scores.append(fold_avg_mape)
            logger.debug(f"Fold {fold+1} average MAPE: {fold_avg_mape:.4f}")
        
        # Return average MAPE across all folds
        avg_cv_mape = np.mean(cv_scores)
        logger.info(f"Trial {trial.number} CV average MAPE: {avg_cv_mape:.4f}")
        return avg_cv_mape
    
    # Create and run study
    study = optuna.create_study(pruner=optuna.pruners.MedianPruner(n_warmup_steps=10), direction='minimize')
    study = optuna.create_study(direction='minimize')
    
    # Enqueue current best parameters as first trial
    best_known_params = {
        'iterations': 2000,
        'learning_rate': 0.03169715332510228,
        'depth': 4,
        'l2_leaf_reg': 1.3737612982972793,
        'early_stopping_rounds': 150,
        "monotone_constraints": "(0,0,0,1,0)",
    }
    
    logger.info(f"Enqueuing known good parameters as first trial: {best_known_params}")
    study.enqueue_trial(best_known_params)
    
    study.optimize(objective, n_trials=N_TRIALS, callbacks=[lambda study, trial: log_trial_callback(study, trial, logger)])
    
    # Get best parameters
    best_params = study.best_params
    
    logger.info(f"Best CatBoost parameters: {best_params}")
    logger.info(f"Best MAPE: {study.best_value:.4f}")
    
    # Save study for later analysis
    # save_study(study, "catboost", use_weights_in_loss, logger)
    
    return best_params

# Random Forest optimization
def optimize_rf(X, y, use_weights_in_loss=True):
    # Setup logger
    logger = setup_logger("rf", use_weights_in_loss)
    logger.info("Optimizing Random Forest...")
    
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 200, 1000, step=50),
            'max_depth': trial.suggest_int('max_depth', 3, 20),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 5),
            'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', 0.5, 0.8]),
            'random_state': SEED,
        }
        
        logger.info(f"Trial {trial.number}: Testing parameters {params}")
        
        # 5-fold cross-validation
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        cv_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold, y_val_fold = y[train_idx], y[val_idx]
            
            # Train and evaluate for each target
            fold_target_scores = []
            for t in range(y.shape[1]):
                # Create model
                model = RandomForestRegressor(**params)
                
                # Sample weights for weighted MSE if enabled
                if use_weights_in_loss:
                    sample_weights = 1.0 / (np.abs(y_train_fold[:, t]) + 1e-8)
                    sample_weights = sample_weights / sample_weights.mean()
                else:
                    sample_weights = None
                
                # Fit model
                model.fit(X_train_fold, y_train_fold[:, t], sample_weight=sample_weights)
                
                # Predict and evaluate
                y_pred = model.predict(X_val_fold)
                mape = mean_absolute_percentage_error(y_val_fold[:, t], y_pred)
                fold_target_scores.append(mape)
            
            # Average MAPE across targets for this fold
            fold_avg_mape = np.mean(fold_target_scores)
            cv_scores.append(fold_avg_mape)
            logger.debug(f"Fold {fold+1} average MAPE: {fold_avg_mape:.4f}")
        
        # Return average MAPE across all folds
        avg_cv_mape = np.mean(cv_scores)
        logger.info(f"Trial {trial.number} CV average MAPE: {avg_cv_mape:.4f}")
        return avg_cv_mape
    
    # Create and run study
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=N_TRIALS, callbacks=[lambda study, trial: log_trial_callback(study, trial, logger)])
    
    # Get best parameters
    best_params = study.best_params
    
    logger.info(f"Best Random Forest parameters: {best_params}")
    logger.info(f"Best MAPE: {study.best_value:.4f}")
    
    # Save study for later analysis
    # save_study(study, "rf", use_weights_in_loss, logger)
    
    return best_params

# Extra Trees optimization
def optimize_et(X, y, use_weights_in_loss=True):
    # Setup logger
    logger = setup_logger("et", use_weights_in_loss)
    logger.info("Optimizing Extra Trees...")
    
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 200, 1000, step=50),
            'max_depth': trial.suggest_int('max_depth', 3, 20),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 5),
            'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', 0.5, 0.8]),
            'random_state': SEED,
        }
        
        logger.info(f"Trial {trial.number}: Testing parameters {params}")
        
        # 5-fold cross-validation
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        cv_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold, y_val_fold = y[train_idx], y[val_idx]
            
            # Train and evaluate for each target
            fold_target_scores = []
            for t in range(y.shape[1]):
                # Create model
                model = ExtraTreesRegressor(**params)
                
                # Sample weights for weighted MSE if enabled
                if use_weights_in_loss:
                    sample_weights = 1.0 / (np.abs(y_train_fold[:, t]) + 1e-8)
                    sample_weights = sample_weights / sample_weights.mean()
                else:
                    sample_weights = None
                
                # Fit model
                model.fit(X_train_fold, y_train_fold[:, t], sample_weight=sample_weights)
                
                # Predict and evaluate
                y_pred = model.predict(X_val_fold)
                mape = mean_absolute_percentage_error(y_val_fold[:, t], y_pred)
                fold_target_scores.append(mape)
            
            # Average MAPE across targets for this fold
            fold_avg_mape = np.mean(fold_target_scores)
            cv_scores.append(fold_avg_mape)
            logger.debug(f"Fold {fold+1} average MAPE: {fold_avg_mape:.4f}")
        
        # Return average MAPE across all folds
        avg_cv_mape = np.mean(cv_scores)
        logger.info(f"Trial {trial.number} CV average MAPE: {avg_cv_mape:.4f}")
        return avg_cv_mape
    
    # Create and run study
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=N_TRIALS, callbacks=[lambda study, trial: log_trial_callback(study, trial, logger)])
    
    # Get best parameters
    best_params = study.best_params
    
    logger.info(f"Best Extra Trees parameters: {best_params}")
    logger.info(f"Best MAPE: {study.best_value:.4f}")
    
    # Save study for later analysis
    # save_study(study, "et", use_weights_in_loss, logger)
    
    return best_params

# SVR optimization
def optimize_svr(X, y, use_weights_in_loss=True):
    # Setup logger
    logger = setup_logger("svr", use_weights_in_loss)
    logger.info("Optimizing SVR...")
    
    def objective(trial):
        params = {
            'C': trial.suggest_float('C', 0.1, 100.0, log=True),
            'epsilon': trial.suggest_float('epsilon', 0.01, 0.5, log=True),
            'kernel': trial.suggest_categorical('kernel', ['rbf', 'poly']),
            'gamma': trial.suggest_categorical('gamma', ['scale', 'auto']),
        }
        
        logger.info(f"Trial {trial.number}: Testing parameters {params}")
        
        # 5-fold cross-validation
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        cv_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold, y_val_fold = y[train_idx], y[val_idx]
            
            # Scale features (required for SVR)
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train_fold)
            X_val_scaled = scaler.transform(X_val_fold)
            
            # Train and evaluate for each target
            fold_target_scores = []
            for t in range(y.shape[1]):
                # Create model
                model = SVR(**params)
                
                # Sample weights for weighted MSE if enabled
                if use_weights_in_loss:
                    sample_weights = 1.0 / (np.abs(y_train_fold[:, t]) + 1e-8)
                    sample_weights = sample_weights / sample_weights.mean()
                else:
                    sample_weights = None
                
                # Fit model
                model.fit(X_train_scaled, y_train_fold[:, t], sample_weight=sample_weights)
                
                # Predict and evaluate
                y_pred = model.predict(X_val_scaled)
                mape = mean_absolute_percentage_error(y_val_fold[:, t], y_pred)
                fold_target_scores.append(mape)
            
            # Average MAPE across targets for this fold
            fold_avg_mape = np.mean(fold_target_scores)
            cv_scores.append(fold_avg_mape)
            logger.debug(f"Fold {fold+1} average MAPE: {fold_avg_mape:.4f}")
        
        # Return average MAPE across all folds
        avg_cv_mape = np.mean(cv_scores)
        logger.info(f"Trial {trial.number} CV average MAPE: {avg_cv_mape:.4f}")
        return avg_cv_mape
    
    # Create and run study
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=N_TRIALS, callbacks=[lambda study, trial: log_trial_callback(study, trial, logger)])
    
    # Get best parameters
    best_params = study.best_params
    
    logger.info(f"Best SVR parameters: {best_params}")
    logger.info(f"Best MAPE: {study.best_value:.4f}")
    
    # Save study for later analysis
    # save_study(study, "svr", use_weights_in_loss, logger)
    
    return best_params


# Custom MLP model for PyTorch
class MLPModel(nn.Module):
    def __init__(self, input_dim, hidden_layers, hidden_dim, output_dim, dropout_rate=0.0):
        super(MLPModel, self).__init__()
        
        # Input layer
        layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        
        # Add dropout if specified
        if dropout_rate > 0:
            layers.append(nn.Dropout(dropout_rate))
        
        # Hidden layers
        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
        
        # Output layer
        layers.append(nn.Linear(hidden_dim, output_dim))
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.model(x)


# Custom weighted MSE loss function
class WeightedMSELoss(nn.Module):
    def __init__(self, epsilon=1e-8):
        super(WeightedMSELoss, self).__init__()
        self.epsilon = epsilon
        
    def forward(self, pred, target):
        # Calculate weights: 1/|y_true| (with epsilon to avoid division by zero)
        weights = 1.0 / (torch.abs(target) + self.epsilon)
        # Normalize weights to have mean=1
        weights = weights / torch.mean(weights)
        # Weighted MSE
        return torch.mean(weights * torch.pow(pred - target, 2))


# MLP optimization
def optimize_mlp(X, y, use_weights_in_loss=True):
    # Setup logger
    logger = setup_logger("mlp", use_weights_in_loss)
    logger.info("Optimizing MLP...")
    
    # Set PyTorch to use single thread to avoid segmentation faults
    torch.set_num_threads(1)
    
    def objective(trial: optuna.Trial):
        # Hyperparameters to optimize
        hidden_layers = trial.suggest_int('hidden_layers', 1, 3)
        hidden_dim = trial.suggest_int('hidden_dim', 64, 256, step=32)
        dropout_rate = trial.suggest_float('dropout_rate', 0.0, 0.5)
        learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
        batch_size = trial.suggest_categorical('batch_size', [32, 64, 128])
        weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)
        
        params = {
            'hidden_layers': hidden_layers,
            'hidden_dim': hidden_dim,
            'dropout_rate': dropout_rate,
            'learning_rate': learning_rate,
            'batch_size': batch_size,
            'weight_decay': weight_decay,
        }
        
        logger.info(f"Trial {trial.number}: Testing parameters {params}")
        
        # 5-fold cross-validation
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        cv_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold, y_val_fold = y[train_idx], y[val_idx]
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train_fold)
            X_val_scaled = scaler.transform(X_val_fold)
            
            # Convert to PyTorch tensors
            X_train_tensor = torch.FloatTensor(X_train_scaled)
            y_train_tensor = torch.FloatTensor(y_train_fold)
            X_val_tensor = torch.FloatTensor(X_val_scaled)
            y_val_tensor = torch.FloatTensor(y_val_fold)
            
            # Create datasets and dataloaders
            train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
            val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=batch_size)
            
            # Create model
            input_dim = X.shape[1]
            output_dim = y.shape[1]
            model = MLPModel(input_dim, hidden_layers, hidden_dim, output_dim, dropout_rate)
            
            # Select loss function
            if use_weights_in_loss:
                criterion = WeightedMSELoss()
            else:
                criterion = nn.MSELoss()
            
            # Use Adam optimizer
            optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
            
            # Early stopping parameters
            patience = 10
            best_val_loss = float('inf')
            counter = 0
            
            # Training loop
            n_epochs = 50  # Reduced for CV
            for epoch in range(n_epochs):
                # Training
                model.train()
                for X_batch, y_batch in train_loader:
                    optimizer.zero_grad()
                    outputs = model(X_batch)
                    loss = criterion(outputs, y_batch)
                    loss.backward()
                    optimizer.step()
                
                # Validation
                model.eval()
                val_losses = []
                with torch.no_grad():
                    for X_batch, y_batch in val_loader:
                        outputs = model(X_batch)
                        val_loss = criterion(outputs, y_batch).item()
                        val_losses.append(val_loss)
                
                avg_val_loss = np.mean(val_losses)
                
                # Early stopping
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    counter = 0
                else:
                    counter += 1
                    if counter >= patience:
                        break
            
            # Final evaluation - MAPE on validation set for this fold
            model.eval()
            with torch.no_grad():
                y_pred = model(X_val_tensor).numpy()
                fold_mape = mean_absolute_percentage_error(y_val_fold, y_pred)
            
            cv_scores.append(fold_mape)
            logger.debug(f"Fold {fold+1} MAPE: {fold_mape:.4f}")
        
        # Return average MAPE across all folds
        avg_cv_mape = np.mean(cv_scores)
        logger.info(f"Trial {trial.number} CV average MAPE: {avg_cv_mape:.4f}")
        return avg_cv_mape
    
    # Create and run study
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=N_TRIALS, callbacks=[lambda study, trial: log_trial_callback(study, trial, logger)])
    
    # Get best parameters
    best_params = study.best_params
    
    logger.info(f"Best MLP parameters: {best_params}")
    logger.info(f"Best MAPE: {study.best_value:.4f}")
    
    # Save study for later analysis
    # save_study(study, "mlp", use_weights_in_loss, logger)
    
    return best_params

# ───────── MLP PER TARGET OPTIMIZATION ─────────
def optimize_mlp_per_target(X, y, target_idx, train_df):
    """
    Optimize MLP hyperparameters for a specific target.
    
    Args:
        X: Feature matrix
        y: Target matrix (all targets)
        target_idx: Target index (0-indexed)
    """
    # Setup logger
    logger = setup_logger(f"mlp_target_{target_idx}", True)  # Will be overridden by trial parameter
    logger.info(f"Optimizing MLP for target {target_idx}...")
    
    # Extract the specific target
    y_target = y[:, target_idx]
    logger.info(f"Target {target_idx} shape: {y_target.shape}")
    
    # Set PyTorch to use single thread to avoid segmentation faults
    torch.set_num_threads(1)
    
    def objective(trial: optuna.Trial):
        # Hyperparameters to optimize based on user requirements
        hidden_sizes_choice = trial.suggest_categorical('hidden_sizes', [
            [128], 
            [64], 
            [64, 32]
        ])

        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(42)
            device = 'cuda'
        
        dropout = trial.suggest_categorical('dropout', [0.1, 0.2])
        
        lr = trial.suggest_categorical('lr', [0.0002, 0.0001, 0.0004])
        
        # Make use_weights_in_loss a study parameter
        use_weights_in_loss = trial.suggest_categorical('use_weights_in_loss', [True, False])
        
        weight_decay = trial.suggest_categorical('weight_decay', [1e-5, 1e-4])
        
        params = {
            'hidden_sizes': hidden_sizes_choice,
            'dropout': dropout,
            'lr': lr,
            'use_weights_in_loss': use_weights_in_loss,
            'weight_decay': weight_decay,
        }
        
        logger.info(f"Trial {trial.number}: Testing parameters {params}")
        
        # Use distribution-aware cross-validation
        cv = DistributionAwareCV(n_splits=N_FOLDS, random_state=SEED)
        cv_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(cv.split(X, y, train_df)):
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold, y_val_fold = y_target[train_idx], y_target[val_idx]
            
            # Convert to PyTorch tensors
            X_train_tensor = torch.FloatTensor(X_train_fold)
            y_train_tensor = torch.FloatTensor(y_train_fold)
            X_val_tensor = torch.FloatTensor(X_val_fold)
            y_val_tensor = torch.FloatTensor(y_val_fold)
            
            # Create model with trial parameters
            try:
                output_size = 1  # Single target
            except:
                output_size = 1
                
            model = CustomMLP(
                input_size=X.shape[1], 
                output_size=output_size,
                hidden_sizes=hidden_sizes_choice,
                dropout=dropout
            )
            
            # Create optimizer with trial parameters
            optimizer = optim.Adam(
                model.parameters(), 
                lr=lr, 
                weight_decay=weight_decay
            )
            
            # Select loss function based on trial parameter
            if use_weights_in_loss:
                criterion = WeightedMSELoss()
            else:
                criterion = nn.MSELoss()
            
            # Training loop with early stopping
            best_val_loss = float('inf')
            patience_counter = 0
            best_model_state = None
            patience = 5000  # Reduced for CV
            epochs = 10000   # Reduced for CV
            
            for epoch in range(epochs):
                # Training
                model.train()
                batch_size = 64
                n_samples = X_train_tensor.shape[0]
                indices = torch.randperm(n_samples)
                total_train_loss = 0
                
                total_batches = 0
                for start_idx in range(0, n_samples, batch_size):
                    end_idx = min(start_idx + batch_size, n_samples)
                    batch_indices = indices[start_idx:end_idx]
                    
                    X_batch = X_train_tensor[batch_indices]
                    y_batch = y_train_tensor[batch_indices]
                    
                    optimizer.zero_grad()
                    batch_pred = model(X_batch)
                    # If y_batch is one-dimensional, add another dimension
                    if len(y_batch.shape) == 1:
                        y_batch = y_batch.unsqueeze(1)
                    batch_loss = criterion(batch_pred, y_batch)
                    batch_loss.backward()
                    optimizer.step()
                    
                    total_train_loss += batch_loss.item() * len(batch_indices)
                    total_batches+=1
                
                # Validation
                model.eval()
                with torch.no_grad():
                    # Process validation in batches
                    n_val_samples = X_val_tensor.shape[0]
                    val_preds = []
                    
                    for start_idx in range(0, n_val_samples, batch_size):
                        end_idx = min(start_idx + batch_size, n_val_samples)
                        val_batch = X_val_tensor[start_idx:end_idx]
                        batch_pred = model(val_batch)
                        val_preds.append(batch_pred)
                    
                    val_pred = torch.cat(val_preds, dim=0)
                    if val_pred.shape[1] == 1:
                        val_pred = val_pred.squeeze(1)
                    val_loss = mean_absolute_percentage_error(y_val_tensor, val_pred)
                    
                    # if epoch%50==0:
                    #     print(f"Epoch {epoch} Fold {fold+1} TRAIN MAPE: {total_train_loss/total_batches:.4f} VAL MAPE: {val_loss:.4f} BEST VAL LOSS: {best_val_loss:.4f}")
                
                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        break
            
            # Load best model and get final predictions
            if best_model_state is not None:
                model.load_state_dict(best_model_state)
            model.eval()
            
            with torch.no_grad():
                y_pred = model(X_val_tensor).squeeze(1).numpy()
                fold_mape = mean_absolute_percentage_error(y_val_fold, y_pred)
            
            cv_scores.append(fold_mape)
            logger.debug(f"Fold {fold+1} MAPE: {fold_mape:.4f}")
        
        # Return average MAPE across all folds
        avg_cv_mape = np.mean(cv_scores)
        logger.info(f"Trial {trial.number} CV average MAPE: {avg_cv_mape:.4f}")
        return avg_cv_mape
    
    # Create study
    study = optuna.create_study(direction='minimize')
    
    # Seed initial values from utils.py current parameters
    initial_params = {
        'hidden_sizes': [64],
        'dropout': 0.1,
        'lr': 0.0002,
        'use_weights_in_loss': False,  # Current default in utils.py
        'weight_decay': 1e-5
    }
    
    # Enqueue the initial trial with current parameters
    study.enqueue_trial(initial_params)
    logger.info(f"Enqueued initial trial with current parameters: {initial_params}")
    
    # Run optimization
    study.optimize(objective, n_trials=N_TRIALS, callbacks=[lambda study, trial: log_trial_callback(study, trial, logger)])
    
    # Get best parameters
    best_params = study.best_params
    
    logger.info(f"Best MLP parameters for target {target_idx}: {best_params}")
    logger.info(f"Best MAPE for target {target_idx}: {study.best_value:.4f}")
    
    return best_params

# Main function to run all optimizations
def run_optimization(use_weights_in_loss=True):
    # Setup main logger
    main_logger = setup_logger("main", use_weights_in_loss)
    main_logger.info(f"Starting hyperparameter optimization with use_weights_in_loss={use_weights_in_loss}")
    
    # Load data for cross-validation
    X, y, train_df = load_data()
    X = X[:,:55]
    main_logger.info(f"Data loaded: X shape={X.shape}, y shape={y.shape}")
    
    # Optimize each model
    models_to_optimize = {
        'xgb': optimize_xgb,
        # 'lgbm': optimize_lgbm,
        'catboost': optimize_catboost,
        'rf': optimize_rf,
        'et': optimize_et,
        'svr': optimize_svr,
        'mlp': optimize_mlp,
        'mlp_per_target': 'mlp_per_target'  # Special case for per-target optimization
    }
    
    # Ask which models to optimize
    main_logger.info("Available models to optimize: " + ", ".join(models_to_optimize.keys()))
    print("\nAvailable models to optimize:")
    for i, model_name in enumerate(models_to_optimize.keys(), 1):
        print(f"{i}. {model_name}")
    
    model_choices = input("\nEnter model numbers to optimize (comma-separated, or 'all'): ")
    
    if model_choices.lower() == 'all':
        selected_models = list(models_to_optimize.keys())
    else:
        selected_indices = [int(idx.strip()) - 1 for idx in model_choices.split(',')]
        selected_models = [list(models_to_optimize.keys())[idx] for idx in selected_indices]
    
    main_logger.info(f"Selected models for optimization: {selected_models}")
    
    # Run optimization for selected models
    for model_name in selected_models:
        if model_name == 'mlp_per_target':
            # Special handling for MLP per target optimization
            main_logger.info("Starting MLP per-target optimization...")
            
            # Ask for target index
            print(f"\nAvailable targets: 0-{y.shape[1]-1}")
            target_idx = int(input("Enter target index (0-indexed): "))
            
            if target_idx < 0 or target_idx >= y.shape[1]:
                main_logger.error(f"Invalid target index: {target_idx}. Must be between 0 and {y.shape[1]-1}")
                continue
            
            main_logger.info(f"Starting {N_FOLDS}-fold CV optimization for MLP target {target_idx}")
            best_params = optimize_mlp_per_target(X, y, target_idx, train_df)
            
            # Save parameters
            weights_suffix = ""
            save_params(f"mlp_target_{target_idx}{weights_suffix}_params.json", best_params, main_logger)
            main_logger.info(f"Completed optimization for MLP target {target_idx}")
        else:
            main_logger.info(f"Starting {N_FOLDS}-fold CV optimization for {model_name}")
            optimize_func = models_to_optimize[model_name]
            best_params = optimize_func(X, y, use_weights_in_loss)
            
            # Save parameters
            weights_suffix = "_weighted" if use_weights_in_loss else ""
            save_params(f"{model_name}{weights_suffix}_params.json", best_params, main_logger)
            main_logger.info(f"Completed optimization for {model_name}")
    
    main_logger.info("All optimizations completed!")
    print("\nOptimization completed!")

if __name__ == "__main__":
    # Run optimization (loss function choice is now part of the optimization)
    run_optimization(use_weights_in_loss=True)  # This will be overridden for mlp_per_target 