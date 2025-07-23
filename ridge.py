import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_percentage_error
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')
from catboost import CatBoostRegressor

# ═══════════════════════════════════════════════════════════════════════════
# RIDGE ENSEMBLE CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

# Ridge regression alpha parameter
use_ridge = False
MLP_COLS_TO_COPY = [0,5]
# MLP_COLS_TO_COPY = []
RIDGE_ALPHA = 0
# 0.01 96.03
# 1 96.01
# 10 95.83pyt
# 100 95.44

# 93.97043


# using 15 now


# Available model predictions
# AVAILABLE_MODELS = ['xgb', 'lgb', 'cat', 'mlp', 'mlp_ind', 'pfn']
# AVAILABLE_MODELS = ['cat', 'mlp', 'mlp_ind', 'pfn']
# AVAILABLE_MODELS = ['mlp', 'mlp_ind', 'pfn']
# AVAILABLE_MODELS = ['mlp_ind', 'pfn','autogluon']
# AVAILABLE_MODELS = ['pfn','autogluon']
# AVAILABLE_MODELS = ['pfn_1','pfn_3','pfn_5',] # 96.28133
# AVAILABLE_MODELS = ['pfn_5','mlp_ind',] # 96.28133
# AVAILABLE_MODELS = ['pfn_1','pfn_3','pfn_5','mlp_ind',] # 96.28133
# AVAILABLE_MODELS = ['pfn_5','mlp_ind',] # 96.28133
# AVAILABLE_MODELS = ['pfn_5','mlp_ind',] # 96.28133
# AVAILABLE_MODELS = ['pfn_5','mlp_ind',] # 96.28133
AVAILABLE_MODELS = ['pfn_5','mlp_ind',] # 96.28133
# Blend property columns
BLEND_COLS = [f"BlendProperty{i}" for i in range(1, 11)]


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
    

print("="*80)
print("RIDGE REGRESSION ENSEMBLE")
print("="*80)
print(f"Ridge alpha: {RIDGE_ALPHA}")
print(f"Available models: {AVAILABLE_MODELS}")

# ═══════════════════════════════════════════════════════════════════════════
# LOAD TRAINING DATA FOR TRUE TARGETS
# ═══════════════════════════════════════════════════════════════════════════

print("\n1. LOADING TRAINING DATA...")
print("-" * 50)

# Load training data to get true targets for Ridge training
train_df = pd.read_csv("train.csv")
y_true = train_df[BLEND_COLS].to_numpy()
n_train, n_targets = y_true.shape

print(f"Training data shape: {train_df.shape}")
print(f"True targets shape: {y_true.shape}")
print(f"Number of targets: {n_targets}")

# ═══════════════════════════════════════════════════════════════════════════
# LOAD OOF AND TEST PREDICTIONS
# ═══════════════════════════════════════════════════════════════════════════

print("\n2. LOADING OOF AND TEST PREDICTIONS...")
print("-" * 50)

# Check which model files actually exist
oof_dir = Path("subs/oof")
test_dir = Path("subs/test")

existing_models = []
oof_predictions = {}
test_predictions = {}
test_ids = None

for model in AVAILABLE_MODELS:
    oof_file = oof_dir / f"{model}.csv"
    test_file = test_dir / f"{model}.csv"
    
    if oof_file.exists() and test_file.exists():
        print(f"Loading {model} predictions...")
        
        # Load OOF predictions
        oof_df = pd.read_csv(oof_file)
        oof_predictions[model] = oof_df[BLEND_COLS].to_numpy()
        
        # Load test predictions  
        test_df = pd.read_csv(test_file)
        test_predictions[model] = test_df[BLEND_COLS].to_numpy()
        
        # Extract test IDs (assuming all models have same test IDs)
        if test_ids is None:
            test_ids = test_df['ID'].values
        
        existing_models.append(model)
        
        # Validate shapes
        assert oof_predictions[model].shape == (n_train, n_targets), f"OOF shape mismatch for {model}"
        assert test_predictions[model].shape[1] == n_targets, f"Test shape mismatch for {model}"
        
        print(f"  OOF shape: {oof_predictions[model].shape}")
        print(f"  Test shape: {test_predictions[model].shape}")
    else:
        print(f"⚠️  Missing files for {model} - skipping")

print(f"\nSuccessfully loaded {len(existing_models)} models: {existing_models}")
n_test = len(test_ids)
print(f"Test samples: {n_test}")

if len(existing_models) == 0:
    raise ValueError("No model predictions found! Check subs/oof/ and subs/test/ directories.")

# ═══════════════════════════════════════════════════════════════════════════
# CALCULATE INDIVIDUAL MODEL PERFORMANCE
# ═══════════════════════════════════════════════════════════════════════════

print("\n3. INDIVIDUAL MODEL PERFORMANCE...")
print("-" * 50)

model_scores = {}
for model in existing_models:
    oof_pred = oof_predictions[model]
    mape = mean_absolute_percentage_error(y_true, oof_pred)
    model_scores[model] = mape
    print(f"{model:>8}: {mape:.6f} MAPE")

# Sort models by performance
best_model = min(model_scores, key=model_scores.get)
worst_model = max(model_scores, key=model_scores.get)
print(f"\nBest single model:  {best_model} ({model_scores[best_model]:.6f})")
print(f"Worst single model: {worst_model} ({model_scores[worst_model]:.6f})")

# ═══════════════════════════════════════════════════════════════════════════
# RIDGE ENSEMBLE TRAINING
# ═══════════════════════════════════════════════════════════════════════════

if use_ridge:
    print("\n4. TRAINING RIDGE ENSEMBLE...")
    print("-" * 50)

    # Initialize final predictions
    final_pred = np.zeros((n_test, n_targets))
    oof_ensemble = np.zeros((n_train, n_targets))
    ridge_models = {}

    # Train Ridge regression for each target
    for t in range(n_targets):
        print(f"Training Ridge for BlendProperty{t+1}...")
        
        # Stack OOF predictions from all models for this target
        features_train = []
        features_test = []
        
        for model in existing_models:
            features_train.append(oof_predictions[model][:, t])
            features_test.append(test_predictions[model][:, t])
        
        # Create meta-features
        meta_train = np.column_stack(features_train)  # Shape: (n_train, n_models)
        meta_test = np.column_stack(features_test)    # Shape: (n_test, n_models)
        
        print(f"  Meta-train shape: {meta_train.shape}")
        print(f"  Meta-test shape: {meta_test.shape}")
        
        # Train Ridge regression
        ridge_model = Ridge(alpha=RIDGE_ALPHA)
        ridge_model.fit(meta_train, y_true[:, t], sample_weight=1/np.abs(y_true[:, t]))
        
        # Store model for analysis
        ridge_models[f"BlendProperty{t+1}"] = ridge_model
        
        # Make predictions
        final_pred[:, t] = ridge_model.predict(meta_test)
        oof_ensemble[:, t] = ridge_model.predict(meta_train)
        
        # Show Ridge coefficients (model weights)
        coeffs = ridge_model.coef_
        print(f"  Ridge coefficients: {dict(zip(existing_models, coeffs))}")
        print(f"  Intercept: {ridge_model.intercept_:.6f}")
        
        # OOF performance for this target
        target_mape = mean_absolute_percentage_error(y_true[:, t], oof_ensemble[:, t])
        print(f"  Ensemble OOF MAPE: {target_mape:.6f}")
else:
    print("\n4. TRAINING CatBoost META-ENSEMBLE...")
    print("-" * 50)

    final_pred   = np.zeros((n_test,   n_targets))
    oof_ensemble = np.zeros((n_train, n_targets))
    lgb_models   = {}

    for t in range(n_targets):
        print(f"Training LGBM for BlendProperty{t+1}…")

        meta_train = np.column_stack([oof_predictions[m][:, t]  for m in existing_models])
        meta_test  = np.column_stack([test_predictions[m][:, t] for m in existing_models])

        # Tiny, fast model – tweak leaves/estimators if you like
        lgb_meta = CatBoostRegressor(
            depth=7,
            iterations=20000,
            # early_stopping_rounds=5000,
            # objective="regression",      # we’ll still score with MAPE outside
            eval_metric=MAPEMetric(),
            verbose=False,
            # loss_function="RMSE",
            # n_estimators=400, 
            # learning_rate=0.05,
            # num_leaves=16,
            # subsample=0.8,
            # colsample_bytree=0.9,
            # random_state=42
        )

        # sample_weight = 1/|y| (same idea you used for Ridge, optional)
        lgb_meta.fit(meta_train, y_true[:, t],
                    sample_weight=1/np.abs(y_true[:, t]),
                    eval_set=[(meta_train, y_true[:, t])],use_best_model=True
                    #  eval_metric=MAPEMetric(),
                    )

        lgb_models[f"BlendProperty{t+1}"] = lgb_meta
        oof_ensemble[:, t] = lgb_meta.predict(meta_train)
        final_pred[:, t]   = lgb_meta.predict(meta_test)

        print(f"  best_iter: {lgb_meta.best_iteration_}")

            # OOF performance for this target
        target_mape = mean_absolute_percentage_error(y_true[:, t], oof_ensemble[:, t])
        print(f"  Ensemble OOF MAPE: {target_mape:.6f}")

# ═══════════════════════════════════════════════════════════════════════════
# ENSEMBLE PERFORMANCE ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

print("\n5. ENSEMBLE PERFORMANCE ANALYSIS...")
print("-" * 50)

# Overall ensemble performance
ensemble_mape = mean_absolute_percentage_error(y_true, oof_ensemble)
print(f"Overall Ensemble MAPE: {ensemble_mape:.6f}")

# Compare with best single model
best_single_mape = model_scores[best_model]
improvement = (best_single_mape - ensemble_mape) / best_single_mape * 100

print(f"Best single model MAPE: {best_single_mape:.6f}")
print(f"Ensemble improvement: {improvement:+.2f}%")

if improvement > 0:
    print("✅ Ensemble outperforms best single model!")
else:
    print("⚠️  Ensemble underperforms best single model")

# Per-target comparison
print(f"\nPer-target performance comparison:")
print(f"{'Target':<15} {'Best Single':<12} {'Ensemble':<12} {'Improvement':<12}")
print("-" * 55)

for t in range(n_targets):
    target_name = f"BlendProperty{t+1}"
    
    # Find best single model for this target
    target_scores = {}
    for model in existing_models:
        target_mape = mean_absolute_percentage_error(y_true[:, t], oof_predictions[model][:, t])
        target_scores[model] = target_mape
    
    best_single_target = min(target_scores.values())
    ensemble_target = mean_absolute_percentage_error(y_true[:, t], oof_ensemble[:, t])
    target_improvement = (best_single_target - ensemble_target) / best_single_target * 100
    
    print(f"{target_name:<15} {best_single_target:<12.6f} {ensemble_target:<12.6f} {target_improvement:+<12.2f}%")

# Model weight analysis
if use_ridge:
    print(f"\nModel weight analysis across all targets:")
    model_weights = np.zeros((n_targets, len(existing_models)))
    for t in range(n_targets):
        model_weights[t, :] = ridge_models[f"BlendProperty{t+1}"].coef_

    avg_weights = model_weights.mean(axis=0)
    weight_df = pd.DataFrame({
        'Model': existing_models,
        'Average_Weight': avg_weights,
        'Abs_Average_Weight': np.abs(avg_weights)
    }).sort_values('Abs_Average_Weight', ascending=False)

    print(weight_df.to_string(index=False))


####### #
# COPYING MLP SPECIFICS
#######
# Copy specific columns from mlp_ind predictions to final_pred
# test_file = test_dir / f"mlp_ind.csv"
# test_df = pd.read_csv(test_file)

# print("\n5. COPYING SPECIFIC COLUMNS FROM MLP_IND...")
# print("-" * 50)

# Get the indices of the columns to copy (0-indexed in the code, but 1-indexed in the column names)
cols_to_copy = MLP_COLS_TO_COPY

# Copy the specified columns from mlp_ind predictions to final_pred
for col_idx in cols_to_copy:
    target_name = f"BlendProperty{col_idx+1}"
    print(f"Copying {target_name} directly from mlp_ind predictions")
    final_pred[:, col_idx] = test_df[target_name].values

print(f"✅ Copied columns {[f'BlendProperty{i+1}' for i in cols_to_copy]} from mlp_ind predictions")


# ═══════════════════════════════════════════════════════════════════════════
# SAVE ENSEMBLE SUBMISSION
# ═══════════════════════════════════════════════════════════════════════════

print("\n6. SAVING ENSEMBLE SUBMISSION...")
print("-" * 50)

# Create submission dataframe
submission_df = pd.DataFrame(final_pred, columns=BLEND_COLS)
submission_df['ID'] = test_ids

# Reorder columns to have ID first
cols = ['ID'] + BLEND_COLS
submission_df = submission_df[cols]

# Save submission
submission_file = "submission.csv"
submission_df.to_csv(submission_file, index=False)

print(f"✅ Saved ensemble submission to '{submission_file}'")
print(f"Submission shape: {submission_df.shape}")
print(f"Columns: {list(submission_df.columns)}")

# Display sample predictions
print(f"\nSample predictions:")
print(submission_df.head())

# Save detailed results
# results_df = pd.DataFrame({
#     'Model': existing_models + ['Ensemble'],
#     'OOF_MAPE': [model_scores[model] for model in existing_models] + [ensemble_mape],
#     'Rank': list(range(1, len(existing_models) + 1)) + [0]  # 0 for ensemble
# })
# results_df = results_df.sort_values('OOF_MAPE').reset_index(drop=True)
# results_df['Rank'] = range(1, len(results_df) + 1)

# results_file = "ridge_ensemble_results.csv"
# results_df.to_csv(results_file, index=False)
# print(f"✅ Saved detailed results to '{results_file}'")

# ═══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════════════════════

print("\n7. ENSEMBLE SUMMARY...")
print("="*80)

print(f"🔄 Models ensembled: {len(existing_models)}")
print(f"🎯 Ridge alpha: {RIDGE_ALPHA}")
print(f"📊 Ensemble MAPE: {ensemble_mape:.6f}")
print(f"🏆 Best single MAPE: {best_single_mape:.6f}")
print(f"📈 Improvement: {improvement:+.2f}%")
print(f"💾 Submission saved: {submission_file}")

if use_ridge:
    print(f"\n🔝 Top 3 most important models (by average absolute weight):")
    for i, row in weight_df.head(3).iterrows():
        print(f"   {i+1}. {row['Model']}: {row['Abs_Average_Weight']:.4f}")

if improvement > 1:
    print(f"\n🎉 Excellent! Ensemble provides {improvement:.1f}% improvement!")
elif improvement > 0:
    print(f"\n✅ Good! Ensemble provides {improvement:.1f}% improvement!")
else:
    print(f"\n⚠️  Consider investigating: ensemble underperforms by {abs(improvement):.1f}%")

print("="*80) 