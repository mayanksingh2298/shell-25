import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, roc_auc_score, average_precision_score
from sklearn.metrics import recall_score, precision_score, f1_score, make_scorer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from catboost import CatBoostClassifier
import xgboost as xgb
from imblearn.ensemble import BalancedRandomForestClassifier, BalancedBaggingClassifier
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
from imblearn.under_sampling import EditedNearestNeighbours, TomekLinks
from imblearn.combine import SMOTETomek, SMOTEENN
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')
from scipy.special import expit


# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

# Zero definition threshold
ZERO_THRESHOLD = 1e-2  # |y| < 0.001 is considered zero

# Cross-validation setup
N_SPLITS = 5
SEED = 42

# Models to use
USE_ENSEMBLE = True
USE_RESAMPLING = True
USE_COST_SENSITIVE = True

print("="*80)
print("SPECIALIZED ZERO PREDICTION SOLUTION")
print("="*80)
print(f"Zero threshold: {ZERO_THRESHOLD}")
print(f"Cross-validation: {N_SPLITS}-fold")
print(f"Random seed: {SEED}")

# ═══════════════════════════════════════════════════════════════════════════
# DATA LOADING AND FEATURE ENGINEERING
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
    
    for i, col in enumerate(frac_cols):
        df[f"clr_{col}"] = clr_values[:, i]

    # Add Redlich-Kister features
    rk_features = add_redlich_kister_features(df)
    rk_columns = [f"rk_pair{i}_{j}_prop{p}_term{t}" 
                  for i in range(5) for j in range(i+1,5) 
                  for p in range(1,11) for t in range(rk_features.shape[1]//100)]
    
    rk_df = pd.DataFrame(rk_features, columns=rk_columns, index=df.index)
    # df = pd.concat([df, rk_df], axis=1)

    return df

def add_zero_specific_features(df, feature_cols):
    """Add features specifically designed for zero prediction"""
    
    # Top discriminative features from analysis
    discriminative_features = [
        'Component1_Property7', 'Component4_Property10', 
        'Component3_Property9', 'Component1_Property5',
        'Component1_fraction', 'Component3_fraction', 'Component2_fraction'
    ]
    
    # Interaction features between top discriminative features
    for i, feat1 in enumerate(discriminative_features[:4]):
        for feat2 in discriminative_features[i+1:4]:
            if feat1 in df.columns and feat2 in df.columns:
                df[f"interact_{feat1}_{feat2}"] = df[feat1] * df[feat2]
    
    # Component dominance indicators
    frac_cols = [col for col in df.columns if col.endswith('_fraction')]
    if len(frac_cols) == 5:
        fractions = df[frac_cols].values
        df['max_fraction'] = fractions.max(axis=1)
        df['min_fraction'] = fractions.min(axis=1)
        df['fraction_range'] = df['max_fraction'] - df['min_fraction']
        df['fraction_entropy'] = -np.sum(fractions * np.log(fractions + 1e-10), axis=1)
        
        # Dominance by specific components (from analysis)
        df['comp1_dominance'] = (df['Component1_fraction'] > 0.4).astype(int)
        df['comp3_dominance'] = (df['Component3_fraction'] > 0.4).astype(int)
    
    # Property-based zero indicators
    property_cols = [col for col in df.columns if 'Property' in col and not col.startswith('Blend')]
    if len(property_cols) > 0:
        properties = df[property_cols].values
        df['property_near_zero'] = (np.abs(properties) < 0.01).sum(axis=1)
        df['property_extreme_low'] = (properties < -2.0).sum(axis=1)
        df['property_extreme_high'] = (properties > 2.0).sum(axis=1)
    
    return df

print("\n1. LOADING AND PREPARING DATA...")
print("-" * 50)

# Load data
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

print(f"Train shape: {train_df.shape}")
print(f"Test shape: {test_df.shape}")

# Extract test IDs
test_ids = test_df.pop("ID").values
test_feats = test_df.copy()

# Add physics features
print("Adding physics features...")
train_df = add_phys_feats(train_df.copy())
test_feats = add_phys_feats(test_feats.copy())

# Define feature and target columns
feature_cols = train_df.columns[:55]  # Original features
blend_cols = [c for c in train_df.columns if c.startswith("BlendProperty")]
extra_cols = [c for c in train_df.columns if c.startswith(("wmean_", "wvar_", "wssquares_", "clr_", "rk_"))]
all_cols = list(feature_cols) + extra_cols

# Add zero-specific features
# print("Adding zero-specific features...")
# train_df = add_zero_specific_features(train_df, all_cols)
# test_feats = add_zero_specific_features(test_feats, all_cols)

# Update feature list
zero_specific_cols = [c for c in train_df.columns if c.startswith(("interact_", "max_fraction", "min_fraction", "fraction_", "comp", "property_"))]
all_cols.extend(zero_specific_cols)

# Extract final feature matrix
X = train_df[all_cols].to_numpy()
y = train_df[blend_cols].to_numpy()
X_test = test_feats[all_cols].to_numpy()

print(f"Final feature matrix: {X.shape}")
print(f"Target matrix: {y.shape}")
print(f"Test matrix: {X_test.shape}")

# ═══════════════════════════════════════════════════════════════════════════
# ZERO LABEL CREATION AND ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

print("\n2. CREATING ZERO LABELS AND ANALYZING CLASS BALANCE...")
print("-" * 50)

# Create binary labels for each target
zero_labels = {}
zero_stats = {}

for i, col in enumerate(blend_cols):
    # Binary labels: 1 if |y| < threshold, 0 otherwise
    zero_labels[col] = (np.abs(y[:, i]) < ZERO_THRESHOLD).astype(int)
    
    n_zeros = zero_labels[col].sum()
    n_total = len(zero_labels[col])
    zero_ratio = n_zeros / n_total
    
    zero_stats[col] = {
        'n_zeros': n_zeros,
        'n_total': n_total,
        'zero_ratio': zero_ratio,
        'imbalance_ratio': n_total / max(n_zeros, 1)
    }
    
    print(f"{col}: {n_zeros}/{n_total} zeros ({zero_ratio*100:.3f}%) - Imbalance: {zero_stats[col]['imbalance_ratio']:.1f}:1")

# Overall statistics
total_zeros = sum([stats['n_zeros'] for stats in zero_stats.values()])
total_samples = sum([stats['n_total'] for stats in zero_stats.values()])
overall_zero_ratio = total_zeros / total_samples

print(f"\nOverall: {total_zeros}/{total_samples} zeros ({overall_zero_ratio*100:.3f}%)")

# ═══════════════════════════════════════════════════════════════════════════
# MODEL DEFINITIONS
# ═══════════════════════════════════════════════════════════════════════════

def get_models(class_weights=None):
    """Get dictionary of models optimized for imbalanced classification"""
    models = {}
    
    if USE_COST_SENSITIVE:
        # Cost-sensitive models
        models['RF_balanced'] = RandomForestClassifier(
            n_estimators=200, max_depth=6, 
            # min_samples_split=10,
            # class_weight='balanced', 
            class_weight={0:1, 1:20}, 
            random_state=SEED, 
            n_jobs=-1
        )
        
        # models['XGB_balanced'] = xgb.XGBClassifier(
        #     n_estimators=200, max_depth=6, learning_rate=0.1,
        #     scale_pos_weight=100,  # High weight for positive class
        #     random_state=SEED, n_jobs=-1
        # )
        
        # models['CatBoost_balanced'] = CatBoostClassifier(
        #         iterations=10000, learning_rate=0.00003169715332510228, depth=3,
        #         # l2_leaf_reg=1.3737612982972793, 
        #         early_stopping_rounds=20000,
        #         loss_function="Logloss",  # Binary classification
        #         random_seed=SEED, task_type="CPU",
        #         od_type="Iter", verbose=True,eval_metric=RecallMetric(),
        #         class_weights=[1, 3]
        #     )
        
        # models['LogReg_balanced'] = LogisticRegression(
        #     class_weight='balanced', max_iter=1000, random_state=SEED
        # )
    
    # if USE_ENSEMBLE:
    #     # Ensemble methods for imbalanced data
    #     models['BalancedRF'] = BalancedRandomForestClassifier(
    #         n_estimators=200, max_depth=10, min_samples_split=10,
    #         random_state=SEED, n_jobs=-1
    #     )
        
    #     models['BalancedBagging'] = BalancedBaggingClassifier(
    #         estimator=RandomForestClassifier(n_estimators=50, max_depth=8),
    #         n_estimators=10, random_state=SEED, n_jobs=-1
    #     )
    
    return models

def get_resampling_strategies():
    """Get resampling strategies for handling class imbalance"""
    strategies = {}
    
    if USE_RESAMPLING:
        # strategies['SMOTE'] = SMOTE(random_state=SEED, k_neighbors=3)
        # strategies['BorderlineSMOTE'] = BorderlineSMOTE(random_state=SEED, k_neighbors=3)
        # strategies['ADASYN'] = ADASYN(random_state=SEED, n_neighbors=3)
        strategies['SMOTETomek'] = SMOTETomek(random_state=SEED)
    
    return strategies

# ═══════════════════════════════════════════════════════════════════════════
# EVALUATION METRICS
# ═══════════════════════════════════════════════════════════════════════════

class RecallMetric:
    # def get_profit(self, y_true, y_pred):
    #     return mean_absolute_percentage_error(y_true, y_pred)
    
    def is_max_optimal(self):
        return True 

    def evaluate(self, approxes, target, weight):            
        assert len(approxes) == 1
        assert len(target) == len(approxes[0])

        # print(approxes)
        y_pred = np.rint(expit(approxes[0]))
        y_true = target.astype(int)

        # recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        return f1, 1

    def get_final_error(self, error, weight):
        return error


def comprehensive_evaluation(y_true, y_pred, y_proba=None, target_name="Target"):
    """Comprehensive evaluation for imbalanced classification"""
    
    # Basic metrics
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # Class-specific metrics
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    # Specificity (True Negative Rate)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    # Sensitivity (same as recall)
    sensitivity = recall
    
    results = {
        'target': target_name,
        'precision': precision,
        'recall': recall, 
        'f1': f1,
        'specificity': specificity,
        'sensitivity': sensitivity,
        'tp': tp,
        'tn': tn,
        'fp': fp,
        'fn': fn
    }
    
    if y_proba is not None:
        # AUC metrics
        try:
            auc_roc = roc_auc_score(y_true, y_proba)
            auc_pr = average_precision_score(y_true, y_proba)
            results['auc_roc'] = auc_roc
            results['auc_pr'] = auc_pr
        except:
            results['auc_roc'] = 0.0
            results['auc_pr'] = 0.0
    
    return results

# ═══════════════════════════════════════════════════════════════════════════
# MAIN TRAINING AND EVALUATION LOOP
# ═══════════════════════════════════════════════════════════════════════════

print("\n3. TRAINING SPECIALIZED ZERO PREDICTION MODELS...")
print("-" * 50)

# Results storage
all_results = []
test_predictions = {}
oof_predictions = {}

# Custom scorers for CV
recall_scorer = make_scorer(recall_score, zero_division=0)
f1_scorer = make_scorer(f1_score, zero_division=0)

# Process each target
for target_idx, target_col in enumerate(tqdm(blend_cols, desc="Processing targets")):
    
    print(f"\n🎯 Processing {target_col}...")
    print(f"   Class distribution: {np.bincount(zero_labels[target_col])}")
    
    # Current target labels
    y_target = zero_labels[target_col]
    
    # Skip if no positive samples
    if y_target.sum() == 0:
        print(f"   ⚠️  No positive samples for {target_col}, skipping...")
        continue
    
    # Calculate class weights
    classes = np.unique(y_target)
    class_weights = compute_class_weight('balanced', classes=classes, y=y_target)
    class_weight_dict = dict(zip(classes, class_weights))
    
    print(f"   Class weights: {class_weight_dict}")
    
    # Cross-validation setup
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    
    # Storage for this target
    target_results = []
    oof_preds = np.zeros(len(y_target))
    oof_probas = np.zeros(len(y_target))
    test_preds = np.zeros(X_test.shape[0])
    
    # Get models and resampling strategies
    models = get_models(class_weight_dict)
    resampling_strategies = get_resampling_strategies()
    
    # Train models with different strategies
    best_f1 = 0
    best_model_info = None
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y_target)):
        X_train_fold, X_val_fold = X[train_idx], X[val_idx]
        y_train_fold, y_val_fold = y_target[train_idx], y_target[val_idx]
        
        # Scale features
        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train_fold)
        X_val_scaled = scaler.transform(X_val_fold)
        X_test_scaled = scaler.transform(X_test)
        
        fold_best_f1 = 0
        fold_best_pred = None
        fold_best_proba = None
        fold_best_test = None
        
        # Try each model    
        # for model_name, model in models.items():
        #     try:
        #         model : CatBoostClassifier
        #         # Train without resampling first
        #         model.fit(X_train_scaled, y_train_fold, verbose=True, eval_set=[(X_val_scaled, y_val_fold)],)
                
        #         # Predict
        #         val_pred = model.predict(X_val_scaled)
        #         val_proba = model.predict_proba(X_val_scaled)[:, 1]
        #         test_pred_fold = model.predict_proba(X_test_scaled)[:, 1]
                
        #         # Evaluate
        #         fold_f1 = f1_score(y_val_fold, val_pred, zero_division=0)
        #         # fold_recall = recall_score(y_val_fold, val_pred, zero_division=0)
        #         print(f"Fold f1: {fold_f1}")
        #         import pdb; pdb.set_trace()
                
        #         if fold_f1 > fold_best_f1:
        #             fold_best_f1 = fold_f1
        #             fold_best_pred = val_pred
        #             fold_best_proba = val_proba
        #             fold_best_test = test_pred_fold
        #             best_model_info = (model_name, "no_resampling")
                
        #     except Exception as e:
        #         print(f"   ❌ Error with {model_name}: {e}")
        #         continue
        
        # Try models with resampling
        for resample_name, resampler in resampling_strategies.items():
            for model_name, model in models.items():
                try:
                    model: RandomForestClassifier
                    # Apply resampling
                    X_resampled, y_resampled = resampler.fit_resample(X_train_scaled, y_train_fold)
                    
                    # Train model
                    # model.fit(X_resampled, y_resampled, verbose=True, eval_set=[(X_val_scaled, y_val_fold)],)
                    model.fit(X_resampled, y_resampled  )
                    
                    # Predict
                    val_pred = model.predict(X_val_scaled)
                    val_proba = model.predict_proba(X_val_scaled)[:, 1]
                    test_pred_fold = model.predict_proba(X_test_scaled)[:, 1]
                    
                    # Evaluate
                    train_f1 = f1_score(y_resampled, model.predict(X_resampled), zero_division=0)
                    fold_f1 = f1_score(y_val_fold, val_pred, zero_division=0)
                    print(f"Fold f1: {fold_f1}")
                    print(f"Train f1: {train_f1}")
                    import pdb; pdb.set_trace()
                    
                    if fold_f1 > fold_best_f1:
                        fold_best_f1 = fold_f1
                        fold_best_pred = val_pred
                        fold_best_proba = val_proba
                        fold_best_test = test_pred_fold
                        best_model_info = (model_name, resample_name)
                
                except Exception as e:
                    print(f"Exception: {e}")
                    import pdb; pdb.set_trace()
                    
                    continue
        
        # Store best predictions for this fold
        if fold_best_pred is not None:
            oof_preds[val_idx] = fold_best_pred
            oof_probas[val_idx] = fold_best_proba
            test_preds += fold_best_test / N_SPLITS
            
            # Evaluate fold
            fold_results = comprehensive_evaluation(
                y_val_fold, fold_best_pred, fold_best_proba, 
                f"{target_col}_fold_{fold}"
            )
            fold_results['fold'] = fold
            fold_results['model_info'] = str(best_model_info)
            target_results.append(fold_results)
    
    # Overall target evaluation
    if len(target_results) > 0:
        overall_results = comprehensive_evaluation(
            y_target, oof_preds, oof_probas, target_col
        )
        overall_results['cv_f1_mean'] = np.mean([r['f1'] for r in target_results])
        overall_results['cv_f1_std'] = np.std([r['f1'] for r in target_results])
        overall_results['cv_f1_mean'] = np.mean([r['f1'] for r in target_results])
        overall_results['cv_f1_std'] = np.std([r['f1'] for r in target_results])
        
        all_results.append(overall_results)
        
        # Store predictions
        oof_predictions[target_col] = oof_probas
        test_predictions[target_col] = test_preds
        
        print(f"   ✅ F1: {overall_results['f1']:.4f} ± {overall_results['cv_f1_std']:.4f}")
        if 'auc_pr' in overall_results:
            print(f"   ✅ AUC-PR: {overall_results['auc_pr']:.4f}")

# ═══════════════════════════════════════════════════════════════════════════
# RESULTS ANALYSIS AND VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════

print("\n4. ANALYZING RESULTS...")
print("-" * 50)

if all_results:
    results_df = pd.DataFrame(all_results)
    
    print("\n📊 OVERALL PERFORMANCE SUMMARY:")
    print("=" * 50)
    
    # Overall statistics
    mean_recall = results_df['recall'].mean()
    mean_f1 = results_df['f1'].mean() 
    mean_precision = results_df['precision'].mean()
    
    print(f"Mean Recall (Zero Detection): {mean_recall:.4f}")
    print(f"Mean F1 Score: {mean_f1:.4f}")
    print(f"Mean Precision: {mean_precision:.4f}")
    
    if 'auc_pr' in results_df.columns:
        mean_auc_pr = results_df['auc_pr'].mean()
        print(f"Mean AUC-PR: {mean_auc_pr:.4f}")
    
    # Best performing targets
    print(f"\n🏆 BEST PERFORMING TARGETS (by Recall):")
    best_targets = results_df.nlargest(3, 'recall')[['target', 'recall', 'f1', 'precision']]
    for _, row in best_targets.iterrows():
        print(f"   {row['target']}: Recall={row['recall']:.4f}, F1={row['f1']:.4f}, Precision={row['precision']:.4f}")
    
    # Most challenging targets
    print(f"\n⚠️  MOST CHALLENGING TARGETS (by Recall):")
    worst_targets = results_df.nsmallest(3, 'recall')[['target', 'recall', 'f1', 'precision']]
    for _, row in worst_targets.iterrows():
        print(f"   {row['target']}: Recall={row['recall']:.4f}, F1={row['f1']:.4f}, Precision={row['precision']:.4f}")
    
    # Save detailed results
    results_df.to_csv('zero_prediction_detailed_results.csv', index=False)
    print(f"\n💾 Detailed results saved to 'zero_prediction_detailed_results.csv'")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # VISUALIZATION
    # ═══════════════════════════════════════════════════════════════════════════
    
    # Create performance visualization
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Zero Prediction Performance Analysis', fontsize=16)
    
    # Recall distribution
    axes[0, 0].hist(results_df['recall'], bins=10, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].axvline(mean_recall, color='red', linestyle='--', label=f'Mean: {mean_recall:.3f}')
    axes[0, 0].set_xlabel('Recall (Zero Detection Rate)')
    axes[0, 0].set_ylabel('Number of Targets')
    axes[0, 0].set_title('Distribution of Recall Scores')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # F1 vs Recall scatter
    axes[0, 1].scatter(results_df['recall'], results_df['f1'], alpha=0.7, s=100)
    axes[0, 1].set_xlabel('Recall')
    axes[0, 1].set_ylabel('F1 Score')
    axes[0, 1].set_title('F1 vs Recall Trade-off')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Add target labels to scatter plot
    for idx, row in results_df.iterrows():
        axes[0, 1].annotate(row['target'].replace('BlendProperty', 'BP'), 
                           (row['recall'], row['f1']), 
                           xytext=(5, 5), textcoords='offset points', 
                           fontsize=8, alpha=0.7)
    
    # Confusion matrix heatmap for best target
    if len(results_df) > 0:
        best_target = results_df.loc[results_df['recall'].idxmax(), 'target']
        best_results = results_df[results_df['target'] == best_target].iloc[0]
        
        cm_data = [[best_results['tn'], best_results['fp']], 
                   [best_results['fn'], best_results['tp']]]
        
        sns.heatmap(cm_data, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Predicted 0', 'Predicted 1'],
                   yticklabels=['Actual 0', 'Actual 1'],
                   ax=axes[1, 0])
        axes[1, 0].set_title(f'Confusion Matrix - Best Target ({best_target})')
    
    # Performance metrics comparison
    metrics = ['recall', 'precision', 'f1']
    if 'auc_pr' in results_df.columns:
        metrics.append('auc_pr')
    
    metric_means = [results_df[metric].mean() for metric in metrics]
    
    axes[1, 1].bar(metrics, metric_means, alpha=0.7, color=['skyblue', 'lightgreen', 'lightcoral', 'gold'][:len(metrics)])
    axes[1, 1].set_ylabel('Score')
    axes[1, 1].set_title('Average Performance Metrics')
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, v in enumerate(metric_means):
        axes[1, 1].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('zero_prediction_performance_analysis.png', dpi=300, bbox_inches='tight')
    print(f"📊 Performance visualization saved to 'zero_prediction_performance_analysis.png'")
    
# ═══════════════════════════════════════════════════════════════════════════
# FINAL TEST PREDICTIONS
# ═══════════════════════════════════════════════════════════════════════════

print("\n5. GENERATING FINAL TEST PREDICTIONS...")
print("-" * 50)

if test_predictions:
    # Convert probabilities to binary predictions with optimized thresholds
    final_test_predictions = {}
    
    for target_col in blend_cols:
        if target_col in test_predictions:
            probas = test_predictions[target_col]
            
            # Use validation data to find optimal threshold
            if target_col in oof_predictions:
                y_true = zero_labels[target_col]
                y_scores = oof_predictions[target_col]
                
                # Find threshold that maximizes recall (since we want to catch all zeros)
                precision_vals, recall_vals, thresholds = precision_recall_curve(y_true, y_scores)
                
                # Find threshold with recall >= 0.9 and maximum precision
                high_recall_mask = recall_vals >= 0.9
                if high_recall_mask.any():
                    best_threshold_idx = np.argmax(precision_vals[high_recall_mask])
                    optimal_threshold = thresholds[high_recall_mask][best_threshold_idx]
                else:
                    # If can't achieve 90% recall, maximize F1
                    f1_scores = 2 * (precision_vals * recall_vals) / (precision_vals + recall_vals + 1e-8)
                    optimal_threshold = thresholds[np.argmax(f1_scores)]
                
                print(f"{target_col}: Optimal threshold = {optimal_threshold:.4f}")
                
                # Apply threshold
                final_test_predictions[target_col] = (probas >= optimal_threshold).astype(int)
            else:
                # Default threshold
                final_test_predictions[target_col] = (probas >= 0.5).astype(int)
    
    # Create submission format
    prediction_counts = {}
    for target_col, preds in final_test_predictions.items():
        n_predicted_zeros = preds.sum()
        prediction_counts[target_col] = n_predicted_zeros
        print(f"{target_col}: Predicted {n_predicted_zeros}/{len(preds)} zeros ({n_predicted_zeros/len(preds)*100:.2f}%)")
    
    # Save binary predictions
    binary_predictions_df = pd.DataFrame({'ID': test_ids})
    for target_col in blend_cols:
        if target_col in final_test_predictions:
            binary_predictions_df[f"{target_col}_is_zero"] = final_test_predictions[target_col]
        else:
            binary_predictions_df[f"{target_col}_is_zero"] = 0
    
    binary_predictions_df.to_csv('zero_binary_predictions.csv', index=False)
    
    # Save probability predictions
    probability_predictions_df = pd.DataFrame({'ID': test_ids})
    for target_col in blend_cols:
        if target_col in test_predictions:
            probability_predictions_df[f"{target_col}_zero_prob"] = test_predictions[target_col]
        else:
            probability_predictions_df[f"{target_col}_zero_prob"] = 0.0
    
    probability_predictions_df.to_csv('zero_probability_predictions.csv', index=False)
    
    print(f"\n💾 Binary predictions saved to 'zero_binary_predictions.csv'")
    print(f"💾 Probability predictions saved to 'zero_probability_predictions.csv'")

# ═══════════════════════════════════════════════════════════════════════════
# SUMMARY AND RECOMMENDATIONS
# ═══════════════════════════════════════════════════════════════════════════

print("\n6. SUMMARY AND RECOMMENDATIONS...")
print("="*80)

if all_results:
    print("\n🎯 KEY FINDINGS:")
    print(f"• Successfully trained zero prediction models for {len(all_results)} targets")
    print(f"• Average zero detection rate (recall): {mean_recall:.1%}")
    print(f"• Class imbalance handled through multiple strategies:")
    print(f"  - Cost-sensitive learning (class weights)")
    print(f"  - Resampling techniques (SMOTE, BorderlineSMOTE, etc.)")  
    print(f"  - Specialized ensemble methods")
    print(f"  - Optimized probability thresholds")
    
    print(f"\n📋 RECOMMENDATIONS FOR PRODUCTION USE:")
    print(f"• Focus on targets with recall > 0.8 for reliable zero detection")
    print(f"• Consider ensemble of top-performing models for critical applications")
    print(f"• Monitor performance on new data due to extreme class imbalance")
    print(f"• Use probability outputs for ranking zero likelihood")
    print(f"• Retrain periodically with active learning on misclassified samples")
    
    high_recall_targets = results_df[results_df['recall'] > 0.8]['target'].tolist()
    if high_recall_targets:
        print(f"\n✅ HIGH-CONFIDENCE ZERO DETECTION TARGETS:")
        for target in high_recall_targets:
            target_recall = results_df[results_df['target'] == target]['recall'].iloc[0]
            print(f"   • {target}: {target_recall:.1%} zero detection rate")
    
else:
    print("⚠️  No successful model training - check data quality and class balance")

print(f"\n🎉 ZERO PREDICTION ANALYSIS COMPLETE!")
print("="*80) 