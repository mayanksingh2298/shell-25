import numpy as np
import pandas as pd
import final_utils
import os
from catboost import CatBoostRegressor, Pool
from pathlib import Path
from datetime import datetime
import pickle
import torch
from tqdm import tqdm
from sklearn.metrics import mean_absolute_percentage_error
import json

def _now_iso() -> str:
    return datetime.utcnow().isoformat() + "Z"


def _model_dir(saved_model_id: str) -> Path:
    return Path(f"models/{saved_model_id}")


def _write_status(saved_model_id: str, status: str) -> None:
    try:
        d = _model_dir(saved_model_id)
        d.mkdir(parents=True, exist_ok=True)
        (d / "STATUS.txt").write_text(status)
    except Exception:
        pass


def _open_log(saved_model_id: str, kind: str, mode: str, clear: bool = False):
    """Return an open file handle for JSONL logs. kind in {training,inference}."""
    d = _model_dir(saved_model_id)
    d.mkdir(parents=True, exist_ok=True)
    p = d / ("training_logs.jsonl" if kind == "training" else "inference_logs.jsonl")
    if clear:
        try:
            p.write_text("")
        except Exception:
            pass
    try:
        f = p.open("a", encoding="utf-8")
        f.write(f"{{\"ts\":\"{_now_iso()}\",\"event\":\"start\",\"kind\":\"{kind}\",\"mode\":\"{mode}\"}}\n")
        f.flush()
        return f
    except Exception:
        return None


def _log_event(fh, payload: str) -> None:
    try:
        if fh is not None:
            fh.write(payload + "\n")
            fh.flush()
    except Exception:
        pass


def _log_progress(fh, title: str, progress: int, total: int) -> None:
    """Emit a JSONL progress event with required keys for frontend progress bars.
    Always includes a timestamp for ordering, but the frontend can rely on
    the latest event containing at least {title, progress, total}.
    """
    try:
        payload = {
            "ts": _now_iso(),
            "title": title,
            "progress": int(progress),
            "total": int(total),
        }
        if fh is not None:
            fh.write(json.dumps(payload) + "\n")
            fh.flush()
    except Exception:
        pass

def clamp(preds: pd.DataFrame, ) -> pd.DataFrame:
    return final_utils.clamp(preds)

def train_catboost_ensemble(oof_predictions_mlp: np.ndarray, 
                            oof_predictions_tabpfn: np.ndarray, 
                            y_true, saved_model_id = "best", fast_mode = False, _log_fh=None) -> None:
    """
    Train a CatBoost ensemble model for each target using MLP and TabPFN OOF predictions.
    
    Args:
        oof_predictions_mlp: OOF predictions from MLP models
        oof_predictions_tabpfn: OOF predictions from TabPFN models
        y_true: True target values
        saved_model_id: ID to use for saved model files
        fast_mode: If True, use fewer iterations for faster training
        
    Returns:
        None (models are saved to disk)
    """
    
    
    print("\nTRAINING CATBOOST META-ENSEMBLE...")
    print("-" * 50)
    
    # Create directory for saving models if it doesn't exist
    model_dir = Path(f"models/{saved_model_id}/catboost_ensemble/")
    model_dir.mkdir(parents=True, exist_ok=True)
    
    # Get number of targets (blend properties)
    n_train, n_targets = y_true.shape
    
    # Initialize models dictionary
    catboost_models = {}
    
    # Define the MAPE metric class (same as in ridge.py)
    class MAPEMetric:
        def is_max_optimal(self):
            return False 
    
        def evaluate(self, approxes, target, weight):            
            assert len(approxes) == 1
            assert len(target) == len(approxes[0])
            
            epsilon = 1e-10
            y_true_abs = np.abs(target)
            approx = approxes[0]
            score = np.mean(np.abs(approx - target) / (np.maximum(y_true_abs, epsilon)))
            return score, 1
    
        def get_final_error(self, error, weight):
            return error
    
    # Set iterations based on fast_mode
    iterations = 5000 if fast_mode else 20000
    
    # Train a CatBoost model for each target
    _log_progress(_log_fh, "Training CatBoost", 0, n_targets)
    for t in range(n_targets):
        target_name = f"BlendProperty{t+1}"
        print(f"Training CatBoost for {target_name}...")
        _log_event(_log_fh, f"{{\"ts\":\"{_now_iso()}\",\"stage\":\"catboost\",\"target\":\"{target_name}\",\"progress\":{t+1},\"total\":{n_targets} }}")
        _log_progress(_log_fh, f"Training CatBoost", t+1, n_targets)
        
        # Stack OOF predictions from MLP and TabPFN for this target
        meta_train = np.column_stack([
            oof_predictions_mlp[:, t],
            oof_predictions_tabpfn[:, t]
        ])
        
        # Train CatBoost model
        catboost_model = CatBoostRegressor(
            depth=7,
            iterations=iterations,
            eval_metric=MAPEMetric(),
            verbose=False
        )
        
        # Fit model with sample weights inversely proportional to target magnitude
        catboost_model.fit(
            meta_train, 
            y_true[:, t],
            sample_weight=1/np.abs(y_true[:, t]),
            eval_set=[(meta_train, y_true[:, t])],
            use_best_model=True
        )
        
        # Store model
        catboost_models[target_name] = catboost_model

        # Setting this to None else problem in pickling
        catboost_model._init_params['eval_metric'] = None
        
        # Save model to disk
        model_file = model_dir / f"{target_name}.pkl"
        with open(model_file, 'wb') as f:
            pickle.dump(catboost_model, f)
        
        print(f"  Best iteration: {catboost_model.best_iteration_}")
        _log_event(_log_fh, f"{{\"ts\":\"{_now_iso()}\",\"stage\":\"catboost\",\"target\":\"{target_name}\",\"best_iteration\":{int(catboost_model.best_iteration_)} }}")
        print(f"  Model saved to {model_file}")
    
    print(f"\n✅ Trained and saved {n_targets} CatBoost ensemble models to {model_dir}")
    print(f"Models use predictions from MLP and TabPFN as meta-features.")
    return None

def train_tabpfn(train_data: pd.DataFrame,
                 saved_model_id = "best", fast_mode = False, _log_fh=None) -> np.ndarray:
    "output oof predictions on the whole train data and save the models"
    torch.set_num_threads(1)
    N_SPLITS = 5
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {DEVICE}")
    train_df_original = train_data.copy()
    train_df = final_utils.add_phys_feats_ft(train_data.copy())

    feature_cols = [col for col in train_df.columns if not col.startswith("BlendProperty")]
    blend_cols = [col for col in train_df.columns if col.startswith("BlendProperty")]
    feature_cols_og = [col for col in train_df_original.columns if not col.startswith("BlendProperty")]

    cols_to_drop = ["Component1_Property1","Component2_Property1","Component3_Property1","Component4_Property1","Component5_Property1"]

    index_original = 55

    X = train_df[feature_cols].values.astype(np.float32)
    X_org = train_df_original[feature_cols_og].values.astype(np.float32)
    X_dropped = train_df[feature_cols_og].drop(cols_to_drop, axis=1).values.astype(np.float32)
    y = train_df[blend_cols].values.astype(np.float32)
    n_targets = y.shape[1]


    oof_preds = np.zeros_like(y)
    kf = final_utils.DistributionAwareCV(stratify_col=f'Component5_fraction',)

    _log_progress(_log_fh, "Training TabPFN - Folds", 0, N_SPLITS)
    for fold, (train_idx, val_idx) in enumerate(tqdm(kf.split(X, y, train_df), desc="Cross-Validation", total=N_SPLITS)):
        print(f"\n🔄 Fold {fold + 1}/{N_SPLITS}")
        _log_event(_log_fh, f"{{\"ts\":\"{_now_iso()}\",\"stage\":\"tabpfn_fold\",\"fold\":{fold+1}}}")
        _log_progress(_log_fh, f"Training TabPFN - Fold {fold+1}/{N_SPLITS}", 0, 2 * n_targets)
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

        for target in range(n_targets):
            # if target not in [2,6,7,8]:
            #     continue
            print(f"    Target {target + 1}/{n_targets}")
            _log_progress(_log_fh, f"Training TabPFN Stage 1 - Fold {fold+1}/{N_SPLITS}", target + 1, n_targets)
            
            # Prepare target data
            y_train_fold_target = y_train_fold[:, target].reshape(-1, 1)
            y_val_fold_target = y_val_fold[:, target].reshape(-1, 1)

            is_tuning = target in [2,6,7,8] and not fast_mode

            stage1_model = final_utils.create_ft_transformer(is_tuning = is_tuning)
            if target == 4:
                stage1_model.fit(X_train_og_fold, y_train_fold_target)
                # Stage 1 predictions
                stage1_train_preds[:, target] = stage1_model.predict(X_train_og_fold).flatten()
                stage1_val_preds[:, target] = stage1_model.predict(X_val_og_fold).flatten()
            elif target in [0,1,3,5,9]:
                stage1_model.fit(X_train_fold, y_train_fold_target)
                # Stage 1 predictions
                stage1_train_preds[:, target] = stage1_model.predict(X_train_fold).flatten()
                stage1_val_preds[:, target] = stage1_model.predict(X_val_fold).flatten()
            else:
                stage1_model.fit(X_train_fold[:,:index_original], y_train_fold_target)
                # Stage 1 predictions
                stage1_train_preds[:, target] = stage1_model.predict(X_train_fold[:,:index_original]).flatten()
                stage1_val_preds[:, target] = stage1_model.predict(X_val_fold[:,:index_original]).flatten()
            stage1_val_score = mean_absolute_percentage_error(y_val_fold_target.squeeze(), stage1_val_preds[:, target])
            print(f"      Stage 1 Val MAPE: {stage1_val_score:.6f}")
            _log_event(_log_fh, f"{{\"ts\":\"{_now_iso()}\",\"stage\":\"tabpfn_stage1\",\"fold\":{fold+1},\"target\":{target+1},\"val_mape\":{float(stage1_val_score):.6f}}}")
            
            # Save Stage 1 model to disk
            model_dir = Path(f"models/{saved_model_id}/tabpfn_stage1/")
            model_dir.mkdir(parents=True, exist_ok=True)
            
            target_name = f"BlendProperty{target+1}"
            model_file = model_dir / f"fold{fold+1}_{target_name}.pkl"
            
            with open(model_file, 'wb') as f:
                pickle.dump(stage1_model, f)
            print(f"      Stage 1 model saved to {model_file}")
        # ========================================
        # STAGE 2: Train models with Stage 1 predictions as features
        # ========================================
        print(f"  🚀 Stage 2: Training models with Stage 1 predictions...")

            # Create Stage 2 features: original features + Stage 1 predictions
        X_train_stage2 = np.concatenate([X_train_fold, stage1_train_preds], axis=1)
        X_val_stage2 = np.concatenate([X_val_fold, stage1_val_preds], axis=1)

        X_train_stage2_not_extra_cols = np.concatenate([X_train_fold[:,:index_original], stage1_train_preds], axis=1)
        X_val_stage2_not_extra_cols = np.concatenate([X_val_fold[:,:index_original], stage1_val_preds], axis=1)

        X_train_stage2_og = np.concatenate([X_train_og_fold, stage1_train_preds], axis=1)
        X_val_stage2_og = np.concatenate([X_val_og_fold, stage1_val_preds], axis=1)

        X_train_stage2_dropped = np.concatenate([X_train_dropped_fold, stage1_train_preds], axis=1)
        X_val_stage2_dropped = np.concatenate([X_val_dropped_fold, stage1_val_preds], axis=1)

        n_features_stage2 = X_train_stage2.shape[1]
        # Train Stage 2 models for each target
        for target in range(n_targets):
            # if target not in [2,6,7,8]:
            #     continue
            print(f"    Target {target + 1}/{n_targets}")
            _log_progress(_log_fh, f"Training TabPFN Stage 2 - Fold {fold+1}/{N_SPLITS}", target + 1, n_targets)
            
            # Prepare target data
            y_train_fold_target = y_train_fold[:, target].reshape(-1, 1)
            y_val_fold_target = y_val_fold[:, target].reshape(-1, 1)

            n_features_stage2_target = n_features_stage2

            # Include all Stage 1 predictions
            if target==4:
                X_train_stage2_target = X_train_stage2_og
                X_val_stage2_target = X_val_stage2_og
            elif target in [0,1,3,5,9]:
                X_train_stage2_target = X_train_stage2
                X_val_stage2_target = X_val_stage2
            # elif target in [2]:
            # elif False:
            #     X_train_stage2_target = X_train_stage2_dropped
            #     X_val_stage2_target = X_val_stage2_dropped
            #     X_test_stage2_target = X_test_stage2_dropped
            else:
                X_train_stage2_target = X_train_stage2_not_extra_cols
                X_val_stage2_target = X_val_stage2_not_extra_cols


            # Stage 2 model training
            # is_tuning = target in [2,6,7,8]
            is_tuning = False
            stage2_model = final_utils.create_ft_transformer(is_tuning = is_tuning)
            stage2_model.fit(X_train_stage2_target, y_train_fold_target)
            
            # Stage 2 predictions
            stage2_val_preds = stage2_model.predict(X_val_stage2_target).flatten()
            
            # Store predictions
            oof_preds[val_idx, target] = stage2_val_preds
            
            # Calculate Stage 2 validation score
            stage2_val_score = mean_absolute_percentage_error(y_val_fold_target.squeeze(), stage2_val_preds)
            print(f"      Stage 2 Val MAPE: {stage2_val_score:.6f}")
            _log_event(_log_fh, f"{{\"ts\":\"{_now_iso()}\",\"stage\":\"tabpfn_stage2\",\"fold\":{fold+1},\"target\":{target+1},\"val_mape\":{float(stage2_val_score):.6f}}}")

            # Save Stage 2 model to disk
            model_dir = Path(f"models/{saved_model_id}/tabpfn_stage2/")
            model_dir.mkdir(parents=True, exist_ok=True)
            
            target_name = f"BlendProperty{target+1}"
            model_file = model_dir / f"fold{fold+1}_{target_name}.pkl"
            
            with open(model_file, 'wb') as f:
                pickle.dump(stage2_model, f)
            print(f"      Stage 2 model saved to {model_file}")

        # Calculate fold MAPE for all targets
        fold_mape = mean_absolute_percentage_error(y_val_fold.flatten(), oof_preds[val_idx].flatten())
        print(f"  Fold {fold + 1} Overall MAPE: {fold_mape:.6f}")
        _log_event(_log_fh, f"{{\"ts\":\"{_now_iso()}\",\"stage\":\"tabpfn_fold_summary\",\"fold\":{fold+1},\"overall_mape\":{float(fold_mape):.6f}}}")
        
        # Clean up memory
        del stage1_train_preds, stage1_val_preds
        del X_train_stage2, X_val_stage2

        # Update per-fold progress (count each stage as half of the fold work)
        _log_progress(_log_fh, "Training TabPFN - Folds", fold + 1, N_SPLITS)


    return oof_preds

                    
def train_mlp(train_data: pd.DataFrame,
              saved_model_id = "best", fast_mode = False, _log_fh=None) -> np.ndarray:
    "output oof predictions on the whole train data and save the models"
    N_SPLITS, SEED    = 5, 42
    train_df_original = train_data.copy()
    train_df = final_utils.add_phys_feats_ft(train_data.copy())
    feature_cols = train_df.columns[:55]
    blend_cols   = [c for c in train_df.columns if c.startswith("BlendProperty")]
    extra_cols   = [c for c in train_df.columns
                    if c.startswith(("wmean_", "wvar_", "wssquares_", "wlse_", "wrms_", "whmean_", "spread_", "rk_", "clr_", "max_", "min_", "range_", "blend_entropy", "high_comp", "max_frac", "min_frac", "range_frac", "frac_prod_", "frac_sq_"))]
    all_cols     = list(feature_cols) + (extra_cols if True else [])
    index_original = 55
    X      = train_df[all_cols].to_numpy()
    X_orig = train_df_original.to_numpy()
    y      = train_df[blend_cols].to_numpy()
    n_tgt   = y.shape[1]
    n_train = X.shape[0]
    oof_mlp_ind = np.zeros((n_train, n_tgt))

    epochs = 10000
    patience = 5000
    if fast_mode:
        epochs = 2000
        patience = 100

    kf = final_utils.DistributionAwareCV(stratify_col=f'Component5_fraction',)
    _log_progress(_log_fh, "Training MLP - Folds", 0, N_SPLITS)
    for fold, (tr_idx, val_idx) in tqdm(enumerate(kf.split(X, y, train_df), 1), total=N_SPLITS, desc="Outer CV"):
        X_tr, X_val = X[tr_idx], X[val_idx]
        X_tr_orig, X_val_orig = X_orig[tr_idx], X_orig[val_idx]
        
        y_tr, y_val = y[tr_idx], y[val_idx]
        for t in tqdm(range(n_tgt), total=n_tgt, desc="Targets", leave=False):
            _log_progress(_log_fh, f"MLP Targets (Fold {fold}/{N_SPLITS})", t + 1, n_tgt)
            og_default_params = {
                'hidden_sizes':[64,],
                'dropout':0.1,
                'lr':0.0002,
                'weight_decay':1e-5,
                'use_weights_in_loss':False
            }
            best_params_ = og_default_params
            # Train custom MLP with appropriate loss function
            X_tr_mlp = X_tr[:,:index_original]
            X_val_mlp = X_val[:,:index_original]
            def _epoch_cb(ep_now: int, ep_total: int, train_loss: float, val_mape: float):
                title = f"MLP Epoch (Fold {fold}/{N_SPLITS}, Target {t+1}/{n_tgt})"
                _log_progress(_log_fh, title, ep_now, ep_total)
            model = final_utils.train_custom_mlp(
                                X_tr_mlp, y_tr[:, t], X_val_mlp, y_val[:, t], device='cpu', verbose=False,
                                epochs=epochs,
                                patience=patience,
                                hidden_sizes=best_params_['hidden_sizes'],
                                dropout=best_params_['dropout'],
                                lr=best_params_['lr'],
                                weight_decay=best_params_['weight_decay'],
                                use_weights_in_loss=best_params_['use_weights_in_loss'],
                                epoch_progress_cb=_epoch_cb,
                                epoch_progress_every=200,
                            )
            # Make predictions
            model.eval()
            with torch.no_grad():
                # OOF predictions
                # X_val_scaled = scaler.transform(X_val)
                X_val_tensor = torch.FloatTensor(X_val_mlp)
                oof_mlp_ind[val_idx, t] = model(X_val_tensor).squeeze(1).numpy()

            cur_mape = mean_absolute_percentage_error(y_val[:, t], oof_mlp_ind[val_idx, t])
            print(f"CALCULATING MAPE AGAIN ind mlp: {cur_mape:.4f}")
            _log_event(_log_fh, f"{{\"ts\":\"{_now_iso()}\",\"stage\":\"mlp_ind\",\"fold\":{fold},\"target\":{t+1},\"val_mape\":{float(cur_mape):.6f}}}")

            model_dir = Path(f"models/{saved_model_id}/mlp_ind/")
            model_dir.mkdir(parents=True, exist_ok=True)
            
            target_name = f"BlendProperty{t+1}"
            model_file = model_dir / f"fold{fold}_{target_name}.pkl"
            
            with open(model_file, 'wb') as f:
                pickle.dump(model, f)
            print(f" > mlp ind model saved to {model_file}")
        _log_progress(_log_fh, "Training MLP - Folds", fold, N_SPLITS)
    return oof_mlp_ind
                
                



def train(train_data: pd.DataFrame, saved_model_id = "best", fast_mode = False, edge_mode = False):
    # get y true
    blend_cols = [col for col in train_data.columns if col.startswith("BlendProperty")]
    y = train_data[blend_cols].values.astype(np.float32)
    # status + logs
    _write_status(saved_model_id, "TRAINING")
    _log_fh = _open_log(saved_model_id, kind="training", mode=("edge" if edge_mode else ("fast" if fast_mode else "deep")), clear=True)
    
    # train mlp
    oof_mlp_ind = train_mlp(train_data, saved_model_id, fast_mode = fast_mode or edge_mode, _log_fh=_log_fh)

    if not edge_mode:
        # train tabpfn
        oof_tabpfn = train_tabpfn(train_data, saved_model_id, fast_mode = True, _log_fh=_log_fh)

        # train catboost ensemble
        train_catboost_ensemble(oof_mlp_ind, oof_tabpfn, y, saved_model_id, fast_mode = fast_mode, _log_fh=_log_fh)
    _log_event(_log_fh, f"{{\"ts\":\"{_now_iso()}\",\"event\":\"finish\",\"ok\":true}}")
    _log_progress(_log_fh, "Training", 1, 1)
    _write_status(saved_model_id, "READY")

def infer_mlp(test_df: pd.DataFrame,
              saved_model_id = "best", fast_mode = False,
              _log_fh=None
              ) -> np.ndarray:
    "output oof predictions on the whole train data and save the models"
    N_SPLITS, SEED    = 5, 42
    test_ids   = test_df.pop("ID").values

    test_feats_orig  = test_df.copy()
    test_feats = final_utils.add_phys_feats_ft(test_df.copy())

    


    # train_df_original = train_data.copy()
    # train_df = final_utils.add_phys_feats_ft(train_data.copy())
    feature_cols = test_df.columns[:55]
    blend_cols   = [c for c in test_df.columns if c.startswith("BlendProperty")]
    # extra_cols   = [c for c in train_df.columns
    #                 if c.startswith(("wmean_", "wvar_", "wssquares_", "wlse_", "wrms_", "whmean_", "spread_", "rk_", "clr_", "max_", "min_", "range_", "blend_entropy", "high_comp", "max_frac", "min_frac", "range_frac", "frac_prod_", "frac_sq_"))]
    all_cols     = list(feature_cols) + ([] if True else [])
    index_original = 55

    X_test = test_feats[all_cols].to_numpy()
    X_test_orig = test_feats_orig.to_numpy()

    n_test =X_test.shape[0]




    n_tgt   = 10
    test_mlp_ind = np.zeros((n_test,  n_tgt))

    _log_progress(_log_fh, "Infer MLP - Folds", 0, N_SPLITS)
    for fold in range(N_SPLITS):
        for t in tqdm(range(n_tgt), total=n_tgt, desc="Targets", leave=False):
            _log_progress(_log_fh, f"Infer MLP Targets (Fold {fold+1}/{N_SPLITS})", t + 1, n_tgt)
            
            model = pickle.load(open(f"models/{saved_model_id}/mlp_ind/fold{fold+1}_BlendProperty{t+1}.pkl", "rb"))
            # Make predictions
            model.eval()
            with torch.no_grad():
                X_test_tensor = torch.FloatTensor(X_test[:,:index_original])
                test_mlp_ind[:, t] += model(X_test_tensor).squeeze(1).numpy() / N_SPLITS
        _log_event(_log_fh, f"{{\"ts\":\"{_now_iso()}\",\"stage\":\"mlp_ind_infer\",\"fold\":{fold+1}}}")
        _log_progress(_log_fh, "Infer MLP - Folds", fold + 1, N_SPLITS)

    return test_mlp_ind


def infer_tabpfn(test_df: pd.DataFrame,
                 saved_model_id = "best", fast_mode = False,
                 _log_fh=None
                 ) -> np.ndarray:
    torch.set_num_threads(1)
    N_SPLITS = 5
    if fast_mode:
        N_SPLITS = 1

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {DEVICE}")
    test_ids = test_df.pop("ID").values
    test_feats_original = test_df.copy()
    test_feats = final_utils.add_phys_feats_ft(test_df.copy())


    feature_cols = [col for col in test_feats.columns if not col.startswith("BlendProperty")]
    feature_cols_og = [col for col in test_df.columns if not col.startswith("BlendProperty")]


    X_test = test_feats[feature_cols].values.astype(np.float32)
    X_test_org = test_feats_original[feature_cols_og].values.astype(np.float32)


    index_original = 55

    n_targets = 10


    test_preds = np.zeros((X_test.shape[0], n_targets))

    _log_progress(_log_fh, "Infer TabPFN - Folds", 0, N_SPLITS)
    for fold in range(N_SPLITS):
        print(f"\n🔄 Fold {fold + 1}/{N_SPLITS}")
        _log_event(_log_fh, f"{{\"ts\":\"{_now_iso()}\",\"stage\":\"tabpfn_infer_fold\",\"fold\":{fold+1}}}")

        stage1_test_preds = np.zeros((X_test.shape[0], n_targets))
        print(f"  📊 Stage 1: Inferring individual target models...")
        
        for target in range(n_targets):
            print(f"    Target {target + 1}/{n_targets}")
            _log_progress(_log_fh, f"Infer TabPFN Stage 1 (Fold {fold+1} / {N_SPLITS})", target + 1, n_targets)
            
            # Prepare target data
            # y_train_fold_target = y_train_fold[:, target].reshape(-1, 1)
            # y_val_fold_target = y_val_fold[:, target].reshape(-1, 1)

            # is_tuning = target in [2,6,7,8] and not fast_mode

            stage1_model = pickle.load(open(f"models/{saved_model_id}/tabpfn_stage1/fold{fold+1}_BlendProperty{target+1}.pkl", "rb"))
            if target == 4:
                # Stage 1 predictions
                stage1_test_preds[:, target] = stage1_model.predict(X_test_org).flatten()
            elif target in [0,1,3,5,9]:
                stage1_test_preds[:, target] = stage1_model.predict(X_test).flatten()
            else:
                stage1_test_preds[:, target] = stage1_model.predict(X_test[:,:index_original]).flatten()

        # ========================================
        # STAGE 2: 
        # ========================================
        print(f"  🚀 Stage 2: Training models with Stage 1 predictions...")

        X_test_stage2 = np.concatenate([X_test, stage1_test_preds], axis=1)

        X_test_stage2_not_extra_cols = np.concatenate([X_test[:,:index_original], stage1_test_preds], axis=1)


        X_test_stage2_og = np.concatenate([X_test_org, stage1_test_preds], axis=1)

        # Train Stage 2 models for each target
        for target in range(n_targets):
            # if target not in [2,6,7,8]:
            #     continue
            print(f"    Target {target + 1}/{n_targets}")
            _log_progress(_log_fh, f"Infer TabPFN Stage 2 (Fold {fold+1} / {N_SPLITS})", target + 1, n_targets)
            
            # Include all Stage 1 predictions
            if target==4:
                X_test_stage2_target = X_test_stage2_og
            elif target in [0,1,3,5,9]:
                X_test_stage2_target = X_test_stage2
            else:
                X_test_stage2_target = X_test_stage2_not_extra_cols

            stage2_model = pickle.load(open(f"models/{saved_model_id}/tabpfn_stage2/fold{fold+1}_BlendProperty{target+1}.pkl", "rb"))

            stage2_test_preds = stage2_model.predict(X_test_stage2_target).flatten()
            test_preds[:, target] += stage2_test_preds / N_SPLITS
        _log_event(_log_fh, f"{{\"ts\":\"{_now_iso()}\",\"stage\":\"tabpfn_stage2_infer\",\"fold\":{fold+1}}}")
        _log_progress(_log_fh, "Infer TabPFN - Folds", fold + 1, N_SPLITS)


    return test_preds

def infer_catboost_ensemble(test_predictions_mlp: np.ndarray,
                            test_predictions_tabpfn: np.ndarray,
                            saved_model_id = "best", fast_mode = False, _log_fh=None) -> np.ndarray:
    """
    Make predictions using the trained CatBoost ensemble models.
    
    Args:
        test_predictions_mlp: Test predictions from MLP models
        test_predictions_tabpfn: Test predictions from TabPFN models
        saved_model_id: ID of saved model files to load
        
    Returns:
        np.ndarray: Final ensemble predictions for all targets
    """
    print("\nINFERRING WITH CATBOOST META-ENSEMBLE...")
    print("-" * 50)
    
    # Path to saved models
    model_dir = Path(f"models/{saved_model_id}/catboost_ensemble/")
    
    if not model_dir.exists():
        raise ValueError(f"Model directory not found: {model_dir}")
    
    # Get the number of samples and targets
    n_test, n_targets = test_predictions_mlp.shape
    
    # Initialize final prediction array
    final_pred = np.zeros((n_test, n_targets))
    
    # Load models and make predictions for each target
    _log_progress(_log_fh, "Infer CatBoost", 0, n_targets)
    for t in range(n_targets):
        target_name = f"BlendProperty{t+1}"
        model_file = model_dir / f"{target_name}.pkl"
        
        print(f"Loading model for {target_name}...")
        
        if not model_file.exists():
            raise ValueError(f"Model file not found: {model_file}")
        
        # Load the model
        with open(model_file, 'rb') as f:
            catboost_model = pickle.load(f)
        
        # Stack test predictions from MLP and TabPFN for this target
        meta_test = np.column_stack([
            test_predictions_mlp[:, t],
            test_predictions_tabpfn[:, t]
        ])
        
        # Make predictions
        final_pred[:, t] = catboost_model.predict(meta_test)
        
        print(f"  Predictions generated for {target_name}")
        _log_event(_log_fh, f"{{\"ts\":\"{_now_iso()}\",\"stage\":\"catboost_infer\",\"target\":\"{target_name}\"}}")
        _log_progress(_log_fh, "Infer CatBoost", t + 1, n_targets)
    
    print(f"\n✅ Generated ensemble predictions for {n_targets} targets")
    print(f"Final prediction shape: {final_pred.shape}")
    
    return final_pred

def infer(test_df: pd.DataFrame, saved_model_id = "best", fast_mode = False, edge_mode = False) -> pd.DataFrame:
    # get mlp preds
    _write_status(saved_model_id, "INFERENCING")
    _log_fh = _open_log(saved_model_id, kind="inference", mode=("edge" if edge_mode else ("fast" if fast_mode else "deep")), clear=True)
    test_mlp_ind = infer_mlp(test_df.copy(), saved_model_id, fast_mode = fast_mode or edge_mode, _log_fh=_log_fh)

    if edge_mode:
        catboost_preds = test_mlp_ind
    
    else:
        # get tabpfn preds
        test_tabpfn = infer_tabpfn(test_df.copy(), saved_model_id, fast_mode = fast_mode, _log_fh=_log_fh)

        # get catboost preds
        catboost_preds = infer_catboost_ensemble(test_mlp_ind, test_tabpfn, saved_model_id, fast_mode = fast_mode, _log_fh=_log_fh)

    # do final clamping
    # Convert numpy array to DataFrame with proper column names
    blend_properties = [f"BlendProperty{i+1}" for i in range(10)]

    catboost_preds_df = pd.DataFrame(catboost_preds, columns=blend_properties)
    
    # Apply clamping
    clamped_preds_df = clamp(catboost_preds_df)
    
    _log_event(_log_fh, f"{{\"ts\":\"{_now_iso()}\",\"event\":\"finish\",\"ok\":true,\"rows\":{len(clamped_preds_df)} }}")
    _log_progress(_log_fh, "Inference", 1, 1)
    _write_status(saved_model_id, "READY")
    return clamped_preds_df


# ====== SHAP for CatBoost meta-ensemble (single row) ======
def _build_meta_features_single(row_mlp: np.ndarray, row_tabpfn: np.ndarray) -> dict:
    meta = {}
    for t in range(len(row_mlp)):
        meta[t] = np.array([[float(row_mlp[t]), float(row_tabpfn[t])]], dtype=np.float32)
    return meta


def compute_catboost_shap_single(row_mlp: np.ndarray, row_tabpfn: np.ndarray, saved_model_id: str) -> dict:
    """Return SHAP package per target for CatBoost meta-ensemble on a single row.
    SHAP explains pre-clamp ensemble output.
    """
    try:
        meta_by_t = _build_meta_features_single(row_mlp, row_tabpfn)
        out = {}
        model_dir = Path(f"models/{saved_model_id}/catboost_ensemble/")
        for t in range(len(row_mlp)):
            target_name = f"BlendProperty{t+1}"
            model_file = model_dir / f"{target_name}.pkl"
            if not model_file.exists():
                out[target_name] = {"shap_unavailable": True}
                continue
            model = pickle.load(open(model_file, 'rb'))
            meta_row = meta_by_t[t]
            pool = Pool(meta_row, label=None, feature_names=["MLP_meta", "TabPFN_meta"])  # 1x2
            shap_arr = model.get_feature_importance(type='ShapValues', data=pool)
            shap_vec = shap_arr[0]
            base = float(shap_vec[-1])
            shap_mlp = float(shap_vec[0])
            shap_tabpfn = float(shap_vec[1]) if len(shap_vec) > 2 else 0.0
            raw_pred = float(base + shap_mlp + shap_tabpfn)
            out[target_name] = {
                "base_value": base,
                "shap": {"mlp": shap_mlp, "tabpfn": shap_tabpfn},
                "raw_pred": raw_pred,
                "check_sum_ok": True
            }
        return out
    except Exception as e:
        return {"error": f"shap_failed with exception {e}"}


def infer_with_shap_single(test_df: pd.DataFrame, saved_model_id = "best", fast_mode = False, edge_mode = False):
    """Infer predictions for a single-row dataframe and return (final_df, shap_payload).
    SHAP payload only for non-edge mode CatBoost meta-ensemble.
    """
    # status + logs (same format as infer)
    _write_status(saved_model_id, "INFERENCING")
    _log_fh = _open_log(saved_model_id, kind="inference", mode=("edge" if edge_mode else ("fast" if fast_mode else "deep")), clear=True)

    # get mlp preds
    test_mlp_ind = infer_mlp(test_df.copy(), saved_model_id, fast_mode = fast_mode or edge_mode, _log_fh=_log_fh)

    shap_payload = {}
    if edge_mode:
        catboost_preds = test_mlp_ind
    else:
        test_tabpfn = infer_tabpfn(test_df.copy(), saved_model_id, fast_mode = fast_mode, _log_fh=_log_fh)
        catboost_preds = infer_catboost_ensemble(test_mlp_ind, test_tabpfn, saved_model_id, fast_mode = fast_mode, _log_fh=_log_fh)
        row_mlp = test_mlp_ind[0]
        row_tabpfn = test_tabpfn[0]
        shap_payload = compute_catboost_shap_single(row_mlp, row_tabpfn, saved_model_id)
        # log a compact shap summary per target
        try:
            for t in range(len(row_mlp)):
                tn = f"BlendProperty{t+1}"
                sp = shap_payload.get(tn, {})
                if sp and not sp.get("shap_unavailable"):
                    mlp_v = float(sp.get("shap", {}).get("mlp", 0))
                    pfn_v = float(sp.get("shap", {}).get("tabpfn", 0))
                    _log_event(_log_fh, f"{{\"ts\":\"{_now_iso()}\",\"stage\":\"shap_catboost\",\"target\":\"{tn}\",\"mlp\":{mlp_v:.6f},\"tabpfn\":{pfn_v:.6f}}}")
        except Exception:
            pass

    blend_properties = [f"BlendProperty{i+1}" for i in range(10)]
    catboost_preds_df = pd.DataFrame(catboost_preds, columns=blend_properties)
    clamped_preds_df = clamp(catboost_preds_df)
    _log_event(_log_fh, f"{{\"ts\":\"{_now_iso()}\",\"event\":\"finish\",\"ok\":true,\"rows\":{len(clamped_preds_df)} }}")
    _log_progress(_log_fh, "Inference (single)", 1, 1)
    _write_status(saved_model_id, "READY")
    return clamped_preds_df, shap_payload


def compute_mlp_gxi_single(test_df: pd.DataFrame, saved_model_id: str) -> dict:
    """Compute Gradient x Input attributions for MLP per-target on a single row.
    Returns per-target mapping of feature -> attribution, plus grouped summaries.
    """
    try:
        # Prepare feature names: use first 55 non-ID columns as in infer_mlp
        cols = [c for c in test_df.columns if c != 'ID']
        feature_names = cols[:55]
        x_np = test_df[feature_names].to_numpy().astype(np.float32)[0]

        N_SPLITS = 5
        index_original = 55
        n_tgt = 10

        per_target = {}
        for t in range(n_tgt):
            gxi_sum = np.zeros(index_original, dtype=np.float32)
            for fold in range(1, N_SPLITS+1):
                model_path = Path(f"models/{saved_model_id}/mlp_ind/fold{fold}_BlendProperty{t+1}.pkl")
                if not model_path.exists():
                    continue
                model = pickle.load(open(model_path, 'rb'))
                model.eval()
                with torch.enable_grad():
                    x = torch.tensor(x_np, dtype=torch.float32).unsqueeze(0)
                    x.requires_grad_(True)
                    model.zero_grad(set_to_none=True)
                    out = model(x)
                    out_scalar = out.view(-1).sum()
                    out_scalar.backward()
                    grad_t = x.grad
                    if grad_t is None:
                        x.retain_grad()
                        model.zero_grad(set_to_none=True)
                        out_scalar = model(x).view(-1).sum()
                        out_scalar.backward()
                        grad_t = x.grad
                    grad = grad_t.detach().cpu().numpy()[0]
                gxi = grad * x_np
                gxi_sum += gxi
            gxi_avg = (gxi_sum / max(1, N_SPLITS)).astype(np.float32)
            per_target[f"BlendProperty{t+1}"] = {fn: float(gxi_avg[i]) for i, fn in enumerate(feature_names)}

        # Group summaries
        fractions = [fn for fn in feature_names if fn.endswith('_fraction')]
        props = [fn for fn in feature_names if '_Property' in fn]
        grouped = { 'fractions': {}, 'top_props': {} }
        for tn, fmap in per_target.items():
            # Fractions as dict
            grouped['fractions'][tn] = { f: float(fmap.get(f, 0.0)) for f in fractions }
            # Top-5 properties by |value|
            top_props = sorted([(f, fmap[f]) for f in props], key=lambda x: -abs(x[1]))[:5]
            grouped['top_props'][tn] = [ { 'feature': f, 'value': float(v) } for f, v in top_props ]

        return { 'per_target': per_target, 'summary': grouped }
    except Exception as e:
        return { 'error': f'mlp_gxi_failed with exception {e}'}


if __name__ == "__main__":
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")

    # Create a subset of test_df with only 10 rows for quick testing
    test_df_subset = test_df.head(10).copy()
    print(f"Created test subset with {len(test_df_subset)} rows")

    # Training models
    # train(train_df, "fast", edge_mode=True, fast_mode=True)
    # if torch.cuda.is_available():
    #     train_tabpfn(train_df, "test", True)
    # else:
    #     train_mlp(train_df, "test", True)


    # Training catboost
    # BLEND_COLS = [f"BlendProperty{i}" for i in range(1, 11)]
    # y_true = train_df[BLEND_COLS].to_numpy()

    # oof_file_mlp = "data/oof/mlp_ind.csv"
    # oof_file_tabpfn = "data/oof/pfn_5.csv"

    # oof_df = pd.read_csv(oof_file_mlp)
    # oof_mlp_preds = oof_df[BLEND_COLS].to_numpy()

    # oof_df = pd.read_csv(oof_file_tabpfn)
    # oof_tabpfn_preds = oof_df[BLEND_COLS].to_numpy()

    # train_catboost_ensemble(oof_mlp_preds, oof_tabpfn_preds, y_true, "test", False)

    # Infering
    data = infer(test_df_subset, "best", edge_mode=False, fast_mode=True)
    import pdb; pdb.set_trace()
