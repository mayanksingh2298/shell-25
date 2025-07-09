# TODOs
1. what is happening?
2. What are the hyperparameters here?


Expts:
1. run pyod outlier finder -> exclude those examples -> get score again -> REMOVING OUTLIERS DOESN'T HELP
2. remove mlp and see



is_mlp_enabled, remove_anomalies, add_physics_feats | K-fold split = 2 
false, false, false -> 55.6
true, false, false -> 63.36

true, false, true -> 68.55177
true, true, true -> 67.16

K fold 5
true, false, true (using mae)-> 79.6
true, false, true (using mae) kfold 10 -> 81.1
true, false, true (using MSE) -> 82.15
true, false, true (using wMSE) -> 81.82, 

[physical features are alway on now and anomalies are off, K CV=5]

using only CAT -> bad
using only CAT + MLP + XGB  -> 82.32
using only CAT + MLP -> 84.27
using only CAT + MLP -> 86.51 (100 K fold)

using only CAT + MLP + Redlich-Kister  A0 -> 85.93
using XGB + RF + ET + SVR + CAT + MLP + Redlich-Kister  A0 -> 86.66
using XGB + RF + ET + SVR + CAT + MLP + Redlich-Kister  A0 (200 K fold)-> 85.71


[removing original properties and keeping fractional properties]
using only CAT + MLP + Redlich-Kister  A0 -> 87.08
using only CAT + MLP + Redlich-Kister  A0 (100 K Fold) -> 86.4
using XGB + RF + ET + SVR + CAT + MLP + Redlich-Kister  A0 -> 87.61
using XGB + RF + ET + SVR + CAT + MLP + Redlich-Kister  A0 (100 K fold)-> 86.04

[0.1 clamping]
[removing original properties and keeping fractional properties]
[clr fractions]
using only CAT + MLP + Redlich-Kister  A0 -> 90.61
using XGB + RF + ET + SVR + CAT + MLP + Redlich-Kister  A0 -> 91.184

using only CAT(monotone (0,0,0,1,0)) + MLP + Redlich-Kister  A0 -> 91.63

using XGB + RF + ET + SVR + CAT(monotone (0,0,0,1,0)) + MLP + Redlich-Kister  A0 -> 91.96

[0.076 clamping]
using XGB + RF + ET + SVR + CAT(monotone (0,0,0,1,0)) + MLP + Redlich-Kister  A0 -> 92.214

---- Done ----
Residual boosting:
2 Residual cascade (baseline + CatBoost on errors)
2.1 Why it’s a natural fit
You already know physical linear mixing rules:
They’re wrong in detail but capture 70-80 % of the signal.
2.2 Implementation
# Stage 1: physics baseline
y_phys = (X_frac.values[:,:,None] *
          X_prop.values.reshape(n,-1,10)).sum(1)   # shape n×10
resid  = y_train - y_phys

# Stage 2: CatBoost on residuals (no monotone constraint needed)
cat_resid = CatBoostRegressor(depth=6, loss_function='RMSE')
cat_resid.fit(X_train_featurised, resid)

# final prediction
y_pred = y_phys_test + cat_resid.predict(X_test_featurised)





multi class output: They also show high correlation between targets. HOW TO USE THIS INFORMATION.
- train in order and correleated targets get input from previous

"Tried a bunch of models, but LightGBM gave me the best starting score. Then did some feature engineering (non-linear combos + blend-inspired stuff) which pushed me to ~0.79. After that, tried ANN :small improvement. Then moved to Transformer models (XYZ) then it improve more"
FT-Transformer

Synthethic blends

Different models for each target?

ML layer over catboost?

Instead of solving regressin; what other smaller problem can i solve?

4. Analysis of prop values in a sheet

5. look at chatgpt researches: Find me all relevant researches for optimizing this...

5. Look up catboost finetuning guide

7. Improve MLP hyperparams or whatever

4. Think about clamping to 0?
    clamping (< 0.1) adds 3 points in final score. think about clamping only when underconfident!

5. stacking 5 different catboosters (different seeds)
