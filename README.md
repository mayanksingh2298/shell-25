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
using XGB + RF + ET + SVR + CAT + MLP + Redlich-Kister  A0 (200 K fold)-> ???


[removing original properties and keeping fractional properties]
using only CAT + MLP + Redlich-Kister  A0 -> 87.08
using XGB + RF + ET + SVR + CAT + MLP + Redlich-Kister  A0 -> 87.61
using XGB + RF + ET + SVR + CAT + MLP + Redlich-Kister  A0 (200 K fold)-> TBD

---- Done ----
can models handle categorical vs numerical features?

3. exponentiate all values and then finally take log (TRANSFORMATION)

Different models for each target?

ML layer over catboost?

4. Analysis of prop values in a sheet

5. look at chatgpt researches

4. advanced feature engineering:
    read up feature engineering for blended jet fuels

5. Look up catboost finetuning guide

7. Improve MLP hyperparams or whatever

4. Think about clamping to 0?

5. stacking 5 different catboosters (different seeds)

