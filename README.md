1. run pyod outlier finder -> exclude those examples -> get score again -> REMOVING OUTLIERS DOESN'T HELP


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


**** [removing original properties and keeping fractional properties]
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

**** [0.076 clamping]
using only CAT(monotone (0,0,0,1,0)) + MLP + Redlich-Kister  A0 -> 90.79 (interesting that 0.1 clamping works better lol; it could mean use 0.076 clamping when with all models)
using XGB + RF + ET + SVR + CAT(monotone (0,0,0,1,0)) + MLP + Redlich-Kister  A0 -> 92.214
using XGB + RF + ET + SVR + CAT(monotone (0,0,0,1,0)) + MLP + Redlich-Kister  A0 [fold 20]-> 92.24


**** [use ridge alpha = 0.01]
using only CAT + MLP + Redlich-Kister  A0 -> 90.76 (learning is to use low ridge only with all models else using 1 ridge)
using XGB + RF + ET + SVR + CAT(monotone (0,0,0,1,0)) + MLP + Redlich-Kister  A0 -> 92.23
using XGB + RF + ET + SVR + CAT(monotone (0,0,0,1,0)) + MLP + Redlich-Kister  A0 [fold 20]-> 92.31


***** [use ridge, clamp = 1, 0.1 (when only mlp and cat)]
using only CAT(monotone (0,0,0,1,0)) + MLP + Redlich-Kister  A0 (with fraction spread features) -> 91.2

***** setting clamp to -1 (will set final clamp later) ****
using XGB + RF + ET + SVR + CAT(monotone (0,0,0,1,0)) + MLP + Redlich-Kister  A0 -> 87.30


------ 93+ club -----
XGB + RF + ET + SVR + CAT + MLP -> 85.40 -> 0.083 clamp -> 93.41
XGB + RF + ET + SVR + CAT + MLP -> 85.40 [20 fold]-> 0.088 clamp -> 93.49

XGB + RF + ET + SVR + CAT + MLP + ind MLP -> 88.33 -> 0.065 clamp -> 94.24

XGB + RF + ET + SVR + CAT + MLP + ind MLP [20 fold]-> 90.16 -> 0.05 clamp -> 94.52

XGB + RF + ET + SVR + CAT + MLP + ind MLP (with mlp bugfix) -> 88.184 -> 0.065 clamp -> 94.28

ridge_alpha 10
XGB + RF + ET + SVR + CAT + MLP + ind MLP (with mlp bugfix) + PFM -> 88.12 -> 0.098 clamp -> 94.528
XGB + SVR + CAT + MLP + ind MLP (with mlp bugfix) + PFM -> xxx -> 0.098 clamp -> 94.617

XGB + LGB + CAT + MLP + ind MLP (with mlp bugfix) + PFM -> xxx -> 0.095 clamp -> 94.733

XGB + LGB + CAT + MLP + ind MLP (with mlp bugfix) + PFM [20 fold]-> 88.849 -> 0.095 clamp -> gives bad

XGB + LGB + CAT + MLP + ind MLP (with mlp bugfix) + PFM (tgt4 special) -> 
    no clamp = 88.20249
    t0
        0.1 = 88.07
    t1
        0.1 = 88.06
    t2
        0.1 = 88.16
    t3 
        0.1 = 88.24
    t4 
        0.1 = 89.45
    t5 
        0.1 = 88.09
    t6
        0.1 = 88.809
    t7
        0.1 = 88.56
    t8
        0.1 = 92.83   |  0.095 = 92.84
    t9
        0.1 = 88.08
    t3,4,6,7,8
        0.095 = 95.14

XGB + LGB + CAT + MLP + ind MLP (with mlp bugfix) + PFM -> t3,4,6,7,8 (0.095 clamp) -> 95.17 (BEST YET)

EXPTS:
a100: training on best code with 5 folds but using old CVs (non stratified and with val having big nums)

TODOS:
- try simple cnn
    - try nn layer and then cnn
    https://medium.com/spikelab/convolutional-neural-networks-on-tabular-datasets-part-1-4abdd67795b6 

- 2 stage NN: feed predictions from stage 1 nn + raw features into another nn

- autogluon, h2o, flaml
    - try to use autogluon with mape val metric

- check mlp v/s cat preds v/s ensemble preds (to see why clamping is helping so much)
    - Heat map of oof predictions
    - Manually try the best ensemble out of all preds
    - better ensemble techniques
    - think about clamping only when underconfident!

- feature engineering and hyperparametes
     - check logs to see which one is worse
        - targets hard: 6, 7, 8, 2, 4 (0 indexing)
        - difficult_targets.md
        - grid search for ind mlp hyps
    - ml: 
        - multiply with fracs or not
        - loss weighted or not
        - lr
        - 64 or 64,32 or 128
        - dropout 0.1 or 0.2 

    - cat also anything?


[FINAL LATER]
4. Think about clamping to 0? [think about clamping only when underconfident!]
    clamping (< 0.1) adds 3 points in final score. think about clamping only when underconfident!
    clamping for each target separately

5. stacking 5 different catboosters (different seeds)