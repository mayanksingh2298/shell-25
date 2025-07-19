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

XGB + LGB + CAT + MLP + ind MLP (with mlp bugfix) + PFM -> t3,4,6,7,8 (0.095 clamp) -> 95.17

XGB + LGB + CAT + MLP + ind MLP (with mlp bugfix) + PFM -> t3,4,6,7,8 (0.1 clamp, ridge 8) -> 95.218 

XGB + LGB + CAT + MLP + ind MLP (with mlp bugfix) + PFM -> ridge 8 -> t4(0.035 clamp) -> t3,6,7,8 (0.1 clamp ) -> 95.344 

(t8 best is also 0.1)
(t6 best is also 0.1)
t4(0.035 clamp)
(t7 0.09)
(t3 0.07)
(t0 0.04)
(t1 no clamp)
(t2 no clamp)
(t9 no clamp)
(t5 no clamp)
^ Following above clamping schedule
XGB + LGB + CAT + MLP + ind MLP (with mlp bugfix) + PFM -> ridge 8 -> Clamp schedule based on above -> 95.47 (BEST YET)

CAT(real) + MLP + ind MLP (with mlp bugfix) + PFM -> t3,4,6,7,8 (0.1 clamp, ridge 15) -> 95.23 (setting this as new base now) 



- targets hard: 6, 7, 8, 2, 4 (0 indexing) (cat,ind_mlp,pfn,autogluon)
t    2                         4                           6                            7                            8
f1   0.38,0.32,0.18,0.22       0.33,0.67,0.12,0.24         0.38,0.32,0.18,0.23          0.27,0.20,0.18,0.14          0.38,0.41,0.22,0.30
f2   0.49,0.42,0.27,0.30       0.18,0.65,0.04,0.11         0.47,0.37,0.27,0.29          0.35,0.22,0.19,0.17          0.65,0.49,0.29,0.38      
f3   0.28,0.27,0.15,0.13       0.24,0.84,0.08,0.18         0.26,0.23,0.15,0.18          0.32,0.17,0.15,0.15          0.42,0.41,0.24,0.30    
f4   0.38,0.27,0.15,0.19       0.14,0.55,0.03,0.08         0.35,0.25,0.16,0.20          0.41,0.28,0.26,0.20          0.44,0.39,0.21,0.26
f5   0.44,0.43,0.16       0.17,0.62,0.03         0.40,0.32,0.17          0.35,0.18,0.20          0.42,0.44,0.24   


BUGS:
- I was using xgb predictions as cat predictions

TODOS:
- update autogluon scores above

- test new cat predictions - ridging experiments again
    - if this doesn't help remove cat from original ridging because clearly that was noisy


- autogluon, 
    - [running] for 1 hour search
    - do ridge experiments (what to include and what not)
        - only autogluon
        - og ensemble + autogluon
        - pfm + autogluon

- !!! 2 stage where 2nd stage looks at predictions of all targets of first stage!!!

- CV folds on each comp fractions

- other ensemblers?

- check mlp v/s cat preds v/s ensemble preds (to see why clamping is helping so much)
    - Heat map of oof predictions
    - Manually try the best ensemble out of all preds
    - better ensemble techniques
    - think about clamping only when underconfident!

[FINAL LATER]
4. Think about clamping to 0? [think about clamping only when underconfident!]
    clamping (< 0.1) adds 3 points in final score. think about clamping only when underconfident!
    clamping for each target separately

---
