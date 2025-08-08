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
XGB + LGB + CAT + MLP + ind MLP (with mlp bugfix) + PFM -> ridge 8 -> Clamp schedule based on above -> 95.47 

CAT(real) + MLP + ind MLP (with mlp bugfix) + PFM -> t3,4,6,7,8 (0.1 clamp, ridge 15) -> 95.23 

fix the rows to clamp comparing our previous bests for each targets (in clamp_fixed.py)

PFM -> clamp_fixed -> 95.53

PFM (2 stage)  -> clamp_fixed -> 95.60

CAT(real) + MLP + ind MLP (with mlp bugfix) + PFM (2stage) -> ridge 0.01, clamp fixed -> 96.01 

ind MLP (with mlp bugfix) + PFM (2stage) -> ridge 0, clamp fixed -> 96.07

ind MLP (with mlp bugfix) + PFM (2stage) (kfold 20) -> ridge 0, clamp fixed -> 96.11
ind MLP (with mlp bugfix) + PFM (2stage) (kfold 40) -> ridge 0, clamp fixed -> 96.12
ind MLP (with mlp bugfix) + PFM (2stage) (kfold 200) -> ridge 0, clamp fixed -> 96.13

ind MLP (with mlp bugfix) + PFM (2stage;tgt4 og ft) -> ridge 0, clamp fixed -> 96.18
ind MLP (with mlp bugfix) + PFM (2stage;tgt4 og ft;adding features to other cols) -> ridge 0, clamp fixed -> 96.22
ind MLP (with mlp bugfix) + PFM (2stage;tgt4 og ft;adding features to other cols)(kfold 20) -> ridge 0, clamp fixed -> 96.248

ind MLP (with mlp bugfix) + PFM (2stage;tgt4 og ft;adding features to other cols)(kfold 20)(bags135) -> ridge 0, clamp fixed -> 96.281

ind MLP (with mlp bugfix) + PFM (2stage;tgt4ogft;adding features to other cols)(bag1_fold5,bags3,5_folds20) -> ridge 0, clamp fixed -> 96.300

ind MLP (with mlp bugfix) + PFM (2stage;tgt4ogft;adding features to other cols)(bag1_fold5,bags3,5_folds20) -> ridge 0, clamp fixed + t8 0.125 clamp -> 96.518

add class weights during ridging
ind MLP (with mlp bugfix) + PFM (2stage;tgt4ogft;adding features to other cols)(bag1_fold5,bags3,5_folds20) -> ridge 0 (with 1/ mod y class weights), clamp fixed -> 96.336
ind MLP (with mlp bugfix) + PFM (2stage;tgt4ogft;adding features to other cols)(bag1_fold5,bags3,5_folds20) -> ridge 0 (with 1/ mod y class weights), clamp fixed + t8 0.125 clamp + mlp(0,5) special -> 96.547

ind MLP (with mlp bugfix) + PFM (2stage;tgt4ogft;adding features to other cols; tabtunedcv5) -> ridge 0 (with 1/ mod y class weights), clamp fixed + t8 0.12 clamp + mlp(0,5) special -> 96.751
ind MLP (with mlp bugfix) + PFM (2stage;tgt4ogft;adding features to other cols; tabtunedcv5) -> cat_7_20k (with 1/ mod y class weights), clamp fixed + t8 0.12 clamp + mlp(0,5) special -> 96.812


t1 0.02 clamp
t2 0.02 clamp

-------
python solution_ft.py
python solution_robust_cv.py

use_ridge = False
catboost 20k, 7 depth
python ridge.py
python clamp_fixed.py
cp submission_clamped_fixed.csv submission.csv
python clamp.py 0.12 8
cp submission_clamped.csv submission.csv
python clamp.py 0.02 1,2

[for final deployment; since i cant do a fixed clamp strategy; im trying my best]
t0 -> 0.05
t1 -> 0.02
t2 -> 0.02
t3 -> 0.055
t4 -> 0.025
t5 -> 0
t6 -> 0.09
t7 -> 0.08
t8 -> 0.12
t9 -> 0


- targets hard: 6, 7, 8, 2, 4 (0 indexing) (cat,ind_mlp,pfn,autogluon)
t    2                         4                           6                            7                            8
f1   0.38,0.32,0.18,0.22       0.33,0.67,0.12,0.24         0.38,0.32,0.18,0.23          0.27,0.20,0.18,0.14          0.38,0.41,0.22,0.30
f2   0.49,0.42,0.27,0.30       0.18,0.65,0.04,0.11         0.47,0.37,0.27,0.29          0.35,0.22,0.19,0.17          0.65,0.49,0.29,0.38      
f3   0.28,0.27,0.15,0.13       0.24,0.84,0.08,0.18         0.26,0.23,0.15,0.18          0.32,0.17,0.15,0.15          0.42,0.41,0.24,0.30    
f4   0.38,0.27,0.15,0.19       0.14,0.55,0.03,0.08         0.35,0.25,0.16,0.20          0.41,0.28,0.26,0.20          0.44,0.39,0.21,0.26
f5   0.44,0.43,0.16,0.22       0.17,0.62,0.03,0.10         0.40,0.32,0.17,0.21          0.35,0.18,0.20,0.16          0.42,0.44,0.24,???   


- targets  (0 indexing) (mlp_ind)
t   0**     1*      2       3**     4       5**     6       7*      8       9**
f1  1.95%   3.43%   33.17%  5.28%   67.63%  2.14%   30.74%  19.01%  41.51%  2.73%
f2  2.11%   3.49%   40.96%  4.61%   70.68%  2.52%   36.87%  22.65%  47.45%  3.26%       
f3  2.22%   3.73%   25.27%  4.63%   85.93%  1.96%   24.39%  18.12%  42.30%  3.37%     
f4  2.12%   3.37%   27.83%  4.19%   55.27%  1.74%   27.10%  27.52%  40.75%  2.86%
f5  2.33%   4.46%   40.54%  5.83%   64.20%  2.71%   34.13%  18.45%  44.00%  2.93%


- targets  (0 indexing) (mlp_ind best tuned)
t   0**     1*      2       3**     4       5**     6       7*      8       9**
f1  1.95%   3.43%   27.11%  4.95%   43.34%  1.09%   28.51%  17.68%  39.68%  2.73%
f2  2.11%   3.49%   33.91%  4.86%   38.04%  1.29%   33.57%  19.17%  45.68%  3.26%       
f3  2.22%   3.73%   24.95%  3.98%   68.92%  0.09%   22.27%  25.77%  41.87%  3.37%     
f4  2.12%   3.37%   23.73%  4.31%   31.90%  0.09%   22.25%  23.23%  36.44%  2.86%
f5  2.33%   4.46%   35.32%  5.30%   40.46%  1.19%   29.91%  17.62%  36.63%  2.93%

- targets  (0 indexing) (pfn 5)
t   0**     1*      2       3**     4       5**     6       7*      8       9**
f1  3.29%   3.06%   17.42%  3.74%   3.05%   2.85%   17.95%  12.00%  22.44%  2.66%
f2  3.13%   4.08%   26.22%  3.66%   3.26%   3.16%   26.86%  17.78%  27.84%  4.08%
f3  3.32%   3.74%   14.60%  3.20%   4.08%   2.74%   14.02%  14.57%  23.91%  5.03%     
f4  2.98%   3.94%   14.83%  3.22%   2.15%   2.20%   15.45%  23.77%  19.28%  3.98%
f5  3.35%   4.84%   15.62%  3.97%   2.30%   3.10%   15.23%  18.41%  23.05%  3.63%




TODOS:

----- try hard -----
- transformer HARD ft engineering
    - autotab experiments

- check mlp v/s cat preds v/s ensemble preds (to see why clamping is helping so much)
    - Heat map of oof predictions
    - Manually try the best ensemble out of all preds
    - better ensemble techniques
    - think about clamping only when underconfident!
    - DO FINAL CLAMPING EXPERIMENTS FOR EACH TARGET
        - looking at clamp fixed

