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

using only CAT + MLP + Redlich-Kister -> goes bad (trying catboose optim)






---- Done ----
4. advanced feature engineering:
    A. Feature Engineering (Highest Impact)
    Your current physics features are basic. Add more sophisticated ones:
    Cross-component interactions: Product features between different components
    Polynomial features: Squares, cubes of fractions and properties
    Ratio features: Property ratios between components
    Component dominance features: Which component has highest/lowest fraction
    Component property statistics: Min, max, std dev across components per property

    Reilerg's something in chatgpt covo

5. Look up catboost finetuning guide

6. Optuma hyp finetuning to use cross validation



4. Think about clamping to 0?