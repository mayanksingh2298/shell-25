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

using only CAT -> 
using only CAT + MLP + XGB  -> 82.32



---- Done ----

2. optimize for MAPE and not MAE

3. optimize for MSE or wMSE

5. Add more diverse models:
    Model diversity: All your tree models are quite similar - add more diverse models (SVR, Random Forest, etc.)

3. How can I use optuna to search hyperparameters?

4. advanced feature engineering:
    A. Feature Engineering (Highest Impact)
    Your current physics features are basic. Add more sophisticated ones:
    Cross-component interactions: Product features between different components
    Polynomial features: Squares, cubes of fractions and properties
    Ratio features: Property ratios between components
    Component dominance features: Which component has highest/lowest fraction
    Component property statistics: Min, max, std dev across components per property



6. Improve stacking model: Ridge might not be optimal



4. Think about clamping to 0?