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

---- Done ----

3. How can I use optuna to search hyperparameters?



4. Think about clamping to 0?