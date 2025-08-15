TODOS:
- final UI sexify
- complete ppt

- make demo
- embed ppt and demo in website
- deploy


# Ideas for ppt
- frameworks etc. used
- quick architecture of the final solution: 5 fold CV, feature engineering, 2 stage tabpfn and mlp, catboost
- explain in brief, what is transformer, attention, tabpfn why it helps specifically, it makes different mistakes than mlp thats why ensemble
- explain data statistics; r coefficient etc, why are the difficult targets; avg validation mape on each. correlations between targets; basically all the advanced statistical analysis stuff.
- explain other advanced and magical stuff I tried like:
    - why i thought solution 5 is stock component and robust_cv using that
    - dirchlet data augmentation since data was around normalized already; student teacher training
    - CNN and why they would help (thay hackathon thing towards the end i did)
    - physical features: all the blend things; especially Redlich-Kister; entropy; clr fractions;
    - removing anomalies
    - trying various loss functions to improve learning; rmse mape mae weighted
    - binning to treat regression as a classification problem
- Something around:
    How easily can your solution be implemented and how effective will it be?
    Extent of Scalability/Usability
- Training time; inference time
    training loss and validation loss graphs.
- heatmaps; shap values etc 
    - around what affects each property the most.