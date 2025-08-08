TODOS:
- add live blend feature
- add shap / explainability in catboost, mlp and tabpfn
- Add LLM copilot to data analysis tab and inference / Live blend tab
- complete ppt
- sexify UI like graphs of losses


# Ideas for application
- run at a100 gpu
- deploy at: bobtheblender.fit
- should have a demo video playing.
- should have a link that shows the pptx
- simple how to and architecture diagram with a link to complete ppt for mode details
- the final model should be saved already for easy inference
- ability to train a custom model.
- ability to do inference using whichever model.
    - fast inference with only 1 fold
    - Live “Blend Lab”: change the fraction of input and see the new result instantly
    - Confidence ribbons
    - Interactive SHAP heat-map per row: Hovering explains which base component drove each property—rarely shown in hackathons
    - LLM integration: “What happens if I cut Component-C by 5 %?” — answers in plain English with charts.
- ability to import and export csv
- somehow how can we run this on an edge device
    - fast mode: only uses mlp for edge devices


# Ideas for ppt
- should have a link to demo video
- should have a link which takes to the application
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