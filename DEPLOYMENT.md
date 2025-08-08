TODOS:
- Add LLM copilot to data analysis tab and inference / Live blend tab


- panes: Home
            Data Analysis
            Inference
            Blend Lab
            Training
            Reports
            Models & Registry
            Settings

- Data Analysis
Tabs: Overview, Distributions, Correlations, Difficult Targets, Global Importance, Clamping Impact
Components: DatasetStatsCard, DistributionPlot, CorrelationHeatmap, TargetDifficultyBadges, GlobalFeatureImportanceHeatmap, ClampingImpactBar
Copilot mini prompt for questions on stats

- Inference (explainability embedded)
Left column
CsvUpload (template, schema check)
InferenceOptions (Full/Fast/Edge; spec profile select; clamp visibility)
RunInferenceButton + JobStatus
Optional “Quick What‑If” mini blend (sliders + predict) with deep-link to Blend Lab
Main area
PredictionsTable (ID, 10 properties, spec flags, uncertainty, clamp badge)
LiveMetricsPanel (latency, queue) and streaming progress
Right side drawer: ExplainDrawer (opens from row action or hotkey)
Row context selector (current selection)
Tabs:
CatBoost SHAP: ShapBar, ShapHeatmap, top-k features, feature-grouping (fractions, weighted stats, component props)
TabPFN explain: permutation importance and local surrogate summary; clearly labeled “approximate”
MLP explain: gradient saliency/Integrated Gradients (top features), optional input-occlusion
Target selector (t1..t10)
“Add to PDF” and “Generate PDF” buttons (single-row or multi-row explain reports)
Exports: CSV/XLSX, “Generate batch PDF summary”
Copilot inline: summarize batch, find spec failures, ask “why this row failed t8?”

- Blend Lab (explainability embedded)
Left
FractionSliders (sum to 1; lock/normalize; presets)
Optional ComponentPropsPanel (override component property values)
PredictModeToggle (compare MLP/TabPFN/Ensemble)
Main
PropertiesCardGrid
Each property tile: value, ribbon CI (disagreement/bootstraps), spec badge, clamp badge
Inline “Explain” button per property opens ExplainPanel inline beneath the grid (or as right drawer if pref)
SensitivityExplorer (sweep one fraction; PDP-like; overlay ribbons)
SaveScenario / OpenScenario deep links; “Generate Scenario PDF”
Explain panel (inline or drawer)
Same tabs and visuals as Inference, scoped to current scenario
“Compare modes” toggle to show SHAP/importance deltas between models
Copilot dock
Natural language “Change Component 3 by 5%” → applies + re-runs + narrates
“Meet t3 in [0.07,0.09] minimizing t8” → runs constrained search and explains trade-offs

- Training
TrainingForm (select models, folds, fast/edge)
JobsList with controls
TrainingLiveCharts (loss/val MAPE per target; streamed)
LogsConsole
ArtifactsPanel (download, promote to default)
Reports
Generated PDFs: inference batch, per-row explain, scenario reports; filters + download/share
Models & Registry
Cards per saved_model_id: folds, date, MAPE per target, size, device support; set default/rollback/delete
Settings
Spec profiles, clamp display options, performance defaults, API token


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