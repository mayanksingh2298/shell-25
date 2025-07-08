Here’s a ready-to-paste Cursor prompt.
Drop it into the chat palette (⇧⌘ P ➜ “Ask Cursor”) and Cursor will scaffold the file end-to-end.
Create a new Python file called  make_synthetic_blends.py  at the project root.

Goal  
- Generate 8 000 synthetic blend rows that match the statistical structure of train.csv (5 fraction columns + 50 z-scored component-property columns).  
- Pseudo-label those rows with my already-trained CatBoost model best_cat.cbm.  
- Save the result as  synthetic_blends.csv  with the SAME column order as train.csv plus the 10 predicted BlendProperty* targets.

Details & steps  
1. **Imports**  
   numpy, pandas, scipy.stats.dirichlet, sklearn.covariance.LedoitWolf, catboost.CatBoostRegressor, pathlib.

2. **Config**  
   ```python
   N_SYN      = 8_000              # number of synthetic rows  
   MIN_PART   = 0.02               # min fraction per component  
   SYN_WEIGHT = 0.20               # for later training (just save as column)
   RNG_SEED   = 42
   DATA_DIR   = Path("data")       # assume train.csv & test.csv live here
   MODEL_PATH = Path("models/best_cat.cbm")
   OUT_CSV    = DATA_DIR / "synthetic_blends.csv"
Load real data
df   = pd.read_csv(DATA_DIR / "train.csv")
frac_cols  = [f"Component{i}_fraction" for i in range(1, 6)]
prop_cols  = [f"Component{i}_Property{j}" for i in range(1, 6) for j in range(1,11)]
target_cols= [f"BlendProperty{j}" for j in range(1,11)]
Fit Dirichlet(α) to the 5 fractions using method-of-moments (scipy.stats.dirichlet.mle).
– Define a helper sample_fractions(n) that rejects any row with a component < MIN_PART and renormalises.
Fit Gaussian-copula to the 50 property columns
lw  = LedoitWolf().fit(df[prop_cols].values)
L   = np.linalg.cholesky(lw.covariance_)     # 50×50
def sample_coa(n):
    z = np.random.randn(n, 50)
    return z @ L.T
Generate synthetic features
np.random.seed(RNG_SEED)
frac_syn = sample_fractions(N_SYN)
coa_syn  = sample_coa(N_SYN)
syn_df   = pd.DataFrame(frac_syn, columns=frac_cols)
syn_df[prop_cols] = coa_syn
Featurise exactly as in feature_engineering.py
– Import your existing featurise(df) function; apply it to syn_df.
Load best CatBoost model
cat = CatBoostRegressor().load_model(MODEL_PATH)
preds = cat.predict(featurise(syn_df))       # shape (N_SYN, 10)
syn_df[target_cols] = preds
syn_df["synthetic_weight"] = SYN_WEIGHT
Save CSV with the identical column order:
cols_in_order = frac_cols + prop_cols + target_cols + ["synthetic_weight"]
syn_df.to_csv(OUT_CSV, index=False, columns=cols_in_order)
CLI entry-point
Add
if __name__ == "__main__":
    main()
so I can run
python make_synthetic_blends.py
Bonus (optional, low priority)
Log shapes and a few sanity stats (mean fraction per component, correlation check on a sample) to stdout.
Wrap the Dirichlet/Cholesky samplers in deterministic functions that take the RNG_SEED.
The script must run end-to-end with only pandas, numpy, scipy, scikit-learn, catboost—no other deps. Use type hints where helpful and keep functions small so I can unit-test later.

**How it helps**

* Cursor will scaffold the whole file (imports, config, helpers, `main()`).
* The Dirichlet + Gaussian-copula logic exactly follows the evidence-backed pipeline we discussed.
* The predicted targets come straight from your trusted CatBoost model, ready for low-weight self-training or leaderboard submission.

Copy the prompt, run it in Cursor, then call:

```bash
python make_synthetic_blends.py
head -3 data/synthetic_blends.csv
to verify the new dataset.