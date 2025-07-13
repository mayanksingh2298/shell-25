import numpy as np
import pandas as pd
from scipy.stats import dirichlet
from sklearn.covariance import LedoitWolf
from pathlib import Path

# Config
N_SYN      = 8_000              # number of synthetic rows
MIN_PART   = 0.02               # min fraction per component
SYN_WEIGHT = 0.20               # for later training (just save as column)
RNG_SEED   = 42
DATA_DIR   = Path(".")       # assume train.csv & test.csv live here
OUT_CSV    = DATA_DIR / "synthetic_blends.csv"

# Helper: sample fractions from Dirichlet, reject if any < MIN_PART, renormalize
# def fit_dirichlet_params(data: np.ndarray) -> np.ndarray:
#     # Use method-of-moments for initial guess, then MLE
#     mean = data.mean(axis=0)
#     var = data.var(axis=0)
#     alpha0 = mean * ((mean * (1 - mean)) / var - 1)
#     # Use scipy's MLE for better fit
#     alpha_mle, _, _ = dirichlet.fit(data, method='mle', floc=0, fscale=1)
#     return np.array(alpha_mle)
def fit_dirichlet_params(data: np.ndarray) -> np.ndarray:
    # Method of moments estimator for Dirichlet parameters
    mean = data.mean(axis=0)
    var = data.var(axis=0)
    mean = np.clip(mean, 1e-6, 1-1e-6)  # avoid division by zero
    var = np.clip(var, 1e-6, None)
    alpha0 = mean * ((mean * (1 - mean)) / var - 1)
    # If any alpha0 is negative or nan, set to a small positive value
    alpha0 = np.where((alpha0 <= 0) | np.isnan(alpha0), 1.0, alpha0)
    return alpha0

def sample_fractions(n: int, alpha: np.ndarray, min_part: float, seed: int) -> np.ndarray:
    np.random.seed(seed)
    samples = []
    while len(samples) < n:
        x = np.random.dirichlet(alpha)
        if np.all(x >= min_part):
            samples.append(x / x.sum())
    return np.array(samples)

def sample_coa(n: int, lw: LedoitWolf, seed: int) -> np.ndarray:
    np.random.seed(seed)
    L = np.linalg.cholesky(lw.covariance_)
    z = np.random.randn(n, L.shape[0])
    return z @ L.T

def main():
    # Load real data
    df = pd.read_csv(DATA_DIR / "train.csv")
    frac_cols  = [f"Component{i}_fraction" for i in range(1, 6)]
    prop_cols  = [f"Component{i}_Property{j}" for i in range(1, 6) for j in range(1,11)]
    target_cols= [f"BlendProperty{j}" for j in range(1,11)]

    # Fit Dirichlet to fractions
    frac_data = df[frac_cols].values
    alpha = fit_dirichlet_params(frac_data)
    print(f"Dirichlet alpha: {alpha}")

    # Fit Gaussian copula to properties
    lw = LedoitWolf().fit(df[prop_cols].values)
    print(f"LedoitWolf covariance shape: {lw.covariance_.shape}")

    # Generate synthetic features
    frac_syn = sample_fractions(N_SYN, alpha, MIN_PART, RNG_SEED)
    coa_syn  = sample_coa(N_SYN, lw, RNG_SEED)

    syn_df   = pd.DataFrame(frac_syn, columns=frac_cols)
    syn_df[prop_cols] = coa_syn

    # Fill BlendProperty* columns with NaN (or zeros if you prefer)
    for col in target_cols:
        syn_df[col] = np.nan

    # syn_df["synthetic_weight"] = SYN_WEIGHT

    # Save with identical column order as train.csv plus synthetic_weight
    cols_in_order = frac_cols + prop_cols + target_cols
    syn_df.to_csv(OUT_CSV, index=False, columns=cols_in_order)
    print(f"Saved {OUT_CSV} with shape {syn_df.shape}")

    # Sanity stats
    print("\nSanity stats:")
    print("Mean fraction per component:", syn_df[frac_cols].mean().values)
    print("Std fraction per component:", syn_df[frac_cols].std().values)
    print("Sample correlation (first 5x5):\n", np.corrcoef(syn_df[prop_cols].values[:,:5].T))

if __name__ == "__main__":
    main()