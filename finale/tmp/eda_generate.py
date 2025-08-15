import os
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd

# Optional/interactive viz
try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except Exception:
    HAS_PLOTLY = False

# Static fallback
try:
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False

from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_percentage_error


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PNG_DIR = OUT_DIR / "eda_outputs"
OUT_PNG_DIR.mkdir(parents=True, exist_ok=True)


def columns_by_role(df: pd.DataFrame) -> dict:
    frac_cols = [c for c in df.columns if c.endswith("_fraction")] or list(df.columns[:5])
    target_cols = [c for c in df.columns if str(c).startswith("BlendProperty")]
    prop_cols = [c for c in df.columns if ("_Property" in str(c)) and (c not in target_cols)]
    feature_cols = [c for c in df.columns if c not in target_cols]
    return {
        "fractions": frac_cols,
        "targets": target_cols,
        "properties": prop_cols,
        "features": feature_cols,
    }


def ridge_baseline_mape(df: pd.DataFrame, feature_cols: list, target_cols: list) -> dict:
    X = df[feature_cols].to_numpy()
    out = {}
    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    for t in target_cols:
        y = df[t].to_numpy()
        scores = []
        for tr, va in kf.split(X):
            model = Ridge(alpha=1.0)
            model.fit(X[tr], y[tr])
            pred = model.predict(X[va])
            score = float(mean_absolute_percentage_error(np.abs(y[va]) + 1e-12, np.abs(pred) + 1e-12))
            scores.append(score)
        out[t] = float(np.mean(scores))
    return out


def frac_target_correlation(df: pd.DataFrame, frac_cols: list, target_cols: list) -> pd.DataFrame:
    cols = frac_cols + target_cols
    corr = df[cols].corr().loc[frac_cols, target_cols]
    return corr


def build_plotly_report(df: pd.DataFrame, roles: dict, out_html: Path) -> None:
    sections = []

    # 0) Overview cards
    stats = {
        "Rows": int(df.shape[0]),
        "Columns": int(df.shape[1]),
        "Targets": len(roles["targets"]),
        "Fractions": len(roles["fractions"]),
        "Missing %": float(df.isna().mean().mean() * 100.0),
    }
    overview_html = """
    <div style="display:flex;flex-wrap:wrap;gap:12px;margin:12px 0;">
    {cards}
    </div>
    """.format(
        cards="".join(
            [
                f"<div style='flex:1 1 140px;border:1px solid #eee;border-radius:8px;padding:12px;background:#fafafa;'><div style='font-size:12px;color:#666'>{k}</div><div style='font-size:20px;font-weight:600'>{(f'{v:.2f}%' if isinstance(v,float) and 'Missing' in k else v)}</div></div>"
                for k, v in stats.items()
            ]
        )
    )
    sections.append(overview_html)

    # 1) Fraction histograms
    try:
        fig_frac = make_subplots(rows=1, cols=len(roles["fractions"]), subplot_titles=roles["fractions"])
        for i, c in enumerate(roles["fractions"], start=1):
            hist = go.Histogram(x=df[c], nbinsx=40, name=c, marker_color="#3b82f6", opacity=0.8)
            fig_frac.add_trace(hist, row=1, col=i)
        fig_frac.update_layout(height=360, showlegend=False, title_text="Component Fractions — Distribution")
        sections.append(fig_frac.to_html(full_html=False, include_plotlyjs='cdn'))
    except Exception as e:
        sections.append(f"<pre>Fraction histograms failed: {e}</pre>")

    # 2) Target histograms (grid by 10 per row)
    try:
        tgt = roles["targets"]
        cols = min(5, max(1, len(tgt)))
        rows = math.ceil(len(tgt) / cols)
        fig_t = make_subplots(rows=rows, cols=cols, subplot_titles=tgt)
        r = c = 1
        for name in tgt:
            fig_t.add_trace(go.Histogram(x=df[name], nbinsx=40, marker_color="#10b981", opacity=0.85), row=r, col=c)
            c += 1
            if c > cols:
                c = 1
                r += 1
        fig_t.update_layout(height=360 + 220 * (rows - 1), showlegend=False, title_text="Targets — Distribution")
        sections.append(fig_t.to_html(full_html=False, include_plotlyjs=False))
    except Exception as e:
        sections.append(f"<pre>Target histograms failed: {e}</pre>")

    # 3) Target correlation heatmap
    try:
        cmat = df[roles["targets"]].corr()
        fig_corr = px.imshow(cmat, color_continuous_scale='RdBu', zmin=-1, zmax=1, title='Target–Target Correlation')
        sections.append(fig_corr.to_html(full_html=False, include_plotlyjs=False))
    except Exception as e:
        sections.append(f"<pre>Correlation heatmap failed: {e}</pre>")

    # 4) Ridge 3-fold baseline MAPE (bar chart)
    try:
        baseline = ridge_baseline_mape(df, roles["features"], roles["targets"])
        bdf = pd.DataFrame({"Target": list(baseline.keys()), "MAPE": list(baseline.values())})
        bdf.sort_values("MAPE", ascending=True, inplace=True)
        fig_bar = px.bar(bdf, x="Target", y="MAPE", title="Ridge 3-fold Baseline — MAPE (lower is better)", color="MAPE", color_continuous_scale="Blues")
        fig_bar.update_layout(xaxis_tickangle=-45, height=520)
        sections.append(fig_bar.to_html(full_html=False, include_plotlyjs=False))
    except Exception as e:
        sections.append(f"<pre>Ridge baseline failed: {e}</pre>")

    # 5) Parallel coordinates (fractions + a few targets)
    try:
        # pick first 4 targets for readability
        cols_pc = roles["fractions"] + roles["targets"][:4]
        pc_df = df[cols_pc].copy()
        fig_pc = px.parallel_coordinates(
            pc_df,
            color=cols_pc[-1],
            color_continuous_scale=px.colors.sequential.Viridis,
            title="Parallel Coordinates — Fractions vs Targets",
        )
        sections.append(fig_pc.to_html(full_html=False, include_plotlyjs=False))
    except Exception as e:
        sections.append(f"<pre>Parallel coordinates failed: {e}</pre>")

    # 6) 3D scatter over first three fractions colored by a target
    try:
        frac3 = roles["fractions"][:3]
        target_color = roles["targets"][0] if roles["targets"] else None
        if len(frac3) == 3 and target_color is not None:
            fig3d = px.scatter_3d(
                df.sample(min(5000, len(df)), random_state=42),
                x=frac3[0], y=frac3[1], z=frac3[2],
                color=target_color,
                color_continuous_scale='Turbo',
                opacity=0.7,
                title=f"3D Composition Manifold — colored by {target_color}"
            )
            sections.append(fig3d.to_html(full_html=False, include_plotlyjs=False))
    except Exception as e:
        sections.append(f"<pre>3D scatter failed: {e}</pre>")

    # 7) Fraction-to-target correlation heatmap
    try:
        ft_corr = frac_target_correlation(df, roles["fractions"], roles["targets"])
        fig_ft = px.imshow(ft_corr, color_continuous_scale='RdBu', zmin=-1, zmax=1, title='Fractions ↔ Targets Correlation')
        sections.append(fig_ft.to_html(full_html=False, include_plotlyjs=False))
    except Exception as e:
        sections.append(f"<pre>Fraction–target correlation failed: {e}</pre>")

    # Compose single HTML
    html = f"""
    <!doctype html>
    <html>
    <head>
      <meta charset='utf-8' />
      <title>Blend Lab — EDA Report</title>
      <style>
        body {{ font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, 'Apple Color Emoji', 'Segoe UI Emoji'; margin: 24px; }}
        h1 {{ margin: 0 0 16px 0; font-size: 24px; }}
        h2 {{ margin: 28px 0 8px 0; font-size: 18px; color: #111827; }}
        .note {{ color: #4b5563; font-size: 12px; margin-top: 4px; }}
      </style>
      <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    </head>
    <body>
      <h1>Blend Lab — Interactive EDA</h1>
      <div class="note">Auto-generated from finale/data/train.csv</div>
      {''.join(sections)}
    </body>
    </html>
    """
    out_html.write_text(html, encoding="utf-8")


def build_mpl_fallback(df: pd.DataFrame, roles: dict, out_dir: Path) -> None:
    if not HAS_MPL:
        print("Matplotlib not available; cannot create fallback plots.")
        return

    # Fractions
    fig, axes = plt.subplots(1, len(roles["fractions"]), figsize=(4 * len(roles["fractions"]), 3))
    if len(roles["fractions"]) == 1:
        axes = [axes]
    for ax, c in zip(axes, roles["fractions"]):
        ax.hist(df[c].dropna(), bins=40, color="#3b82f6", alpha=0.85)
        ax.set_title(c)
    fig.suptitle("Fractions — Distribution")
    fig.tight_layout()
    fig.savefig(out_dir / "fractions_hist.png", dpi=160)
    plt.close(fig)

    # Target correlation heatmap
    cmat = df[roles["targets"]].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cmat.values, cmap="RdBu", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cmat.columns)))
    ax.set_xticklabels(cmat.columns, rotation=45, ha='right', fontsize=7)
    ax.set_yticks(range(len(cmat.index)))
    ax.set_yticklabels(cmat.index, fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Target–Target Correlation")
    fig.tight_layout()
    fig.savefig(out_dir / "targets_corr_heatmap.png", dpi=180)
    plt.close(fig)

    # Ridge baseline bar
    base = ridge_baseline_mape(df, roles["features"], roles["targets"])
    items = sorted(base.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar([k for k, _ in items], [v for _, v in items], color="#60a5fa")
    ax.set_title("Ridge 3-fold Baseline — MAPE")
    ax.tick_params(axis='x', labelrotation=45)
    fig.tight_layout()
    fig.savefig(out_dir / "ridge_baseline_mape.png", dpi=180)
    plt.close(fig)

    # Targets histogram grid (up to 10 per grid)
    tgt = roles["targets"]
    cols = min(5, max(1, len(tgt)))
    rows = int(math.ceil(len(tgt) / max(1, cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows))
    axes = np.atleast_2d(axes)
    idx = 0
    for r in range(rows):
        for c in range(cols):
            ax = axes[r, c]
            if idx < len(tgt):
                name = tgt[idx]
                ax.hist(df[name].dropna(), bins=40, color="#10b981", alpha=0.85)
                ax.set_title(name, fontsize=9)
            else:
                ax.axis('off')
            idx += 1
    fig.suptitle("Targets — Distribution", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "targets_hist_grid.png", dpi=170)
    plt.close(fig)

    # Fraction-to-target correlation heatmap
    try:
        ft_corr = frac_target_correlation(df, roles["fractions"], roles["targets"])
        fig, ax = plt.subplots(figsize=(10, 6))
        im = ax.imshow(ft_corr.values, cmap="RdBu", vmin=-1, vmax=1, aspect='auto')
        ax.set_xticks(range(len(ft_corr.columns)))
        ax.set_xticklabels(ft_corr.columns, rotation=45, ha='right', fontsize=7)
        ax.set_yticks(range(len(ft_corr.index)))
        ax.set_yticklabels(ft_corr.index, fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title("Fractions ↔ Targets — Correlation")
        fig.tight_layout()
        fig.savefig(out_dir / "frac_target_corr_heatmap.png", dpi=180)
        plt.close(fig)
    except Exception:
        pass

    # 3D scatter over first three fractions
    try:
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
        frac3 = roles["fractions"][:3]
        target_color = roles["targets"][0] if roles["targets"] else None
        if len(frac3) == 3 and target_color is not None:
            sample_df = df.sample(min(5000, len(df)), random_state=42)
            fig = plt.figure(figsize=(7, 6))
            ax = fig.add_subplot(111, projection='3d')
            p = ax.scatter(sample_df[frac3[0]], sample_df[frac3[1]], sample_df[frac3[2]],
                           c=sample_df[target_color], cmap='turbo', s=6, alpha=0.7)
            ax.set_xlabel(frac3[0])
            ax.set_ylabel(frac3[1])
            ax.set_zlabel(frac3[2])
            fig.colorbar(p, ax=ax, shrink=0.6, pad=0.1, label=target_color)
            ax.set_title(f"3D Composition — colored by {target_color}")
            fig.tight_layout()
            fig.savefig(out_dir / "fractions_3d_scatter.png", dpi=170)
            plt.close(fig)
    except Exception:
        pass

def export_pngs(df: pd.DataFrame, roles: dict) -> None:
    # Always try to create PNGs
    build_mpl_fallback(df, roles, OUT_PNG_DIR)


def main():
    csv_path = DATA_DIR / "train.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find training CSV at {csv_path}")

    print(f"Loading {csv_path} …")
    df = pd.read_csv(csv_path)
    print(f"Loaded: rows={len(df)}, cols={len(df.columns)}")
    roles = columns_by_role(df)

    # Always export PNGs
    print(f"Exporting PNGs → {OUT_PNG_DIR}")
    export_pngs(df, roles)

    # Optionally also export HTML if Plotly is present
    if HAS_PLOTLY:
        out_html = OUT_DIR / "eda_report.html"
        print(f"Building interactive Plotly report → {out_html}")
        build_plotly_report(df, roles, out_html)
        print("Interactive report saved.")


if __name__ == "__main__":
    main()

