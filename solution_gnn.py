# -------------------------------------------------------------
#  solution_gnn_final.py
#  Graph-style predictor for Shell fuel-blend challenge
#  • handles 'ID' in test.csv
#  • correct OOF and NumPy conversions
#  • writes submission_gnn.csv with ID 1..N
# -------------------------------------------------------------
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from torch.nn import Linear, ReLU, Sequential
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, global_add_pool
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_percentage_error

# ───────── hyper-params & RNG ─────────
DEVICE   = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH    = 256
EPOCHS   = 200
PATIENCE = 20
KFOLDS   = 5
SEED     = 42
torch.manual_seed(SEED)

# ───────── read CSV ─────────
train_df = pd.read_csv("train.csv")
test_df  = pd.read_csv("test.csv")

if 'ID' in test_df.columns:
    test_df = test_df.drop(columns='ID')     # drop; we'll rebuild later

FEAT_COLS   = train_df.columns[:55]          # 5 fractions + 50 component props
TARGET_COLS = train_df.columns[55:]          # 10 blend properties

# ───────── row → PyG Data graph ─────────
def row_to_graph(row, with_target=True):
    frac = row[FEAT_COLS[:5]].to_numpy(np.float32)           # (5,)
    prop = row[FEAT_COLS[5:]].to_numpy(np.float32).reshape(5, 10)
    x = torch.tensor(np.column_stack([frac, prop]))          # (5,11)
    edges = [(i, j) for i in range(5) for j in range(5) if i != j]
    g = Data(x=x, edge_index=torch.tensor(edges).t())
    if with_target:
        g.y = torch.tensor(row[TARGET_COLS].to_numpy(np.float32))
    return g

train_graphs = [row_to_graph(r) for _, r in train_df.iterrows()]
test_graphs  = [row_to_graph(r, with_target=False) for _, r in test_df.iterrows()]

# ───────── tiny GIN model ─────────
class BlendGNN(torch.nn.Module):
    def __init__(self, d_in=11, hidden=64, d_out=10):
        super().__init__()
        self.conv1 = GINConv(Sequential(Linear(d_in, hidden), ReLU(),
                                        Linear(hidden, hidden)))
        self.conv2 = GINConv(Sequential(Linear(hidden, hidden), ReLU(),
                                        Linear(hidden, hidden)))
        self.head  = Sequential(Linear(hidden, hidden), ReLU(),
                                Linear(hidden, d_out))

    def forward(self, data):
        x, ei, batch = data.x, data.edge_index, data.batch
        fracs = x[:, :1]
        x = F.relu(self.conv1(x, ei) + fracs)
        x = self.conv2(x, ei)
        pooled = global_add_pool(fracs * x, batch)  # fraction-weighted pooling
        return self.head(pooled)

# ───────── K-fold training ─────────
oof       = np.zeros((len(train_graphs), 10), np.float32)
test_pred = np.zeros((len(test_graphs), 10), np.float32)
kf = KFold(n_splits=KFOLDS, shuffle=True, random_state=SEED)

for fold, (tr_idx, val_idx) in enumerate(kf.split(train_graphs), 1):
    print(f"\nFold {fold}")
    tr_set  = [train_graphs[i].clone() for i in tr_idx]
    val_set = [train_graphs[i].clone() for i in val_idx]
    L_tr  = DataLoader(tr_set,  batch_size=BATCH, shuffle=True)
    L_val = DataLoader(val_set, batch_size=BATCH)

    model = BlendGNN().to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_mape, patience, best_state = 9e9, PATIENCE, None

    for _ in range(EPOCHS):
        # ----- train -----
        model.train()
        for g in L_tr:
            g = g.to(DEVICE)
            loss = F.l1_loss(model(g), g.y.view(-1, 10))
            opt.zero_grad(); loss.backward(); opt.step()

        # ----- validate -----
        model.eval(); preds, ys = [], []
        with torch.no_grad():
            for g in L_val:
                preds.append(model(g.to(DEVICE)).cpu())
                ys.append(g.y.view(-1, 10).cpu())
        preds = torch.cat(preds); ys = torch.cat(ys)
        mape  = mean_absolute_percentage_error(ys, preds)

        if mape < best_mape:
            best_mape, patience, best_state = mape, PATIENCE, model.state_dict()
        else:
            patience -= 1
            if patience == 0: break

    print(f"  best fold MAPE: {best_mape:.4f}")
    model.load_state_dict(best_state)

    # OOF predictions
    oof[val_idx] = preds.numpy()

    # Test predictions
    Tloader, fold_preds = DataLoader([g.clone() for g in test_graphs],
                                     batch_size=BATCH), []
    model.eval()
    with torch.no_grad():
        for g in Tloader:
            fold_preds.append(model(g.to(DEVICE)).cpu())
    test_pred += torch.cat(fold_preds).numpy() / KFOLDS

# ───────── final CV metric & submission ─────────
overall = mean_absolute_percentage_error(
    np.stack([g.y.numpy() for g in train_graphs]), oof)
print("\nOverall CV MAPE:", overall)

submission = pd.DataFrame({'ID': np.arange(1, len(test_pred) + 1, dtype=int)})
submission[TARGET_COLS] = test_pred
submission.to_csv("submission_gnn.csv", index=False)
print("Saved submission_gnn.csv  (ID 1..N)")
