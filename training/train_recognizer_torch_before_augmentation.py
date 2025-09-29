import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

# Try to use Transformer, else fallback to GRU
TransformerOK = False
try:
    from models.temporal_transformer import TemporalTransformerClassifier
    TransformerOK = True
except Exception:
    TransformerOK = False


class GRUClassifier(nn.Module):
    def __init__(self, input_dim, num_classes, hidden=256, layers=2, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_dim, hidden, num_layers=layers, batch_first=True,
            dropout=dropout if layers > 1 else 0.0, bidirectional=True
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes)
        )

    def forward(self, x):
        out, _ = self.gru(x)       # [B,T,2H]
        last = out[:, -1, :]       # take last timestep
        return self.head(last)     # [B,C]


class LandmarksWordDataset(Dataset):
    def __init__(self, index_csv, split="train", label2id=None, max_len=128):
        self.df = pd.read_csv(index_csv)
        if "split" not in self.df.columns:
            raise SystemExit("index.csv must have 'split' column")
        self.df = self.df[self.df["split"] == split].reset_index(drop=True)
        if self.df.empty:
            raise SystemExit(f"No rows for split={split}")
        self.max_len = int(max_len)

        # Label mapping
        if label2id is None:
            labels = sorted(self.df["label"].unique().tolist())
            self.label2id = {l: i for i, l in enumerate(labels)}
        else:
            self.label2id = label2id

        # Feature dimension
        sample = np.load(self.df.loc[0, "path"], allow_pickle=True)["X"]
        self.D = int(sample.shape[1])

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        X = np.load(row["path"], allow_pickle=True)["X"].astype(np.float32)  # [T,D]
        T, D = X.shape
        if T >= self.max_len:
            X = X[:self.max_len]
        else:
            pad = np.zeros((self.max_len - T, D), dtype=np.float32)
            X = np.concatenate([X, pad], axis=0)
        y = self.label2id[row["label"]]
        return torch.from_numpy(X), torch.tensor(y, dtype=torch.long)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index_csv", required=True)
    ap.add_argument("--labels_json", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--out_dir", default="outputs")
    return ap.parse_args()


def main():
    args = parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    # Build label map from TRAIN split
    df = pd.read_csv(args.index_csv)
    labels = sorted(df[df["split"] == "train"]["label"].unique().tolist())
    label2id = {l: i for i, l in enumerate(labels)}

    (out / Path(args.labels_json).name).write_text(json.dumps({"labels": labels}, indent=2))
    print(f"[info] {len(labels)} classes")

    # Datasets
    tr_ds = LandmarksWordDataset(args.index_csv, "train", label2id, args.max_len)
    va_ds = LandmarksWordDataset(args.index_csv, "val", label2id, args.max_len)
    tr_ld = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True,
                       num_workers=args.num_workers, pin_memory=True)
    va_ld = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False,
                       num_workers=args.num_workers, pin_memory=True)

    # Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if TransformerOK:
        model = TemporalTransformerClassifier(
            tr_ds.D, len(labels),
            d_model=args.d_model, n_layers=args.layers, n_heads=args.heads,
            dim_ff=args.ff, dropout=args.dropout
        )
        print("[info] Model: TemporalTransformerClassifier")
    else:
        model = GRUClassifier(tr_ds.D, len(labels),
                              hidden=args.d_model, layers=2, dropout=args.dropout)
        print("[info] Model: GRUClassifier")

    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    crit = nn.CrossEntropyLoss()

    best_acc, best_path = 0.0, out / "best.pt"
    history = []

    # Training loop
    for ep in range(1, args.epochs + 1):
        model.train(); total = correct = 0; loss_sum = 0.0
        for X, y in tr_ld:
            X, y = X.to(device), y.to(device)
            opt.zero_grad()
            logits = model(X)
            loss = crit(logits, y)
            loss.backward(); opt.step()
            loss_sum += float(loss.item()) * X.size(0)
            pred = logits.argmax(1); correct += int((pred == y).sum()); total += X.size(0)
        tr_loss = loss_sum / max(1, total); tr_acc = correct / max(1, total)

        model.eval(); total = correct = 0; loss_sum = 0.0
        with torch.no_grad():
            for X, y in va_ld:
                X, y = X.to(device), y.to(device)
                logits = model(X); loss = crit(logits, y)
                loss_sum += float(loss.item()) * X.size(0)
                pred = logits.argmax(1); correct += int((pred == y).sum()); total += X.size(0)
        va_loss = loss_sum / max(1, total); va_acc = correct / max(1, total)

        history.append({
            "epoch": ep,
            "train_loss": tr_loss, "train_acc": tr_acc,
            "val_loss": va_loss, "val_acc": va_acc
        })
        print(f"[epoch {ep:03d}] train_loss={tr_loss:.4f} acc={tr_acc:.3f} | "
              f"val_loss={va_loss:.4f} acc={va_acc:.3f}")

        if va_acc > best_acc:
            best_acc = va_acc
            torch.save({
                "state_dict": model.state_dict(),
                "cfg": {"input_dim": tr_ds.D, "num_classes": len(labels),
                        "d_model": args.d_model, "layers": args.layers, "heads": args.heads,
                        "ff": args.ff, "dropout": args.dropout}
            }, best_path)

    # Save training history + metrics
    import pandas as _pd, json as _json
    _pd.DataFrame(history).to_csv(out / "history_classifier.csv", index=False)
    (out / "metrics_classifier.json").write_text(
        _json.dumps({"best_val_acc": best_acc, "history": history}, indent=2)
    )
    print(f"[done] best={best_acc:.3f} -> {best_path}")


if __name__ == "__main__":
    main()
