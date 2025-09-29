# tools/eval_classifier.py
import json, argparse, numpy as np, pandas as pd, torch
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import Dataset, DataLoader
from models.temporal_transformer import TemporalTransformerClassifier

class NpzDataset(Dataset):
    def __init__(self, index_csv, split, label2id, max_len=128):
        df = pd.read_csv(index_csv)
        self.df = df[df["split"]==split].reset_index(drop=True)
        self.label2id = label2id
        self.max_len = max_len
        self.D = np.load(self.df.loc[0,"path"])["X"].shape[1]
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        X = np.load(r["path"])["X"].astype("float32")
        if X.shape[0] < self.max_len:
            pad = np.zeros((self.max_len - X.shape[0], X.shape[1]), "float32")
            X = np.concatenate([X, pad], 0)
        else:
            X = X[:self.max_len]
        y = self.label2id[r["label"]]
        return torch.from_numpy(X), y

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index_csv", required=True)
    ap.add_argument("--ckpt", default="outputs/best.pt")
    ap.add_argument("--labels_json", default="outputs/labels.json")
    ap.add_argument("--seq_len", type=int, default=128)
    ap.add_argument("--out_dir", default="outputs")
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(exist_ok=True)
    labels = json.load(open(args.labels_json))["labels"]
    label2id = {l:i for i,l in enumerate(labels)}

    ck = torch.load(args.ckpt, map_location="cpu")
    cfg = ck["cfg"]
    model = TemporalTransformerClassifier(
        cfg["input_dim"], cfg["num_classes"],
        d_model=cfg["d_model"], n_layers=cfg["layers"], n_heads=cfg["heads"],
        dim_ff=cfg["ff"], dropout=cfg["dropout"]
    )
    model.load_state_dict(ck["state_dict"]); model.eval()

    ds = NpzDataset(args.index_csv, "test", label2id, args.seq_len)
    dl = DataLoader(ds, batch_size=32, shuffle=False)

    y_true, y_pred = [], []
    with torch.no_grad():
        for X, y in dl:
            logits = model(X)
            y_pred.extend(logits.argmax(1).tolist())
            y_true.extend(y)

    report = classification_report(y_true, y_pred, target_names=labels, digits=3, zero_division=0)
    print(report)
    (out/"cls_report.txt").write_text(report)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(out/"confusion_matrix.csv")
    print(f"Saved report + confusion_matrix.csv in {out}")

if __name__ == "__main__":
    main()
