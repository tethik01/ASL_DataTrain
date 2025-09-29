import argparse, json, math, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

# ---------- Try Transformer, else fallback to GRU (with clear logs) ----------
TransformerOK = False
try:
    from models.temporal_transformer import TemporalTransformerClassifier
    print("[info] Imported TemporalTransformerClassifier from models.temporal_transformer")
    TransformerOK = True
except Exception as e:
    print(
        "[warn] Could not import TemporalTransformerClassifier:"
        f" {e}\n[warn] Falling back to GRUClassifier.\n"
        "      TIP: run from the repo root using:\n"
        "           python -m training.train_recognizer_torch ...\n"
        "      and ensure 'models/temporal_transformer.py' exists."
    )
    TransformerOK = False


# ---------- Optional focal loss ----------
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=1.0, reduction="mean", label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma; self.alpha = alpha; self.reduction = reduction
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing, reduction="none")
    def forward(self, logits, target):
        ce = self.ce(logits, target)  # [B]
        pt = torch.softmax(logits, dim=-1).gather(1, target.unsqueeze(1)).squeeze(1).clamp_(1e-8, 1.0)
        loss = self.alpha * (1 - pt) ** self.gamma * ce
        return loss.mean() if self.reduction == "mean" else (loss.sum() if self.reduction == "sum" else loss)


# ---------- GRU fallback ----------
class GRUClassifier(nn.Module):
    def __init__(self, input_dim, num_classes, hidden=256, layers=2, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0, bidirectional=True)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, num_classes)
        )
    def forward(self, x):
        out, _ = self.gru(x)       # [B,T,2H]
        return self.head(out[:, -1, :])


# ---------- Augmentation helpers ----------
def _hand_feature_ranges(D):
    # pose(33) + face(468) + left(21) + right(21); each point has (x,y,z)
    pose_pts, face_pts, hand_pts = 33, 468, 21
    def pt_to_feat(start_pt, count_pt): return slice(3*start_pt, 3*(start_pt+count_pt))
    lhand = pt_to_feat(33+468, 21)
    rhand = pt_to_feat(33+468+21, 21)
    return lhand, rhand

def augment_sequence(X, frame_drop_p=0.10, x_scale_jitter=0.05, x_shift_jitter=0.05,
                     x_noise_std=0.01, hand_mask_p=0.10, rng=None):
    if rng is None: import numpy as _np; rng = _np.random.default_rng()
    import numpy as _np
    T, D = X.shape
    out = X.copy()

    # frame drop
    if T > 8 and frame_drop_p > 0:
        drop_frac = rng.uniform(0.5*frame_drop_p, 1.5*frame_drop_p)
        k = int(round(drop_frac * T))
        if 0 < k < T:
            keep_idx = _np.sort(rng.choice(T, size=T-k, replace=False))
            out = out[keep_idx]; T = out.shape[0]

    # x/y indices (0 and 1 of every (x,y,z))
    xy_idx_x = _np.arange(0, D, 3)
    xy_idx_y = _np.arange(1, D, 3)

    # scale + shift
    scale = 1.0 + rng.normal(0.0, x_scale_jitter)
    shift_x = rng.normal(0.0, x_shift_jitter)
    shift_y = rng.normal(0.0, x_shift_jitter)
    out[:, xy_idx_x] = _np.clip(out[:, xy_idx_x] * scale + shift_x, 0.0, 1.0)
    out[:, xy_idx_y] = _np.clip(out[:, xy_idx_y] * scale + shift_y, 0.0, 1.0)

    # noise
    out[:, xy_idx_x] = _np.clip(out[:, xy_idx_x] + rng.normal(0.0, x_noise_std, out[:, xy_idx_x].shape), 0.0, 1.0)
    out[:, xy_idx_y] = _np.clip(out[:, xy_idx_y] + rng.normal(0.0, x_noise_std, out[:, xy_idx_y].shape), 0.0, 1.0)

    # hand masking
    if hand_mask_p > 0:
        lhand, rhand = _hand_feature_ranges(D)
        mask_frames = rng.random(T) < hand_mask_p
        if mask_frames.any():
            idx = _np.where(mask_frames)[0]
            choose_right = rng.random(mask_frames.sum()) < 0.5
            for i, fr in enumerate(idx):
                out[fr, (rhand if choose_right[i] else lhand)] = 0.0
    return out


# ---------- Dataset ----------
class LandmarksWordDataset(Dataset):
    def __init__(self, index_csv, split="train", label2id=None, max_len=128,
                 enable_aug=True, aug_params=None):
        df_all = pd.read_csv(index_csv)
        if "split" not in df_all.columns: raise SystemExit("index.csv must have 'split' column")
        self.df = df_all[df_all["split"]==split].reset_index(drop=True)
        if self.df.empty: raise SystemExit(f"No rows for split={split}")
        self.split = split; self.max_len = int(max_len)
        self.enable_aug = enable_aug and (split=="train")
        self.aug_params = aug_params or {}
        if label2id is None:
            labels = sorted(self.df["label"].unique().tolist()); self.label2id = {l:i for i,l in enumerate(labels)}
        else:
            self.label2id = label2id
        sample = np.load(self.df.loc[0,"path"], allow_pickle=True)["X"]
        self.D = int(sample.shape[1])
        self.rng = np.random.default_rng()

    def __len__(self): return len(self.df)

    def _crop(self, X):
        T, D = X.shape; L = self.max_len
        if T >= L:
            start = self.rng.integers(0, T-L+1) if self.split=="train" else max(0,(T-L)//2)
            return X[start:start+L]
        pad = np.zeros((L-T, D), np.float32); return np.concatenate([X, pad], 0)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        X = np.load(row["path"], allow_pickle=True)["X"].astype(np.float32)
        if self.enable_aug:
            X = augment_sequence(
                X,
                frame_drop_p=self.aug_params.get("frame_drop_p", 0.10),
                x_scale_jitter=self.aug_params.get("x_scale_jitter", 0.05),
                x_shift_jitter=self.aug_params.get("x_shift_jitter", 0.05),
                x_noise_std=self.aug_params.get("x_noise_std", 0.01),
                hand_mask_p=self.aug_params.get("hand_mask_p", 0.10),
                rng=self.rng
            )
        X = self._crop(X)
        y = self.label2id[row["label"]]
        return torch.from_numpy(X), torch.tensor(y, dtype=torch.long)


# ---------- Args ----------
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
    # Aug flags
    ap.add_argument("--no_aug", action="store_true")
    ap.add_argument("--frame_drop_p", type=float, default=0.10)
    ap.add_argument("--x_scale_jitter", type=float, default=0.05)
    ap.add_argument("--x_shift_jitter", type=float, default=0.05)
    ap.add_argument("--x_noise_std", type=float, default=0.01)
    ap.add_argument("--hand_mask_p", type=float, default=0.10)
    # Loss tweaks
    ap.add_argument("--label_smooth", type=float, default=0.10)
    ap.add_argument("--focal_gamma", type=float, default=0.0)
    ap.add_argument("--focal_alpha", type=float, default=1.0)
    return ap.parse_args()


# ---------- Train ----------
def main():
    args = parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.index_csv)
    labels = sorted(df[df["split"]=="train"]["label"].unique().tolist())
    label2id = {l:i for i,l in enumerate(labels)}
    (out/Path(args.labels_json).name).write_text(json.dumps({"labels": labels}, indent=2))
    print(f"[info] {len(labels)} classes")

    aug_params = dict(frame_drop_p=args.frame_drop_p, x_scale_jitter=args.x_scale_jitter,
                      x_shift_jitter=args.x_shift_jitter, x_noise_std=args.x_noise_std,
                      hand_mask_p=args.hand_mask_p)

    tr_ds = LandmarksWordDataset(args.index_csv, "train", label2id, args.max_len,
                                 enable_aug=not args.no_aug, aug_params=aug_params)
    va_ds = LandmarksWordDataset(args.index_csv, "val",   label2id, args.max_len, enable_aug=False)

    pin = torch.cuda.is_available()
    tr_ld = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True,  num_workers=args.num_workers, pin_memory=pin)
    va_ld = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if TransformerOK:
        model = TemporalTransformerClassifier(tr_ds.D, len(labels),
                    d_model=args.d_model, n_layers=args.layers, n_heads=args.heads,
                    dim_ff=args.ff, dropout=args.dropout)
        print("[info] Using model = Transformer")
    else:
        model = GRUClassifier(tr_ds.D, len(labels), hidden=args.d_model, layers=2, dropout=args.dropout)
        print("[info] Using model = GRU (fallback)")
    model = model.to(device)

    if args.focal_gamma > 0:
        crit = FocalLoss(gamma=args.focal_gamma, alpha=args.focal_alpha, label_smoothing=args.label_smooth)
    else:
        crit = nn.CrossEntropyLoss(label_smoothing=args.label_smooth)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_acc, best_path = 0.0, out/"best.pt"
    history = []
    for ep in range(1, args.epochs+1):
        model.train(); total=correct=0; loss_sum=0.0
        for X,y in tr_ld:
            X,y = X.to(device), y.to(device)
            opt.zero_grad()
            logits = model(X); loss = crit(logits,y)
            loss.backward(); opt.step()
            loss_sum += float(loss.item())*X.size(0)
            pred = logits.argmax(1); correct += int((pred==y).sum()); total += X.size(0)
        tr_loss = loss_sum/max(1,total); tr_acc = correct/max(1,total)

        model.eval(); total=correct=0; loss_sum=0.0
        with torch.no_grad():
            for X,y in va_ld:
                X,y = X.to(device), y.to(device)
                logits = model(X); loss = nn.functional.cross_entropy(logits,y)
                loss_sum += float(loss.item())*X.size(0)
                pred = logits.argmax(1); correct += int((pred==y).sum()); total += X.size(0)
        va_loss = loss_sum/max(1,total); va_acc = correct/max(1,total)
        history.append({"epoch": ep, "train_loss": tr_loss, "train_acc": tr_acc, "val_loss": va_loss, "val_acc": va_acc})
        print(f"[epoch {ep:03d}] train_loss={tr_loss:.4f} acc={tr_acc:.3f} | val_loss={va_loss:.4f} acc={va_acc:.3f}")
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save({"state_dict": model.state_dict(),
                        "cfg": {"input_dim": tr_ds.D, "num_classes": len(labels),
                                "d_model": args.d_model, "layers": args.layers, "heads": args.heads,
                                "ff": args.ff, "dropout": args.dropout}}, best_path)

    import pandas as _pd, json as _json
    _pd.DataFrame(history).to_csv(out/"history_classifier.csv", index=False)
    (out/"metrics_classifier.json").write_text(_json.dumps({"best_val_acc": best_acc, "history": history}, indent=2))
    print(f"[done] best={best_acc:.3f} -> {best_path}")


if __name__ == "__main__":
    main()
