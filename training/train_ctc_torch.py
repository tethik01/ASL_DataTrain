import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import Dataset, DataLoader
from torch import nn

# Prefer our Transformer CTC; if import fails, we error out with a clear message.
try:
    from models.temporal_transformer import TemporalTransformerCTC
except Exception as e:
    raise SystemExit(f"Missing models/temporal_transformer.py with TemporalTransformerCTC. Details: {e}")

# ----------------------- Dataset -----------------------
class CTCDataset(Dataset):
    """
    Expects index.csv with columns:
      path (to .npz with key 'X' -> [T,D]), split (train/val/test), transcript (space- or char-level)
    Pads/trim sequences to max_len.
    """
    def __init__(self, index_csv, split, max_len=128, stoi=None, itos=None):
        df = pd.read_csv(index_csv)
        if "transcript" not in df.columns:
            raise SystemExit("index.csv must include a 'transcript' column for CTC.")
        df = df[df["split"] == split].reset_index(drop=True)
        if df.empty:
            raise SystemExit(f"No rows for split={split} in {index_csv}")
        self.df = df
        self.max_len = int(max_len)

        # Vocab
        if stoi is None or itos is None:
            units = set()
            for t in df["transcript"].fillna("").astype(str):
                t = t.strip()
                if not t:
                    continue
                if " " in t:
                    units.update(t.split())
                else:
                    units.update(list(t))
            self.itos = ["<blank>"] + sorted(units)
            self.stoi = {s: i for i, s in enumerate(self.itos)}
        else:
            self.stoi, self.itos = stoi, itos

        # Feature dim
        sample = np.load(self.df.loc[0, "path"], allow_pickle=True)["X"]
        self.D = int(sample.shape[1])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        X = np.load(row["path"], allow_pickle=True)["X"].astype(np.float32)  # [T,D]
        T, D = X.shape
        if T >= self.max_len:
            X = X[: self.max_len]
        else:
            pad = np.zeros((self.max_len - T, D), dtype=np.float32)
            X = np.concatenate([X, pad], axis=0)

        # Encode transcript (space-delimited → word-level; else → char-level)
        t = str(row["transcript"]).strip()
        toks = t.split() if " " in t else list(t)
        ids = [self.stoi.get(tok, 0) for tok in toks]  # OOV -> <blank>
        y = torch.tensor(ids, dtype=torch.int32)

        return torch.from_numpy(X), y


def ctc_collate(batch):
    Xs, ys = zip(*batch)
    X = torch.stack(Xs, 0).float()  # [B,T,D]
    # Flatten targets for CTC, keep lengths
    if ys[0].numel() > 0:
        targets = torch.cat(ys, dim=0)
    else:
        targets = torch.zeros((0,), dtype=torch.int32)
    in_lens = torch.full((len(batch),), X.size(1), dtype=torch.int32)
    tg_lens = torch.tensor([y.numel() for y in ys], dtype=torch.int32)
    return X, targets, in_lens, tg_lens

# ----------------------- Args -----------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index_csv", required=True)
    ap.add_argument("--vocab_json", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=16)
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

# ----------------------- Train -----------------------
def main():
    args = parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    # Build vocab from TRAIN split (so val/test don’t leak tokens)
    tr_df = pd.read_csv(args.index_csv)
    if "transcript" not in tr_df.columns:
        raise SystemExit("index.csv is missing 'transcript' column.")
    units = set()
    for t in tr_df[tr_df["split"] == "train"]["transcript"].fillna("").astype(str):
        t = t.strip()
        if not t:
            continue
        if " " in t:
            units.update(t.split())
        else:
            units.update(list(t))
    itos = ["<blank>"] + sorted(units)
    stoi = {s: i for i, s in enumerate(itos)}
    (out / Path(args.vocab_json).name).write_text(json.dumps({"itos": itos, "stoi": stoi}, indent=2))

    # Datasets / loaders
    tr_ds = CTCDataset(args.index_csv, "train", args.max_len, stoi=stoi, itos=itos)
    va_ds = CTCDataset(args.index_csv, "val",   args.max_len, stoi=stoi, itos=itos)
    tr_ld = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True,
                       num_workers=args.num_workers, collate_fn=ctc_collate, pin_memory=True)
    va_ld = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False,
                       num_workers=args.num_workers, collate_fn=ctc_collate, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Model
    model = TemporalTransformerCTC(
        input_dim=tr_ds.D, vocab_size=len(itos),
        d_model=args.d_model, n_layers=args.layers, n_heads=args.heads,
        dim_ff=args.ff, dropout=args.dropout
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    crit = nn.CTCLoss(blank=0, zero_infinity=True)  # id 0 is <blank>

    def greedy_decode_ctc(log_probs):
        """
        log_probs: [T, V] (numpy)
        Collapse repeats, drop <blank>=0. If tokens are single chars -> string; else -> space-joined.
        """
        ids = log_probs.argmax(-1).tolist()
        prev = None; toks = []
        for i in ids:
            if i != prev and i != 0:
                toks.append(itos[i])
            prev = i
        if all(len(t) == 1 for t in toks):
            return "".join(toks)
        return " ".join(toks)

    best_loss = float("inf")
    best_path = out / "best_ctc.pt"
    history = []

    for ep in range(1, args.epochs + 1):
        # ---- train ----
        model.train(); tr_sum = 0.0; tr_n = 0
        for X, targets, in_lens, tg_lens in tr_ld:
            X, targets, in_lens, tg_lens = X.to(device), targets.to(device), in_lens.to(device), tg_lens.to(device)
            opt.zero_grad()
            # model(X): [B, T, V] -> CTCLoss expects [T, B, V]
            logits = model(X).permute(1, 0, 2)
            loss = crit(logits, targets, in_lens, tg_lens)
            loss.backward(); opt.step()
            tr_sum += float(loss.item()) * X.size(0); tr_n += X.size(0)
        tr_loss = tr_sum / max(1, tr_n)

        # ---- validate ----
        model.eval(); va_sum = 0.0; va_n = 0; samples = []
        with torch.no_grad():
            for X, targets, in_lens, tg_lens in va_ld:
                X, targets, in_lens, tg_lens = X.to(device), targets.to(device), in_lens.to(device), tg_lens.to(device)
                logits_btv = model(X)                 # [B,T,V]
                loss = crit(logits_btv.permute(1, 0, 2), targets, in_lens, tg_lens)
                va_sum += float(loss.item()) * X.size(0); va_n += X.size(0)

                # write one sample decode per batch (greedy)
                lp = torch.log_softmax(logits_btv[0], dim=-1).cpu().numpy()  # [T,V]
                hyp = greedy_decode_ctc(lp)
                ref_ids = targets[:tg_lens[0]].cpu().numpy().tolist()
                ref_toks = [itos[i] for i in ref_ids]
                ref = "".join(ref_toks) if all(len(t) == 1 for t in ref_toks) else " ".join(ref_toks)
                samples.append({"ref": ref, "hyp": hyp})

        va_loss = va_sum / max(1, va_n)
        history.append({"epoch": ep, "train_ctc_loss": tr_loss, "val_ctc_loss": va_loss})
        print(f"[epoch {ep:03d}] train_ctc_loss={tr_loss:.4f} | val_ctc_loss={va_loss:.4f}")

        if va_loss < best_loss:
            best_loss = va_loss
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "cfg": {
                        "input_dim": tr_ds.D,
                        "vocab_size": len(itos),
                        "d_model": args.d_model,
                        "layers": args.layers,
                        "heads": args.heads,
                        "ff": args.ff,
                        "dropout": args.dropout,
                    },
                },
                best_path,
            )

        # Save sample decodes each epoch
        (out / f"val_samples_epoch_{ep:03d}.jsonl").write_text("\n".join(json.dumps(s) for s in samples))

    # Save metrics
    import pandas as _pd, json as _json
    _pd.DataFrame(history).to_csv(out / "history_ctc.csv", index=False)
    (out / "metrics_ctc.json").write_text(_json.dumps({"best_val_ctc_loss": best_loss, "history": history}, indent=2))
    print(f"[done] best_ctc_loss={best_loss:.4f} -> {best_path}")


if __name__ == "__main__":
    main()
