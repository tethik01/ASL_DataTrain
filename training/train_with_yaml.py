
import argparse, json, os, time, numpy as np, pandas as pd, torch, yaml
from pathlib import Path
from torch.utils.data import DataLoader
from datasets.landmarks_ds import LandmarksDataset
from models.temporal_transformer import TemporalTransformerClassifier, TemporalTransformerCTC
from tools.metrics import cer as cer_fn, wer as wer_fn, confusion_matrix

def save_jsonl(path, rows):
    import json
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

def train_classifier(cfg):
    out = Path(cfg["train"]["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(cfg["data"]["index_csv"])
    labels = sorted(df["label"].unique().tolist())
    label2id = {l:i for i,l in enumerate(labels)}
    json.dump({"labels": labels}, open(out/"labels.json", "w"), indent=2)

    tr_ds = LandmarksDataset(cfg["data"]["index_csv"], split="train", label2id=label2id,
                             max_len=cfg["data"]["max_len"], for_ctc=False)
    va_ds = LandmarksDataset(cfg["data"]["index_csv"], split="val", label2id=label2id,
                             max_len=cfg["data"]["max_len"], for_ctc=False)

    tr_ld = DataLoader(tr_ds, batch_size=cfg["data"]["batch_size"], shuffle=True)
    va_ld = DataLoader(va_ds, batch_size=cfg["data"]["batch_size"], shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TemporalTransformerClassifier(tr_ds.D, len(labels), **cfg["model"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"])
    crit = torch.nn.CrossEntropyLoss()

    history = []
    best_acc, best_path = 0.0, out/"best.pt"
    for epoch in range(1, cfg["train"]["epochs"]+1):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for X, y in tr_ld:
            X, y = X.to(device), y.to(device)
            opt.zero_grad()
            logits = model(X)
            loss = crit(logits, y)
            loss.backward(); opt.step()
            loss_sum += float(loss.item()) * X.size(0)
            pred = logits.argmax(1)
            correct += int((pred == y).sum()); total += X.size(0)
        tr_loss = loss_sum/total; tr_acc = correct/total

        # Val
        model.eval()
        total, correct, loss_sum = 0, 0, 0.0
        all_y, all_p = [], []
        with torch.no_grad():
            for X, y in va_ld:
                X, y = X.to(device), y.to(device)
                logits = model(X)
                loss = crit(logits, y)
                loss_sum += float(loss.item()) * X.size(0)
                pred = logits.argmax(1)
                all_y.append(y.cpu().numpy()); all_p.append(pred.cpu().numpy())
                correct += int((pred == y).sum()); total += X.size(0)
        va_loss = loss_sum/total; va_acc = correct/total
        row = {"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc, "val_loss": va_loss, "val_acc": va_acc}
        history.append(row)
        print(row)

        if va_acc > best_acc:
            best_acc = va_acc
            torch.save({"state_dict": model.state_dict(),
                        "cfg": {"input_dim": tr_ds.D, "num_classes": len(labels), **cfg["model"]}}, best_path)

    # Save history CSV/JSON
    pd.DataFrame(history).to_csv(out/"history_classifier.csv", index=False)
    json.dump({"history": history, "best_val_acc": best_acc}, open(out/"metrics_classifier.json","w"), indent=2)

    # Confusion matrix on val (optional)
    if cfg.get("metrics", {}).get("confusion_matrix", True):
        ys = np.concatenate(all_y); ps = np.concatenate(all_p)
        cm = confusion_matrix(ys, ps, num_classes=len(labels))
        np.save(out/"confusion_matrix.npy", cm)
        # also save as CSV for easy viewing
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(out/"confusion_matrix.csv")

def greedy_decode_ctc(log_probs, itos):
    ids = log_probs.argmax(-1).tolist()
    prev, out = None, []
    for i in ids:
        if i != prev and i != 0:
            out.append(itos[i])
        prev = i
    if all(len(tok)==1 for tok in out):  # chars
        return "".join(out)
    return " ".join(out)

def train_ctc(cfg):
    out = Path(cfg["train"]["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    import pandas as pd, json as _json
    df = pd.read_csv(cfg["data"]["index_csv"])
    if "transcript" not in df.columns:
        raise SystemExit("Your index CSV must include a 'transcript' column for CTC training.")
    # Build vocab from train
    units = set()
    for t in df[df["split"]=="train"]["transcript"].fillna("").astype(str):
        t = t.strip()
        if not t: continue
        if " " in t: units.update(t.split())
        else: units.update(list(t))
    itos = ["<blank>"] + sorted(units); stoi = {s:i for i,s in enumerate(itos)}
    json.dump({"itos": itos, "stoi": stoi}, open(out/"vocab.json","w"), indent=2)

    from datasets.landmarks_ds import LandmarksDataset
    tr_ds = LandmarksDataset(cfg["data"]["index_csv"], split="train", label2id=None,
                             max_len=cfg["data"]["max_len"], for_ctc=True, stoi=stoi)
    va_ds = LandmarksDataset(cfg["data"]["index_csv"], split="val", label2id=None,
                             max_len=cfg["data"]["max_len"], for_ctc=True, stoi=stoi)
    tr_ld = DataLoader(tr_ds, batch_size=cfg["data"]["batch_size"], shuffle=True, collate_fn=lambda b: ctc_collate(b))
    va_ld = DataLoader(va_ds, batch_size=cfg["data"]["batch_size"], shuffle=False, collate_fn=lambda b: ctc_collate(b))

    from models.temporal_transformer import TemporalTransformerCTC
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TemporalTransformerCTC(tr_ds.D, len(itos), **cfg["model"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"])
    crit = torch.nn.CTCLoss(blank=0, zero_infinity=True)

    def ctc_collate(batch):
        Xs, tgts = zip(*batch)
        import numpy as np, torch as _torch
        X = _torch.stack(Xs, 0)
        targets = _torch.cat([t for t in tgts], dim=0) if tgts[0].numel() > 0 else _torch.zeros((0,), dtype=_torch.int32)
        input_lengths = _torch.full((len(batch),), X.size(1), dtype=_torch.int32)
        target_lengths = _torch.tensor([t.numel() for t in tgts], dtype=_torch.int32)
        return X.float(), targets, input_lengths, target_lengths

    history = []
    best_val, best_path = 1e9, out/"best_ctc.pt"
    for epoch in range(1, cfg["train"]["epochs"]+1):
        # Train
        model.train()
        tr_loss_sum, tr_count = 0.0, 0
        for X, targets, in_lens, tg_lens in tr_ld:
            X, targets, in_lens, tg_lens = X.to(device), targets.to(device), in_lens.to(device), tg_lens.to(device)
            opt.zero_grad()
            lp = model(X).permute(1,0,2)  # [T,B,V]
            loss = crit(lp, targets, in_lens, tg_lens)
            loss.backward(); opt.step()
            tr_loss_sum += float(loss.item()) * X.size(0); tr_count += X.size(0)
        tr_loss = tr_loss_sum / max(1, tr_count)

        # Val
        model.eval()
        va_loss_sum, va_count = 0.0, 0
        rows = []
        with torch.no_grad():
            for X, targets, in_lens, tg_lens in va_ld:
                X, targets, in_lens, tg_lens = X.to(device), targets.to(device), in_lens.to(device), tg_lens.to(device)
                lp = model(X).permute(1,0,2)
                loss = crit(lp, targets, in_lens, tg_lens)
                va_loss_sum += float(loss.item()) * X.size(0); va_count += X.size(0)
                # Greedy decode first item of batch for quick metric sample
                hyp = greedy_decode_ctc(model(X)[0], itos)
                # Build reference from batch's first sample target subsequence
                t0 = targets[:tg_lens[0]].cpu().numpy().tolist()
                ref_tokens = [itos[i] for i in t0]
                ref = "".join(ref_tokens) if all(len(t)==1 for t in ref_tokens) else " ".join(ref_tokens)
                rows.append({"ref": ref, "hyp": hyp, "cer": cer_fn(ref, hyp), "wer": wer_fn(ref, hyp)})
        va_loss = va_loss_sum / max(1, va_count)
        # Aggregate CER/WER
        cer_avg = float(np.mean([r["cer"] for r in rows])) if rows else None
        wer_avg = float(np.mean([r["wer"] for r in rows])) if rows else None
        hist_row = {"epoch": epoch, "train_ctc_loss": tr_loss, "val_ctc_loss": va_loss, "val_cer": cer_avg, "val_wer": wer_avg}
        history.append(hist_row)
        print(hist_row)
        if va_loss < best_val:
            best_val = va_loss
            torch.save({"state_dict": model.state_dict(),
                        "cfg": {"input_dim": tr_ds.D, "vocab_size": len(itos), **cfg["model"]}}, best_path)
        # Save per-epoch sample decodes
        save_jsonl(out/f"val_samples_epoch_{epoch:03d}.jsonl", rows)

    # Save history
    import pandas as pd, json as _json
    pd.DataFrame(history).to_csv(out/"history_ctc.csv", index=False)
    _json.dump({"history": history, "best_val_ctc_loss": best_val}, open(out/"metrics_ctc.json","w"), indent=2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="YAML config file")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if cfg["task"] == "classifier":
        train_classifier(cfg)
    elif cfg["task"] == "ctc":
        train_ctc(cfg)
    else:
        raise SystemExit("Unknown task in config: use 'classifier' or 'ctc'")

if __name__ == "__main__":
    main()
