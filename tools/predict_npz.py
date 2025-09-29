"""
Sanity check on a single landmarks .npz

Run:
  python -m tools.predict_npz ^
    --npz_file ..\asl-landmarks-starter\data\Sample2-landmarks\ACCOMPLISH\accomplish_7.npz ^
    --model outputs\best.pt ^
    --labels_json outputs\labels_sample2.json ^
    --topk 5
"""
import argparse, json, numpy as np, torch
from pathlib import Path

# our classifier
from models.temporal_transformer import TemporalTransformerClassifier

def load_npz(path: str) -> np.ndarray:
    d = np.load(path, allow_pickle=True)
    # accept common keys
    for k in ("X", "arr_0", "landmarks", "data"):
        if k in d:
            x = d[k]
            break
    else:
        raise ValueError(f"Unexpected npz structure: {list(d.keys())}")
    x = np.asarray(x, dtype=np.float32)  # [T,D]
    return x

def pad_or_crop(x: np.ndarray, L: int) -> np.ndarray:
    T, D = x.shape
    if T == L: return x
    if T > L:  # center crop
        start = max(0, (T - L) // 2)
        return x[start:start+L]
    # pad with zeros at end
    pad = np.zeros((L - T, x.shape[1]), dtype=x.dtype)
    return np.concatenate([x, pad], axis=0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz_file", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--labels_json", required=True)
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()

    # 1) data
    X = load_npz(args.npz_file)  # [T,D]
    D = X.shape[1]

    # 2) labels
    labels_obj = json.loads(Path(args.labels_json).read_text())
    labels = labels_obj["labels"] if isinstance(labels_obj, dict) and "labels" in labels_obj else labels_obj
    num_classes = len(labels)

    # 3) checkpoint + model
    ckpt = torch.load(args.model, map_location="cpu")
    if "state_dict" in ckpt and "cfg" in ckpt:
        sd = ckpt["state_dict"]
        cfg = ckpt["cfg"]
        d_model = cfg.get("d_model", 384)
        n_layers = cfg.get("layers", 3)
        n_heads = cfg.get("heads", 4)
        dim_ff  = cfg.get("ff", 1024)
        dropout = cfg.get("dropout", 0.1)
        max_len = cfg.get("max_len", 128)
    else:
        # older format fallback
        sd = ckpt.get("model_state_dict", ckpt)
        d_model = ckpt.get("d_model", 384)
        n_layers = ckpt.get("layers", 3)
        n_heads  = ckpt.get("heads", 4)
        dim_ff   = ckpt.get("ff", 1024)
        dropout  = ckpt.get("dropout", 0.1)
        max_len  = ckpt.get("max_len", 128)

    # conform sequence length
    X = pad_or_crop(X, L=max_len)

    # build model
    model = TemporalTransformerClassifier(
        input_dim=D, num_classes=num_classes,
        d_model=d_model, n_layers=n_layers, n_heads=n_heads,
        dim_ff=dim_ff, dropout=dropout
    )
    model.load_state_dict(sd, strict=True)
    model.eval()

    # 4) predict
    x_t = torch.from_numpy(X).unsqueeze(0)  # [1,T,D]
    with torch.no_grad():
        logits = model(x_t)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    # top-k
    k = max(1, min(args.topk, num_classes))
    topk_idx = probs.argsort()[::-1][:k]
    print(f"\nFile: {args.npz_file}")
    print(f"Top-{k} predictions:")
    for i in topk_idx:
        print(f"  {labels[i]:<20}  {probs[i]:.3f}")

if __name__ == "__main__":
    main()
