
import argparse, json, numpy as np, onnxruntime as ort, torch
from models.temporal_transformer import TemporalTransformerClassifier, TemporalTransformerCTC

def load_input(npz_path, max_len):
    d = np.load(npz_path, allow_pickle=True)
    X = d["X"].astype(np.float32)
    if X.shape[0] >= max_len:
        X = X[:max_len]
    else:
        pad = np.zeros((max_len - X.shape[0], X.shape[1]), dtype=np.float32)
        X = np.concatenate([X, pad], axis=0)
    return X

def test_classifier(ckpt, onnx_path, npz_path, max_len=128, atol=1e-4, rtol=1e-3):
    X = load_input(npz_path, max_len)
    # Torch
    ck = torch.load(ckpt, map_location="cpu")
    cfg = ck["cfg"]
    model = TemporalTransformerClassifier(X.shape[1], cfg["num_classes"],
                d_model=cfg["d_model"], n_layers=cfg["layers"], n_heads=cfg["heads"],
                dim_ff=cfg["ff"], dropout=cfg["dropout"]).eval()
    model.load_state_dict(ck["state_dict"])
    with torch.no_grad():
        logits_t = model(torch.from_numpy(X).unsqueeze(0)).numpy()
    # ONNX
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    logits_o = sess.run(["logits"], {"x": X[None, ...]})[0]
    # Compare top-1 / softmax distribution closeness
    import numpy as np
    p_t = np.exp(logits_t - logits_t.max()) / np.exp(logits_t - logits_t.max()).sum()
    p_o = np.exp(logits_o - logits_o.max()) / np.exp(logits_o - logits_o.max()).sum()
    max_diff = float(np.abs(p_t - p_o).max())
    print(f"Max softmax diff: {max_diff:.6f}")
    print(f"Torch top-1: {int(p_t.argmax())}, ONNX top-1: {int(p_o.argmax())}")
    return max_diff

def test_ctc(ckpt, onnx_path, npz_path, max_len=128):
    X = load_input(npz_path, max_len)
    # Torch
    ck = torch.load(ckpt, map_location="cpu")
    cfg = ck["cfg"]
    model = TemporalTransformerCTC(X.shape[1], cfg["vocab_size"],
                d_model=cfg["d_model"], n_layers=cfg["layers"], n_heads=cfg["heads"],
                dim_ff=cfg["ff"], dropout=cfg["dropout"]).eval()
    model.load_state_dict(ck["state_dict"])
    with torch.no_grad():
        lp_t = model(torch.from_numpy(X).unsqueeze(0))[0].numpy()  # [T,V]
    # ONNX
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    lp_o = sess.run(["log_probs"], {"x": X[None, ...]})[0]         # [T,B,V] due to export dims; or [T,V]? depends on export
    if lp_o.ndim == 3:
        lp_o = lp_o[:,0,:]
    # Compare average absolute difference
    mad = float(np.mean(np.abs(lp_t - lp_o)))
    print(f"Mean abs diff (log-probs): {mad:.6f}")
    return mad

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--npz", required=True, help="One sample .npz for testing")
    ap.add_argument("--ctc", action="store_true")
    ap.add_argument("--max_len", type=int, default=128)
    args = ap.parse_args()

    if args.ctc:
        test_ctc(args.ckpt, args.onnx, args.npz, max_len=args.max_len)
    else:
        test_classifier(args.ckpt, args.onnx, args.npz, max_len=args.max_len)

if __name__ == "__main__":
    main()
