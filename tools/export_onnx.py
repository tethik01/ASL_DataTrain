
import argparse, torch
from models.temporal_transformer import TemporalTransformerClassifier, TemporalTransformerCTC
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--onnx_out", required=True)
    ap.add_argument("--seq_len", type=int, default=128)
    ap.add_argument("--ctc", action="store_true")
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu")
    cfg = ck["cfg"]; D = cfg["input_dim"]
    if args.ctc:
        V = cfg["vocab_size"]; model = TemporalTransformerCTC(D, V, d_model=cfg["d_model"], n_layers=cfg["layers"], n_heads=cfg["heads"], dim_ff=cfg["ff"], dropout=cfg["dropout"])
    else:
        C = cfg["num_classes"]; model = TemporalTransformerClassifier(D, C, d_model=cfg["d_model"], n_layers=cfg["layers"], n_heads=cfg["heads"], dim_ff=cfg["ff"], dropout=cfg["dropout"])
    model.load_state_dict(ck["state_dict"]); model.eval()
    x = torch.randn(1, args.seq_len, D, dtype=torch.float32)
    torch.onnx.export(model, x, args.onnx_out, input_names=["x"], output_names=["logits"], opset_version=17, dynamic_axes={"x": {1:"T"}})
    print("Exported", args.onnx_out)
if __name__ == "__main__":
    main()
