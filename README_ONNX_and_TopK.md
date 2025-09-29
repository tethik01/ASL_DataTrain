
# Top‑3 UI + Unsure Gating (Classifier) and ONNX Export

## Live demo (Classifier) with Top‑3
```bash
python realtime/infer_live_torch.py --config configs/runtime_classifier.yaml --topk 3 --min_conf 0.55
# or via CLI only:
# python realtime/infer_live_torch.py --model_path outputs/best.pt --labels_json outputs/labels.json --topk 3 --min_conf 0.55 --tts
```

- Shows **Top‑K predictions** with probabilities.
- If Top‑1 < `min_conf`, the UI shows **Unsure (below threshold)** and suppresses TTS.

## Export to ONNX
Classifier:
```bash
python tools/export_onnx.py --ckpt outputs/best.pt --onnx_out artifacts/recognizer.onnx --seq_len 128
```

CTC:
```bash
python tools/export_onnx.py --ctc --ckpt outputs/best_ctc.pt --onnx_out artifacts/ctc.onnx --seq_len 128
```

## Parity test (PyTorch vs ONNX)
Pick any `.npz` sequence (from `data/landmarks/`):

Classifier:
```bash
python tools/test_onnx_parity.py --ckpt outputs/best.pt --onnx artifacts/recognizer.onnx --npz ../asl-landmarks-starter/data/landmarks/HELLO__hello_001.npz
```

CTC:
```bash
python tools/test_onnx_parity.py --ctc --ckpt outputs/best_ctc.pt --onnx artifacts/ctc.onnx --npz ../asl-landmarks-starter/data/landmarks/GENERIC__clip_0001.npz
```

The script prints softmax/log-prob differences and top‑1 indices.
