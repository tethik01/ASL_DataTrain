
# YAML Runtime Config

Both live demos now accept a `--config` YAML file. Example configs are in `configs/`:

- `configs/runtime_classifier.yaml`
- `configs/runtime_ctc.yaml`

## Usage

Classifier:
```bash
python realtime/infer_live_torch.py --config configs/runtime_classifier.yaml
```

CTC:
```bash
python realtime/infer_live_ctc_torch.py --config configs/runtime_ctc.yaml
```

CLI flags still work and will be **overridden by YAML** when the same fields exist.
