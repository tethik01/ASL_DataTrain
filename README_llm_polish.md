
# Optional Local LLM Polisher

You can plug in a small local model (Hugging Face) to polish the raw gloss/character output into more natural English.

## Suggested small models
- `google/flan-t5-small` (≈80M, seq2seq) — fastest CPU option.
- `google/flan-t5-base` (≈250M) — better quality, still CPU-capable.
- `TinyLlama/TinyLlama-1.1B-Chat-v1.0` — higher quality (needs more RAM).

> Download the model first (`huggingface-cli download ...`) or let `transformers` cache it.

## Usage

**Classifier live demo:**
```bash
python realtime/infer_live_torch.py \
  --model_path outputs/best.pt \
  --labels_json outputs/labels.json \
  --tts \
  --llm_model google/flan-t5-small
```

**CTC live demo:**
```bash
python realtime/infer_live_ctc_torch.py \
  --model_path outputs/best_ctc.pt \
  --vocab_json outputs/vocab.json \
  --tts \
  --llm_model google/flan-t5-small
```

If the model can’t be loaded, the system silently falls back to rule/heuristic polish.
