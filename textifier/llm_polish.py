
# textifier/llm_polish.py
"""
Optional local LLM/seq2seq-based polisher for ASL text outputs.
- Uses Hugging Face `transformers` offline if the model is available locally.
- Works with instruction-tuned chat LLMs (generate) or seq2seq (T5/FLAN) models.
- Falls back to simple heuristic polish when unavailable.
"""

from typing import Optional
import os

def _load_pipeline(model_name_or_path: str, device: Optional[str] = None):
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM, pipeline
    except Exception as e:
        return None, f"transformers not available: {e}"
    # Try seq2seq first (good for editing), then causal
    tok = None; model = None; task = None
    err = None
    for cls, t in [(AutoModelForSeq2SeqLM, "text2text-generation"), (AutoModelForCausalLM, "text-generation")]:
        try:
            tok = AutoTokenizer.from_pretrained(model_name_or_path)
            model = cls.from_pretrained(model_name_or_path)
            task = t
            break
        except Exception as e:
            err = str(e); continue
    if model is None:
        return None, f"could not load model: {err}"
    pipe = pipeline(task, model=model, tokenizer=tok, device_map="auto" if device is None else None, device=device)
    return pipe, None

_INSTRUCT = (
    "You are a careful editor. Rewrite the input as natural, grammatical English, "
    "keeping the original meaning. Do not add new facts. Fix casing and punctuation."
)

def polish_with_llm(text: str, model_name_or_path: Optional[str] = None, device: Optional[str] = None, max_new_tokens: int = 64) -> str:
    """
    If `model_name_or_path` is provided (e.g., 'google/flan-t5-small', 'TinyLlama/TinyLlama-1.1B-Chat-v1.0'),
    use it to rewrite `text`. Otherwise return the original text.
    """
    if not text or not model_name_or_path:
        return text
    pipe, err = _load_pipeline(model_name_or_path, device=device)
    if pipe is None:
        return text  # graceful fallback
    try:
        if pipe.task == "text2text-generation":
            prompt = f"{_INSTRUCT}\n\nInput: {text}\nOutput:"
            out = pipe(prompt, max_new_tokens=max_new_tokens, do_sample=False)[0]["generated_text"]
            # Many seq2seq pipes return only output; try to split if instruction echoed
            if "Output:" in out:
                out = out.split("Output:", 1)[1].strip()
            return out.strip()
        else:
            # causal LM
            prompt = f"{_INSTRUCT}\n\nInput: {text}\nOutput:"
            gen = pipe(prompt, max_new_tokens=max_new_tokens, do_sample=False)[0]["generated_text"]
            # Extract after 'Output:'
            if "Output:" in gen:
                gen = gen.split("Output:", 1)[1]
            return gen.strip()
    except Exception:
        return text
