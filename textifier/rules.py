
COMMON_MAP = {("HELLO",): "Hello!", ("THANK","YOU"): "Thank you.", ("HOW","YOU"): "How are you?"}
def to_tokens(x):
    if isinstance(x, (list, tuple)): return [str(t).strip().upper() for t in x if str(t).strip()]
    s = str(x).strip(); 
    if not s: return []
    return [t.strip().upper() for t in s.split()] if " " in s else [c.upper() for c in s]
def gloss_to_text(gloss):
    toks = to_tokens(gloss); 
    if not toks: return ""
    tup = tuple(toks)
    if tup in COMMON_MAP: return COMMON_MAP[tup]
    s = " ".join(t.lower() for t in toks)
    s = s[0].upper() + s[1:] if s else s
    if s and s[-1] not in ".!?": s += "."
    return s
