
import re
def polish(text:str)->str:
    if not text: return text
    t = re.sub(r"\s+", " ", text).strip()
    t = re.sub(r"([.!?])\1+", r"\1", t)
    if t: t = t[0].upper() + t[1:]
    t = re.sub(r"\bi\b", "I", t)
    if t and t[-1] not in ".!?": t += "."
    return t
